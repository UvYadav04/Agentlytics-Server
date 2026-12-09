import asyncio
import logging
import os
import time

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import Response
from pydantic import BaseModel

from api_service.deps import get_current_user, get_owned_file, get_owned_workspace
from shared import file_preview
from shared.db import get_db
from shared.file_reingest import build_reingest_update, cleanup_snapshot
from shared.google_sheets import (
    GoogleSheetError,
    ManualRefreshRateLimited,
    fetch_google_sheet,
    is_google_sheet_file,
    mark_auto_sync_checked,
    schedule_auto_sync_for_files,
    trigger_manual_refresh,
)
from shared.job_timing import now_iso
from shared.models.base import utcnow
from shared.models.file import COLLECTION as FILES
from shared.models.file import File
from shared.models.user import User
from shared.models.workspace import COLLECTION as WORKSPACES
from shared.redis_client import get_arq_pool
from shared.storage import (
    build_google_sheet_key,
    build_upload_key,
    copy_object,
    delete_object,
    get_bucket_name,
    get_s3_client,
    new_file_id,
    presign_get,
    presign_put,
)
from shared.upload_limits import describe_limit, is_supported_upload_extension, max_size_bytes
from shared.workspace_cache import invalidate_file_catalog

logger = logging.getLogger("api.files")

router = APIRouter(tags=["files"])


class FileOut(BaseModel):
    id: str
    workspace_id: str
    filename: str
    file_type: str
    size_bytes: int | None
    status: str
    uploaded_at: str
    error: str | None
    row_count: int | None
    page_count: int | None
    pages_done: int | None = None
    pages_total: int | None = None
    source_url: str | None = None
    source_type: str | None = None
    last_synced_at: str | None = None
    sync_status: str | None = None
    sync_error: str | None = None
    warning: str | None = None
    replacing: bool = False


class ConnectGoogleSheetRequest(BaseModel):
    url: str
    filename: str | None = None


class ImportableFileOut(FileOut):
    workspace_name: str


class ImportFilesRequest(BaseModel):
    file_ids: list[str]


class PresignRequest(BaseModel):
    filename: str
    content_type: str = "application/octet-stream"
    size_bytes: int | None = None
    batch_id: str | None = None
    source_url: str | None = None


class PresignResponse(BaseModel):
    file_id: str
    upload_url: str
    storage_key: str


class FailRequest(BaseModel):
    error: str | None = None


class ReplacePresignRequest(BaseModel):
    filename: str
    content_type: str = "application/octet-stream"
    size_bytes: int | None = None
    source_url: str | None = None


class PatchCsvRequest(BaseModel):
    content: str


class RenameFileRequest(BaseModel):
    filename: str


class DownloadResponse(BaseModel):
    url: str


TABULAR_TYPES = {"csv", "xlsx"}
DOCUMENT_TYPES = {"pdf", "txt"}
MAX_FILENAME_LENGTH = 200
MAX_IMPORT_FILES_BATCH = 50


def _replacement_allowed(current_type: str, new_type: str) -> bool:
    if current_type in TABULAR_TYPES:
        return new_type == current_type
    if current_type in DOCUMENT_TYPES:
        return new_type in DOCUMENT_TYPES
    return new_type == current_type


def _out(f: File) -> FileOut:
    return FileOut(
        id=f.id,
        workspace_id=f.workspace_id,
        filename=f.filename,
        file_type=f.file_type,
        size_bytes=f.size_bytes,
        status=f.status,
        uploaded_at=f.uploaded_at.isoformat(),
        error=f.error,
        row_count=f.row_count,
        page_count=f.page_count,
        pages_done=f.pages_done,
        pages_total=f.pages_total,
        source_url=f.source_url,
        source_type=f.source_type,
        last_synced_at=f.last_synced_at.isoformat() if f.last_synced_at else None,
        sync_status=f.sync_status,
        sync_error=f.sync_error,
        warning=f.warning,
        replacing=f.replace_backup is not None,
    )


XLSX_CONTENT_TYPE = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"


@router.post("/workspaces/{workspace_id}/files/google-sheet", response_model=FileOut)
async def connect_google_sheet(
    workspace_id: str, body: ConnectGoogleSheetRequest, user: User = Depends(get_current_user)
):
    await get_owned_workspace(workspace_id, user)

    try:
        fetched = await asyncio.to_thread(fetch_google_sheet, body.url, body.filename)
    except GoogleSheetError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

    file_id = new_file_id()
    storage_key = build_google_sheet_key(workspace_id, file_id, fetched.filename, fetched.sha256[:12])

    await asyncio.to_thread(
        get_s3_client().put_object,
        Bucket=get_bucket_name(),
        Key=storage_key,
        Body=fetched.data,
        ContentType=XLSX_CONTENT_TYPE,
    )

    file = File(
        id=file_id,
        workspace_id=workspace_id,
        filename=fetched.filename,
        file_type="xlsx",
        storage_key=storage_key,
        size_bytes=len(fetched.data),
        status="processing",
        source_url=body.url.strip(),
        source_type="google_sheet",
        source_hash=fetched.sha256,
        last_synced_at=utcnow(),
        sync_status="idle",
        sync_error=None,
    )
    await get_db()[FILES].insert_one(file.to_mongo())
    await invalidate_file_catalog(workspace_id)
    await mark_auto_sync_checked(file.id)

    pool = await get_arq_pool()
    await pool.enqueue_job("run_ingestion", file_id=file.id, requested_at=now_iso())
    return _out(file)


@router.post("/workspaces/{workspace_id}/files/presign", response_model=PresignResponse)
async def presign_upload(
    workspace_id: str, body: PresignRequest, user: User = Depends(get_current_user)
):
    await get_owned_workspace(workspace_id, user)

    ext = os.path.splitext(body.filename)[1].lstrip(".").lower()

    if not is_supported_upload_extension(ext):
        raise HTTPException(
            status_code=415,
            detail=f".{ext} files aren't supported. CSV, XLSX, JSON, PDF, and TXT files can be uploaded.",
        )

    limit = max_size_bytes(ext)
    if limit is not None and body.size_bytes is not None and body.size_bytes > limit:
        raise HTTPException(
            status_code=413,
            detail=(
                f"{describe_limit(ext)} - this file is "
                f"{body.size_bytes / (1024 * 1024):.1f}MB."
            ),
        )

    file_id = new_file_id()
    storage_key = build_upload_key(workspace_id, file_id, body.filename)

    file = File(
        id=file_id,
        workspace_id=workspace_id,
        filename=body.filename,
        file_type=ext,
        storage_key=storage_key,
        size_bytes=body.size_bytes,
        status="pending_upload",
        batch_id=body.batch_id,
        source_url=body.source_url,
    )
    await get_db()[FILES].insert_one(file.to_mongo())

    upload_url = presign_put(storage_key)
    return PresignResponse(file_id=file_id, upload_url=upload_url, storage_key=storage_key)


@router.post("/files/{file_id}/confirm", response_model=FileOut)
async def confirm_upload(file_id: str, user: User = Depends(get_current_user)):
    request_received_at = now_iso()
    t0 = time.perf_counter()
    logger.info("confirm_upload: request arrived at %s (file_id=%s, user_id=%s)",
                request_received_at, file_id, user.id)

    file = await get_owned_file(file_id, user)

    await get_db()[FILES].update_one({"_id": file.id}, {"$set": {"status": "processing", "error": None}})
    file.status = "processing"
    file.error = None
    logger.info("confirm_upload: file %s marked processing at +%.1fms",
                file.id, (time.perf_counter() - t0) * 1000)

    pool = await get_arq_pool()
    job = await pool.enqueue_job("run_ingestion", file_id=file.id, requested_at=request_received_at)
    logger.info(
        "confirm_upload: file %s enqueued as arq job %s at +%.1fms total",
        file.id, getattr(job, "job_id", None), (time.perf_counter() - t0) * 1000,
    )

    return _out(file)


@router.post("/files/{file_id}/cancel", response_model=FileOut)
async def cancel_upload(file_id: str, user: User = Depends(get_current_user)):
    file = await get_owned_file(file_id, user)

    await get_db()[FILES].update_one({"_id": file.id}, {"$set": {"status": "cancelled"}})
    file.status = "cancelled"   

    try:
        delete_object(file.storage_key)
    except Exception:
        pass

    return _out(file)


@router.post("/files/{file_id}/fail", response_model=FileOut)
async def fail_upload(file_id: str, body: FailRequest, user: User = Depends(get_current_user)):
    file = await get_owned_file(file_id, user)
    error_message = (body.error or "Upload failed")[:500]

    await get_db()[FILES].update_one(
        {"_id": file.id}, {"$set": {"status": "failed", "error": error_message}}
    )
    file.status = "failed"
    file.error = error_message

    try:
        delete_object(file.storage_key)
    except Exception:
        pass

    return _out(file)


@router.post("/files/{file_id}/replace/presign", response_model=PresignResponse)
async def replace_file_presign(
    file_id: str, body: ReplacePresignRequest, user: User = Depends(get_current_user)
):
    file = await get_owned_file(file_id, user)
    if file.status == "processing":
        raise HTTPException(status_code=409, detail="This file is still processing. Try again once it's done.")

    ext = os.path.splitext(body.filename)[1].lstrip(".").lower()
    if not is_supported_upload_extension(ext):
        raise HTTPException(
            status_code=415,
            detail=f".{ext} files aren't supported. CSV, XLSX, JSON, PDF, and TXT files can be uploaded.",
        )
    current_type = (file.replace_backup or {}).get("file_type") or file.file_type
    if not _replacement_allowed(current_type, ext):
        allowed = f".{current_type}" if current_type in (TABULAR_TYPES | {"json"}) else ".pdf or .txt"
        raise HTTPException(
            status_code=400,
            detail=f"A .{current_type} file can only be replaced with a {allowed} file, so charts and dashboards built on it keep working.",
        )

    limit = max_size_bytes(ext)
    if limit is not None and body.size_bytes is not None and body.size_bytes > limit:
        raise HTTPException(
            status_code=413,
            detail=(
                f"{describe_limit(ext)} - this file is "
                f"{body.size_bytes / (1024 * 1024):.1f}MB."
            ),
        )

    new_storage_key = build_upload_key(file.workspace_id, file.id, body.filename)
    previous_storage_key = file.storage_key if file.storage_key != new_storage_key else None

    backup = file.replace_backup or {
        "filename": file.filename,
        "file_type": file.file_type,
        "storage_key": file.storage_key,
        "size_bytes": file.size_bytes,
        "status": file.status,
        "error": file.error,
        "source_url": file.source_url,
    }
    previous_storage_key = backup["storage_key"] if backup["storage_key"] != new_storage_key else None
    if file.replace_backup and file.storage_key not in (backup["storage_key"], new_storage_key):
        try:
            delete_object(file.storage_key)
        except Exception:
            pass
    update = {
        "filename": body.filename,
        "file_type": ext,
        "storage_key": new_storage_key,
        "size_bytes": body.size_bytes,
        "status": "pending_upload",
        "error": None,
        "batch_id": None,
        "previous_storage_key": previous_storage_key,
        "replace_backup": backup,
    }
    if body.source_url is not None:
        update["source_url"] = body.source_url

    await get_db()[FILES].update_one({"_id": file.id}, {"$set": update})

    upload_url = presign_put(new_storage_key)
    return PresignResponse(file_id=file.id, upload_url=upload_url, storage_key=new_storage_key)


@router.post("/files/{file_id}/replace/confirm", response_model=FileOut)
async def replace_file_confirm(file_id: str, user: User = Depends(get_current_user)):
    file = await get_owned_file(file_id, user)
    if file.replace_backup is None:
        raise HTTPException(status_code=409, detail="There's no replacement upload waiting for this file.")

    if file.previous_storage_key:
        try:
            delete_object(file.previous_storage_key)
        except Exception:
            pass

    update = build_reingest_update(file)
    update.update({"previous_storage_key": None, "replace_backup": None})
    await get_db()[FILES].update_one({"_id": file.id}, {"$set": update})
    await invalidate_file_catalog(file.workspace_id)
    for key, value in update.items():
        setattr(file, key, value)

    pool = await get_arq_pool()
    await pool.enqueue_job("run_ingestion", file_id=file.id, requested_at=now_iso())

    return _out(file)


@router.patch("/files/{file_id}/csv", response_model=FileOut)
async def patch_csv_file(file_id: str, body: PatchCsvRequest, user: User = Depends(get_current_user)):
    file = await get_owned_file(file_id, user)
    if file.file_type != "csv":
        raise HTTPException(status_code=400, detail="Only CSV files can be edited directly.")

    data = body.content.encode("utf-8")
    limit = max_size_bytes("csv")
    if limit is not None and len(data) > limit:
        raise HTTPException(
            status_code=413,
            detail=f"{describe_limit('csv')} - this file is {len(data) / (1024 * 1024):.1f}MB.",
        )

    get_s3_client().put_object(
        Bucket=get_bucket_name(), Key=file.storage_key, Body=data, ContentType="text/csv",
    )

    update = build_reingest_update(file)
    update["size_bytes"] = len(data)
    await get_db()[FILES].update_one({"_id": file.id}, {"$set": update})
    await invalidate_file_catalog(file.workspace_id)
    for key, value in update.items():
        setattr(file, key, value)

    pool = await get_arq_pool()
    await pool.enqueue_job("run_ingestion", file_id=file.id, requested_at=now_iso())

    return _out(file)


@router.post("/files/{file_id}/replace/cancel", response_model=FileOut)
async def replace_file_cancel(file_id: str, user: User = Depends(get_current_user)):
    file = await get_owned_file(file_id, user)
    backup = file.replace_backup
    if backup is None:
        return _out(file)
    if file.storage_key != backup.get("storage_key"):
        try:
            delete_object(file.storage_key)
        except Exception:
            pass
    restored = {
        "filename": backup.get("filename", file.filename),
        "file_type": backup.get("file_type", file.file_type),
        "storage_key": backup.get("storage_key", file.storage_key),
        "size_bytes": backup.get("size_bytes"),
        "status": backup.get("status", "ready"),
        "error": backup.get("error"),
        "source_url": backup.get("source_url"),
        "previous_storage_key": None,
        "replace_backup": None,
    }
    await get_db()[FILES].update_one({"_id": file.id}, {"$set": restored})
    for key, value in restored.items():
        setattr(file, key, value)
    return _out(file)


@router.patch("/files/{file_id}", response_model=FileOut)
async def rename_file(file_id: str, body: RenameFileRequest, user: User = Depends(get_current_user)):
    file = await get_owned_file(file_id, user)
    name = body.filename.strip()
    if not name or any(ch in name for ch in "/\\") or any(ord(ch) < 32 for ch in name):
        raise HTTPException(status_code=400, detail="Enter a valid file name.")
    extension = f".{file.file_type}"
    if not name.lower().endswith(extension):
        name = f"{name}{extension}"
    if len(name) > MAX_FILENAME_LENGTH:
        raise HTTPException(status_code=400, detail=f"File names can be at most {MAX_FILENAME_LENGTH} characters.")
    await get_db()[FILES].update_one({"_id": file.id}, {"$set": {"filename": name}})
    await invalidate_file_catalog(file.workspace_id)
    file.filename = name
    return _out(file)


@router.get("/files/{file_id}/download", response_model=DownloadResponse)
async def download_file(file_id: str, user: User = Depends(get_current_user)):
    file = await get_owned_file(file_id, user)
    if file.status in ("pending_upload", "cancelled"):
        raise HTTPException(status_code=409, detail="This file hasn't finished uploading.")
    return DownloadResponse(url=presign_get(file.storage_key, expires_in=300, download_name=file.filename))


VIEW_KINDS = {"csv": "table", "xlsx": "table", "pdf": "pdf", "txt": "text", "json": "text"}
VIEW_CONTENT_TYPES = {"pdf": "application/pdf", "txt": "text/plain; charset=utf-8"}
MAX_RAW_VIEW_BYTES = 30 * 1024 * 1024


class SheetInfo(BaseModel):
    name: str
    rows: int | None = None
    columns: int | None = None


class FileViewInfo(BaseModel):
    id: str
    filename: str
    file_type: str
    kind: str
    size_bytes: int | None
    url: str | None = None
    raw: bool = False
    sheets: list[SheetInfo] = []


class TablePage(BaseModel):
    sheet: str | None
    columns: list[str]
    rows: list[list[str]]
    offset: int
    limit: int
    total_rows: int | None
    has_more: bool
    truncated_columns: bool


class TextChunk(BaseModel):
    text: str
    offset: int
    next_offset: int | None
    total_bytes: int


async def _viewable_file(file_id: str, user: User) -> File:
    file = await get_owned_file(file_id, user)
    if file.file_type not in VIEW_KINDS:
        raise HTTPException(status_code=400, detail="This file type can't be previewed.")
    if file.status in ("pending_upload", "cancelled") or not file.storage_key:
        raise HTTPException(status_code=409, detail="This file hasn't finished uploading.")
    return file


async def _preview(fn, *args):
    try:
        return await asyncio.to_thread(fn, *args)
    except file_preview.PreviewUnavailable as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception:
        logger.exception("file preview failed")
        raise HTTPException(status_code=500, detail="This file couldn't be previewed.")


@router.get("/files/{file_id}/view", response_model=FileViewInfo)
async def view_file(file_id: str, user: User = Depends(get_current_user)):
    file = await _viewable_file(file_id, user)
    kind = VIEW_KINDS[file.file_type]
    info = FileViewInfo(
        id=file.id, filename=file.filename, file_type=file.file_type, kind=kind, size_bytes=file.size_bytes,
    )
    if kind == "pdf":
        info.url = presign_get(
            file.storage_key, expires_in=900, download_name=file.filename, inline=True,
            content_type=VIEW_CONTENT_TYPES["pdf"],
        )
    elif file.file_type == "xlsx":
        sheets = await _preview(file_preview.xlsx_sheets, file.storage_key)
        info.sheets = [SheetInfo(**s) for s in sheets]
    return info


@router.get("/files/{file_id}/view/table", response_model=TablePage)
async def view_file_table(
    file_id: str,
    sheet: str | None = None,
    offset: int = Query(0, ge=0),
    limit: int = Query(file_preview.DEFAULT_PAGE_ROWS, ge=1, le=file_preview.MAX_PAGE_ROWS),
    user: User = Depends(get_current_user),
):
    file = await _viewable_file(file_id, user)
    if VIEW_KINDS[file.file_type] != "table":
        raise HTTPException(status_code=400, detail="Only CSV and Excel files have a table view.")
    if file.file_type == "xlsx":
        page = await _preview(file_preview.xlsx_page, file.storage_key, sheet, offset, limit)
    else:
        page = await _preview(file_preview.csv_page, file.storage_key, offset, limit)
    return TablePage(**page)


@router.get("/files/{file_id}/view/text", response_model=TextChunk)
async def view_file_text(
    file_id: str, offset: int = Query(0, ge=0), user: User = Depends(get_current_user),
):
    file = await _viewable_file(file_id, user)
    if file.file_type not in ("txt", "json"):
        raise HTTPException(status_code=400, detail="Only text and JSON files have a text view.")
    return TextChunk(**await _preview(file_preview.text_chunk, file.storage_key, offset))


@router.get("/files/{file_id}/view/raw")
async def view_file_raw(file_id: str, user: User = Depends(get_current_user)):
    file = await _viewable_file(file_id, user)
    if file.file_type != "pdf":
        raise HTTPException(status_code=400, detail="Only PDF files can be streamed for viewing.")
    data = await _preview(file_preview.load_bytes, file.storage_key, MAX_RAW_VIEW_BYTES)
    safe_name = file.filename.replace('"', "").replace("\\", "")
    return Response(
        content=data,
        media_type=VIEW_CONTENT_TYPES["pdf"],
        headers={"Content-Disposition": f'inline; filename="{safe_name}"', "Cache-Control": "private, no-store"},
    )


@router.post("/files/{file_id}/retry", response_model=FileOut)
async def retry_file(file_id: str, user: User = Depends(get_current_user)):
    file = await get_owned_file(file_id, user)
    if file.status != "failed":
        raise HTTPException(status_code=400, detail="Only files that failed to process can be retried.")
    update = build_reingest_update(file)
    await get_db()[FILES].update_one({"_id": file.id}, {"$set": update})
    for key, value in update.items():
        setattr(file, key, value)
    pool = await get_arq_pool()
    await pool.enqueue_job("run_ingestion", file_id=file.id, requested_at=now_iso())
    return _out(file)


@router.post("/files/{file_id}/refresh", response_model=FileOut)
async def refresh_google_sheet_file(file_id: str, user: User = Depends(get_current_user)):
    file = await get_owned_file(file_id, user)
    if not is_google_sheet_file(file) or not file.source_url:
        raise HTTPException(status_code=400, detail="Only connected Google Sheets can be manually refreshed.")
    if file.status == "processing" or file.sync_status == "syncing":
        raise HTTPException(status_code=409, detail="This Google Sheet is already refreshing.")
    try:
        await trigger_manual_refresh(file)
    except ManualRefreshRateLimited as exc:
        raise HTTPException(
            status_code=429,
            detail=str(exc),
            headers={"Retry-After": str(exc.retry_after)},
        ) from exc
    return _out(file)


@router.get("/workspaces/{workspace_id}/files/importable", response_model=list[ImportableFileOut])
async def list_importable_files(workspace_id: str, user: User = Depends(get_current_user)):
    await get_owned_workspace(workspace_id, user)
    db = get_db()
    other_workspaces = await (
        db[WORKSPACES]
        .find({"user_id": user.id, "_id": {"$ne": workspace_id}}, {"_id": 1, "name": 1})
        .sort("created_at", 1)
        .to_list(length=200)
    )
    workspace_names = {doc["_id"]: doc.get("name") or "Workspace" for doc in other_workspaces}
    if not workspace_names:
        return []

    docs = await (
        db[FILES]
        .find({"workspace_id": {"$in": list(workspace_names.keys())}, "status": "ready"})
        .sort("uploaded_at", -1)
        .to_list(length=1000)
    )
    items: list[ImportableFileOut] = []
    for doc in docs:
        f = File.from_mongo(doc)
        items.append(
            ImportableFileOut(
                **_out(f).model_dump(),
                workspace_name=workspace_names.get(f.workspace_id, "Workspace"),
            )
        )
    return items


@router.post("/workspaces/{workspace_id}/files/import", response_model=list[FileOut])
async def import_workspace_files(
    workspace_id: str, body: ImportFilesRequest, user: User = Depends(get_current_user)
):
    await get_owned_workspace(workspace_id, user)
    unique_ids = list(dict.fromkeys(fid.strip() for fid in body.file_ids if fid and fid.strip()))
    if not unique_ids:
        raise HTTPException(status_code=400, detail="Select at least one file or spreadsheet to import.")
    if len(unique_ids) > MAX_IMPORT_FILES_BATCH:
        raise HTTPException(
            status_code=400,
            detail=f"You can import at most {MAX_IMPORT_FILES_BATCH} files at a time.",
        )

    sources: list[File] = []
    for src_id in unique_ids:
        src = await get_owned_file(src_id, user)
        if src.workspace_id == workspace_id:
            raise HTTPException(status_code=400, detail=f"'{src.filename}' is already in this workspace.")
        if src.status != "ready" or not src.storage_key:
            raise HTTPException(
                status_code=409,
                detail=f"'{src.filename}' is not ready to import (status: {src.status}).",
            )
        sources.append(src)

    db = get_db()
    pool = await get_arq_pool()
    created: list[File] = []
    copied_keys: list[str] = []

    try:
        for src in sources:
            file_id = new_file_id()
            if is_google_sheet_file(src):
                version_tag = (src.source_hash or file_id)[:12]
                storage_key = build_google_sheet_key(workspace_id, file_id, src.filename, version_tag)
            else:
                storage_key = build_upload_key(workspace_id, file_id, src.filename)

            await asyncio.to_thread(copy_object, src.storage_key, storage_key)
            copied_keys.append(storage_key)

            new_file = File(
                id=file_id,
                workspace_id=workspace_id,
                filename=src.filename,
                file_type=src.file_type,
                storage_key=storage_key,
                size_bytes=src.size_bytes,
                status="processing",
                source_url=src.source_url,
                source_type=src.source_type or "upload",
                source_hash=src.source_hash,
                last_synced_at=src.last_synced_at,
                sync_status="idle" if is_google_sheet_file(src) else None,
                sync_error=None,
            )
            await db[FILES].insert_one(new_file.to_mongo())
            await pool.enqueue_job("run_ingestion", file_id=new_file.id, requested_at=now_iso())
            created.append(new_file)
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("import_workspace_files failed for workspace %s", workspace_id)
        for key in copied_keys:
            if all(f.storage_key != key for f in created):
                try:
                    delete_object(key)
                except Exception:
                    pass
        raise HTTPException(status_code=502, detail=f"Failed to import file from storage: {exc}") from exc

    await invalidate_file_catalog(workspace_id)
    return [_out(f) for f in created]


@router.get("/workspaces/{workspace_id}/files", response_model=list[FileOut])
async def list_files(workspace_id: str, user: User = Depends(get_current_user)):
    await get_owned_workspace(workspace_id, user)
    db = get_db()
    cursor = db[FILES].find({"workspace_id": workspace_id}).sort("uploaded_at", 1)
    docs = await cursor.to_list(length=500)
    files = [File.from_mongo(d) for d in docs]
    queued_ids = set(await schedule_auto_sync_for_files(files))
    for f in files:
        if f.id in queued_ids:
            f.sync_status = "syncing"
    return [_out(f) for f in files]


@router.delete("/files/{file_id}")
async def delete_file(file_id: str, user: User = Depends(get_current_user)):
    file = await get_owned_file(file_id, user)

    for key in {file.storage_key, file.previous_storage_key} - {None}:
        try:
            delete_object(key)
        except Exception:
            pass

    cleanup = cleanup_snapshot(file)
    await get_db()[FILES].delete_one({"_id": file.id})
    await invalidate_file_catalog(file.workspace_id)
    if cleanup:
        try:
            pool = await get_arq_pool()
            await pool.enqueue_job(
                "purge_file_artifacts", workspace_id=file.workspace_id, file_id=file.id, cleanup=cleanup,
            )
        except Exception:
            logger.exception("delete_file: failed to enqueue artifact cleanup for file %s", file.id)
    return {"ok": True}
