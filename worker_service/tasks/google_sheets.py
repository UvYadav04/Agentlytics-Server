import asyncio
import logging

from shared.db import get_db
from shared.file_reingest import build_reingest_update
from shared.google_sheets import GoogleSheetError, fetch_google_sheet, is_google_sheet_file
from shared.job_timing import log_job_finished, log_job_picked_up
from shared.models.base import utcnow
from shared.models.file import COLLECTION as FILES
from shared.models.file import File
from shared.storage import build_google_sheet_key, delete_object, get_bucket_name, get_s3_client
from shared.workspace_cache import invalidate_file_catalog
from worker_service.tasks.ingestion import run_ingestion

logger = logging.getLogger("worker.google_sheets")

XLSX_CONTENT_TYPE = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"


async def _mark_sync_failed(db, file_id: str, error: str) -> None:
    await db[FILES].update_one(
        {"_id": file_id},
        {"$set": {"sync_status": "failed", "sync_error": error[:500]}},
    )


async def sync_google_sheet(ctx, file_id: str, requested_at: str | None = None) -> None:
    picked_up_at = log_job_picked_up(
        logger, ctx, "sync_google_sheet", requested_at=requested_at, file_id=file_id,
    )
    status_for_log = "unknown"
    db = get_db()
    try:
        doc = await db[FILES].find_one({"_id": file_id})
        if doc is None:
            logger.warning("sync_google_sheet: file %s no longer exists, skipping", file_id)
            status_for_log = "skipped_missing"
            return

        file = File.from_mongo(doc)
        if not is_google_sheet_file(file) or not file.source_url:
            status_for_log = "skipped_not_google_sheet"
            return
        if file.status in ("cancelled", "processing"):
            status_for_log = f"skipped_{file.status}"
            return

        if file.sync_status != "syncing":
            await db[FILES].update_one(
                {"_id": file.id},
                {"$set": {"sync_status": "syncing", "sync_error": None}},
            )

        try:
            fetched = await asyncio.to_thread(fetch_google_sheet, file.source_url, file.filename)
        except GoogleSheetError as exc:
            logger.warning("sync_google_sheet: fetch failed for %s: %s", file.id, exc)
            await _mark_sync_failed(db, file.id, str(exc))
            status_for_log = "failed_fetch"
            return
        except Exception as exc:
            logger.exception("sync_google_sheet: unexpected fetch error for %s", file.id)
            await _mark_sync_failed(db, file.id, f"Failed to fetch Google Sheet: {exc}")
            status_for_log = "failed_unexpected"
            return

        now = utcnow()
        if file.source_hash == fetched.sha256 and file.status == "ready":
            await db[FILES].update_one(
                {"_id": file.id},
                {"$set": {"last_synced_at": now, "sync_status": "idle", "sync_error": None}},
            )
            status_for_log = "unchanged"
            logger.info("sync_google_sheet: file %s unchanged (hash=%s)", file.id, fetched.sha256[:12])
            return

        new_storage_key = build_google_sheet_key(
            file.workspace_id, file.id, file.filename, fetched.sha256[:12],
        )
        old_storage_key = file.storage_key

        await asyncio.to_thread(
            get_s3_client().put_object,
            Bucket=get_bucket_name(),
            Key=new_storage_key,
            Body=fetched.data,
            ContentType=XLSX_CONTENT_TYPE,
        )

        update = build_reingest_update(file)
        update.update({
            "storage_key": new_storage_key,
            "size_bytes": len(fetched.data),
            "source_hash": fetched.sha256,
            "last_synced_at": now,
            "sync_status": "idle",
            "sync_error": None,
        })
        await db[FILES].update_one({"_id": file.id}, {"$set": update})
        await invalidate_file_catalog(file.workspace_id)

        if old_storage_key and old_storage_key != new_storage_key:
            try:
                await asyncio.to_thread(delete_object, old_storage_key)
            except Exception:
                logger.warning("sync_google_sheet: failed to delete old object %s", old_storage_key)

        status_for_log = "reingesting"
        await run_ingestion(ctx, file_id=file.id, requested_at=requested_at)
    except Exception as exc:
        logger.exception("sync_google_sheet: unexpected error for file %s", file_id)
        status_for_log = "failed_unexpected"
        await _mark_sync_failed(db, file_id, f"Unexpected sync error: {exc}")
    finally:
        log_job_finished(logger, "sync_google_sheet", picked_up_at, status=status_for_log, file_id=file_id)
