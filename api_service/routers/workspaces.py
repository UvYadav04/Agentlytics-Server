from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel

from api_service.deps import get_current_user, get_owned_workspace
from shared import usage
from shared.admin import is_admin_email
from shared.db import get_db
from shared.models.chart import COLLECTION as CHARTS
from shared.models.chart import Chart
from shared.models.chat import COLLECTION as CHATS
from shared.models.dashboard import COLLECTION as DASHBOARDS
from shared.models.dashboard_share import COLLECTION as DASHBOARD_SHARES
from shared.models.database_connection import COLLECTION as DATABASE_CONNECTIONS
from shared.models.file import COLLECTION as FILES
from shared.models.file import File
from shared.models.investigation import COLLECTION as INVESTIGATIONS
from shared.models.message import COLLECTION as MESSAGES
from shared.models.message_feedback import COLLECTION as MESSAGE_FEEDBACK
from shared.models.report import COLLECTION as REPORTS
from shared.models.report import Report
from shared.models.user import User
from shared.models.workspace import COLLECTION as WORKSPACES
from shared.models.workspace import Workspace
from shared.storage import delete_object, presign_get
from shared.workspace_cache import invalidate_file_catalog

router = APIRouter(prefix="/workspaces", tags=["workspaces"])

WORKSPACE_LIMIT_MESSAGE = (
    "You've reached the free-tier limit of 2 workspaces. Upgrade to create more."
)


class ChartSummaryOut(BaseModel):
    id: str
    message_id: str
    title: str
    url: str
    created_at: str


class ReportSummaryOut(BaseModel):
    id: str
    message_id: str
    title: str
    format: str
    url: str | None
    created_at: str


class WorkspaceOut(BaseModel):
    id: str
    name: str
    is_default: bool = False
    created_at: str


class DeleteWorkspaceOut(BaseModel):
    ok: bool
    default_workspace_id: str | None = None


class CreateWorkspaceRequest(BaseModel):
    name: str


class RenameWorkspaceRequest(BaseModel):
    name: str


def _out(w: Workspace) -> WorkspaceOut:
    return WorkspaceOut(
        id=w.id,
        name=w.name,
        is_default=bool(w.is_default),
        created_at=w.created_at.isoformat(),
    )


@router.get("", response_model=list[WorkspaceOut])
async def list_workspaces(user: User = Depends(get_current_user)):
    db = get_db()
    cursor = db[WORKSPACES].find({"user_id": user.id}).sort("created_at", 1)
    docs = await cursor.to_list(length=200)
    workspaces = [Workspace.from_mongo(d) for d in docs]
    if workspaces and not any(w.is_default for w in workspaces):
        workspaces[0].is_default = True
        await db[WORKSPACES].update_one({"_id": workspaces[0].id}, {"$set": {"is_default": True}})
    return [_out(w) for w in workspaces]


@router.post("", response_model=WorkspaceOut)
async def create_workspace(body: CreateWorkspaceRequest, user: User = Depends(get_current_user)):
    if not await usage.has_workspace_creation_capacity(user.id, email=user.email):
        raise HTTPException(status.HTTP_402_PAYMENT_REQUIRED, WORKSPACE_LIMIT_MESSAGE)

    db = get_db()
    existing_count = await db[WORKSPACES].count_documents({"user_id": user.id})
    workspace = Workspace(user_id=user.id, name=body.name, is_default=existing_count == 0)
    await db[WORKSPACES].insert_one(workspace.to_mongo())
    if not is_admin_email(user.email):
        await usage.increment_workspaces(user.id)

    return _out(workspace)


@router.patch("/{workspace_id}", response_model=WorkspaceOut)
async def rename_workspace(
    workspace_id: str, body: RenameWorkspaceRequest, user: User = Depends(get_current_user)
):
    workspace = await get_owned_workspace(workspace_id, user)
    await get_db()[WORKSPACES].update_one({"_id": workspace.id}, {"$set": {"name": body.name}})
    workspace.name = body.name
    return _out(workspace)


@router.post("/{workspace_id}/default", response_model=WorkspaceOut)
async def set_default_workspace(workspace_id: str, user: User = Depends(get_current_user)):
    workspace = await get_owned_workspace(workspace_id, user)
    db = get_db()
    await db[WORKSPACES].update_many(
        {"user_id": user.id, "_id": {"$ne": workspace.id}},
        {"$set": {"is_default": False}},
    )
    await db[WORKSPACES].update_one({"_id": workspace.id}, {"$set": {"is_default": True}})
    workspace.is_default = True
    return _out(workspace)


@router.delete("/{workspace_id}", response_model=DeleteWorkspaceOut)
async def delete_workspace(workspace_id: str, user: User = Depends(get_current_user)):
    workspace = await get_owned_workspace(workspace_id, user)
    db = get_db()

    all_docs = (
        await db[WORKSPACES]
        .find({"user_id": user.id})
        .sort("created_at", 1)
        .to_list(length=200)
    )
    if len(all_docs) <= 1:
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST,
            "You cannot delete your only workspace.",
        )

    chart_docs = await db[CHARTS].find({"workspace_id": workspace.id}).to_list(length=5000)
    for doc in chart_docs:
        try:
            delete_object(Chart.from_mongo(doc).storage_key)
        except Exception:
            pass
    if chart_docs:
        await db[CHARTS].delete_many({"workspace_id": workspace.id})

    report_docs = await db[REPORTS].find({"workspace_id": workspace.id}).to_list(length=5000)
    for doc in report_docs:
        report = Report.from_mongo(doc)
        if report.storage_key:
            try:
                delete_object(report.storage_key)
            except Exception:
                pass
    if report_docs:
        await db[REPORTS].delete_many({"workspace_id": workspace.id})

    file_docs = await db[FILES].find({"workspace_id": workspace.id}).to_list(length=5000)
    for doc in file_docs:
        f = File.from_mongo(doc)
        for key in {f.storage_key, f.previous_storage_key} - {None}:
            try:
                delete_object(key)
            except Exception:
                pass
    if file_docs:
        await db[FILES].delete_many({"workspace_id": workspace.id})

    chat_docs = await db[CHATS].find({"workspace_id": workspace.id}, {"_id": 1}).to_list(length=5000)
    chat_ids = [d["_id"] for d in chat_docs]
    if chat_ids:
        await db[MESSAGES].delete_many({"chat_id": {"$in": chat_ids}})
    await db[CHATS].delete_many({"workspace_id": workspace.id})
    await db[DASHBOARDS].delete_many({"workspace_id": workspace.id})
    await db[DASHBOARD_SHARES].delete_many({"workspace_id": workspace.id})
    await db[DATABASE_CONNECTIONS].delete_many({"workspace_id": workspace.id})
    await db[INVESTIGATIONS].delete_many({"workspace_id": workspace.id})
    await db[MESSAGE_FEEDBACK].delete_many({"workspace_id": workspace.id})

    await invalidate_file_catalog(workspace.id)
    await db[WORKSPACES].delete_one({"_id": workspace.id, "user_id": user.id})

    if not is_admin_email(user.email):
        await usage.decrement_workspaces(user.id)

    remaining = [Workspace.from_mongo(d) for d in all_docs if d["_id"] != workspace.id]
    default_ws = next((w for w in remaining if w.is_default), None)
    if default_ws is None and remaining:
        default_ws = remaining[0]
        await db[WORKSPACES].update_one({"_id": default_ws.id}, {"$set": {"is_default": True}})

    return DeleteWorkspaceOut(ok=True, default_workspace_id=default_ws.id if default_ws else None)


@router.get("/{workspace_id}/charts", response_model=list[ChartSummaryOut])
async def list_charts(workspace_id: str, user: User = Depends(get_current_user)):

    await get_owned_workspace(workspace_id, user)
    cursor = get_db()[CHARTS].find({"workspace_id": workspace_id}).sort("created_at", -1)
    docs = await cursor.to_list(length=200)
    charts = [Chart.from_mongo(d) for d in docs]
    return [
        ChartSummaryOut(
            id=c.id, message_id=c.message_id, title=c.title,
            url=presign_get(c.storage_key), created_at=c.created_at.isoformat(),
        )
        for c in charts
    ]


@router.get("/{workspace_id}/reports", response_model=list[ReportSummaryOut])
async def list_reports(workspace_id: str, user: User = Depends(get_current_user)):
    await get_owned_workspace(workspace_id, user)
    cursor = (
        get_db()[REPORTS]
        .find({"workspace_id": workspace_id, "status": "ready"})
        .sort("created_at", -1)
    )
    docs = await cursor.to_list(length=200)
    reports = [Report.from_mongo(d) for d in docs]
    return [
        ReportSummaryOut(
            id=r.id, message_id=r.message_id, title=r.title, format=r.format,
            url=presign_get(r.storage_key) if r.storage_key else None,
            created_at=r.created_at.isoformat(),
        )
        for r in reports
    ]
