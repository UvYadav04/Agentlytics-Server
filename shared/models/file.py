from datetime import datetime
from typing import Literal, Optional

from pydantic import Field

from shared.models.base import MongoModel, utcnow

COLLECTION = "files"

FileStatus = Literal["pending_upload", "processing", "ready", "failed", "cancelled"]
FileSourceType = Literal["upload", "google_sheet"]
SyncStatus = Literal["idle", "syncing", "failed"]


class File(MongoModel):
    workspace_id: str
    filename: str
    file_type: str  
    storage_key: str
    size_bytes: Optional[int] = None
    status: FileStatus = "pending_upload"
    uploaded_at: datetime = Field(default_factory=utcnow)
    error: Optional[str] = None

    output_ref: Optional[str] = None
    schema_summary: Optional[dict] = None
    row_count: Optional[int] = None
    page_count: Optional[int] = None
    columns: Optional[list[str]] = None
    extracted_tables: list[dict] = Field(default_factory=list)

    pages_done: Optional[int] = None
    pages_total: Optional[int] = None

    batch_id: Optional[str] = None

    source_url: Optional[str] = None
    source_type: Optional[FileSourceType] = None
    source_hash: Optional[str] = None
    last_synced_at: Optional[datetime] = None
    sync_status: Optional[SyncStatus] = None
    sync_error: Optional[str] = None
    previous_storage_key: Optional[str] = None
    replace_backup: Optional[dict] = None
    pending_cleanup: Optional[dict] = None
    previous_columns: Optional[dict] = None
    warning: Optional[str] = None
