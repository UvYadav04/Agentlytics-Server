import hashlib
import logging
import os
import re
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Optional
from urllib.parse import unquote, urlparse

import requests

from shared.config import get_settings
from shared.db import get_db
from shared.job_timing import now_iso
from shared.models.file import COLLECTION as FILES
from shared.models.file import File
from shared.redis_client import get_arq_pool, get_redis

logger = logging.getLogger("shared.google_sheets")

AUTO_SYNC_COOLDOWN_SECONDS = 86_400  # 24 hours
MANUAL_REFRESH_COOLDOWN_SECONDS = 60  # 1 refresh per 60-second window
DEFAULT_MAX_GOOGLE_SHEET_MB = 50
FETCH_TIMEOUT_SECONDS = 30
MAX_FILENAME_LENGTH = 200

_PUBLISHED_RE = re.compile(r"^/spreadsheets/d/e/([A-Za-z0-9_-]+)")
_SHEET_RE = re.compile(r"^/spreadsheets/(?:u/\d+/)?d/([A-Za-z0-9_-]+)")
_CONTENT_DISP_STAR_RE = re.compile(r"filename\*\s*=\s*(?:UTF-8|utf-8)''([^;\r\n]+)")
_CONTENT_DISP_RE = re.compile(r'filename\s*=\s*"?([^";\r\n]+)"?')


class GoogleSheetError(Exception):
    """Raised when a Google Sheet URL is invalid, private/inaccessible, or exceeds limits."""

    def __init__(self, message: str, status_code: int = 400):
        super().__init__(message)
        self.status_code = status_code


class ManualRefreshRateLimited(Exception):
    """Raised when a manual refresh is requested within the 60-second cooldown window."""

    def __init__(self, retry_after: int):
        self.retry_after = max(1, int(retry_after))
        super().__init__(
            f"You can refresh this Google Sheet once every 60 seconds. Try again in {self.retry_after}s."
        )


@dataclass
class FetchedGoogleSheet:
    spreadsheet_id: str
    export_url: str
    filename: str
    data: bytes
    sha256: str


def auto_sync_key(file_id: str) -> str:
    return f"gsheet:auto_sync:{file_id}"


def manual_refresh_key(file_id: str) -> str:
    return f"gsheet:manual_refresh:{file_id}"


def _as_aware(value: Optional[datetime]) -> Optional[datetime]:
    if value is None:
        return None
    return value if value.tzinfo else value.replace(tzinfo=timezone.utc)


def is_google_sheet_file(file: File) -> bool:
    return file.source_type == "google_sheet"


def max_google_sheet_bytes() -> int:
    raw = get_settings().get("MAX_GOOGLE_SHEET_MB", DEFAULT_MAX_GOOGLE_SHEET_MB)
    try:
        mb = float(raw or DEFAULT_MAX_GOOGLE_SHEET_MB)
    except (TypeError, ValueError):
        mb = float(DEFAULT_MAX_GOOGLE_SHEET_MB)
    return max(1, int(mb * 1024 * 1024))


def parse_google_sheet_url(url: str) -> tuple[str, str]:
    """Validate a Google Sheets URL and return (spreadsheet_id, xlsx_export_url)."""
    if not isinstance(url, str) or not url.strip():
        raise GoogleSheetError("Please provide a Google Sheets URL.")

    parsed = urlparse(url.strip())
    if parsed.scheme not in ("http", "https") or parsed.netloc.lower() not in (
        "docs.google.com",
        "www.docs.google.com",
    ):
        raise GoogleSheetError("Please provide a valid Google Sheets link (docs.google.com/spreadsheets/...).")

    pub_match = _PUBLISHED_RE.match(parsed.path)
    if pub_match:
        pub_id = pub_match.group(1)
        return pub_id, f"https://docs.google.com/spreadsheets/d/e/{pub_id}/pub?output=xlsx"

    sheet_match = _SHEET_RE.match(parsed.path)
    if sheet_match:
        sheet_id = sheet_match.group(1)
        return sheet_id, f"https://docs.google.com/spreadsheets/d/{sheet_id}/export?format=xlsx"

    raise GoogleSheetError("Could not find a Google Spreadsheet ID in that URL.")


def sanitize_sheet_filename(raw_name: Optional[str], spreadsheet_id: str) -> str:
    """Normalize a spreadsheet display name to a safe .xlsx filename."""
    name = (raw_name or "").strip().replace("/", "_").replace("\\", "_")
    name = re.sub(r"[\x00-\x1f\x7f]+", "", name)
    if not name:
        name = f"google-sheet-{spreadsheet_id[:8]}.xlsx"
    stem, ext = os.path.splitext(name)
    if ext.lower() != ".xlsx":
        name = f"{name}.xlsx"
    if len(name) > MAX_FILENAME_LENGTH:
        stem = os.path.splitext(name)[0][: MAX_FILENAME_LENGTH - 5]
        name = f"{stem}.xlsx"
    return name


def _filename_from_headers(headers: dict, spreadsheet_id: str) -> str:
    disposition = headers.get("Content-Disposition") or headers.get("content-disposition") or ""
    star_match = _CONTENT_DISP_STAR_RE.search(disposition)
    if star_match:
        return sanitize_sheet_filename(unquote(star_match.group(1)), spreadsheet_id)
    plain_match = _CONTENT_DISP_RE.search(disposition)
    if plain_match:
        return sanitize_sheet_filename(plain_match.group(1), spreadsheet_id)
    return sanitize_sheet_filename(None, spreadsheet_id)


def fetch_google_sheet(url: str, preferred_filename: Optional[str] = None) -> FetchedGoogleSheet:
    """Download a public Google Sheet as .xlsx bytes and validate the response."""
    spreadsheet_id, export_url = parse_google_sheet_url(url)
    limit_bytes = max_google_sheet_bytes()

    try:
        resp = requests.get(
            export_url,
            timeout=FETCH_TIMEOUT_SECONDS,
            allow_redirects=True,
            stream=True,
            headers={"User-Agent": "DataAnalyzer/1.0"},
        )
    except requests.RequestException as exc:
        raise GoogleSheetError(f"Could not reach Google Sheets: {exc}", status_code=502) from exc

    try:
        if resp.status_code in (401, 403):
            raise GoogleSheetError(
                "This Google Sheet is private. Set sharing to 'Anyone with the link can view' and try again.",
                status_code=403,
            )
        if resp.status_code == 404:
            raise GoogleSheetError("Google Sheet not found. Check that the link is correct.", status_code=404)
        if resp.status_code >= 400:
            raise GoogleSheetError(
                f"Google Sheets returned HTTP {resp.status_code} when exporting this spreadsheet.",
                status_code=502,
            )

        content_type = (resp.headers.get("Content-Type") or "").lower()
        final_host = urlparse(resp.url).netloc.lower() if resp.url else ""
        if "text/html" in content_type or "accounts.google.com" in final_host:
            raise GoogleSheetError(
                "This Google Sheet isn't publicly accessible. Enable 'Anyone with the link can view' and try again.",
                status_code=403,
            )

        content_length = resp.headers.get("Content-Length")
        if content_length:
            try:
                if int(content_length) > limit_bytes:
                    raise GoogleSheetError(
                        f"Google Sheet export exceeds the {limit_bytes // (1024 * 1024)}MB size limit.",
                        status_code=413,
                    )
            except ValueError:
                pass

        chunks: list[bytes] = []
        total = 0
        for chunk in resp.iter_content(chunk_size=65536):
            if not chunk:
                continue
            total += len(chunk)
            if total > limit_bytes:
                raise GoogleSheetError(
                    f"Google Sheet export exceeds the {limit_bytes // (1024 * 1024)}MB size limit.",
                    status_code=413,
                )
            chunks.append(chunk)
        data = b"".join(chunks)
    finally:
        resp.close()

    if len(data) < 4 or data[:2] != b"PK":
        raise GoogleSheetError(
            "Google Sheets did not return a valid spreadsheet (.xlsx). Ensure the link is shared publicly.",
            status_code=422,
        )

    filename = (
        sanitize_sheet_filename(preferred_filename, spreadsheet_id)
        if preferred_filename and preferred_filename.strip()
        else _filename_from_headers(resp.headers, spreadsheet_id)
    )
    sha256 = hashlib.sha256(data).hexdigest()
    return FetchedGoogleSheet(
        spreadsheet_id=spreadsheet_id,
        export_url=export_url,
        filename=filename,
        data=data,
        sha256=sha256,
    )


async def mark_auto_sync_checked(file_id: str) -> None:
    """Record a 24-hour auto-sync cooldown in Redis for a Google Sheet file."""
    try:
        await get_redis().set(auto_sync_key(file_id), "1", ex=AUTO_SYNC_COOLDOWN_SECONDS)
    except Exception:
        logger.warning("google_sheets: failed to set auto-sync cooldown for %s", file_id, exc_info=True)


async def schedule_auto_sync_for_files(files: Iterable[File]) -> list[str]:
    """Enqueue background sync for stale (>24h) Google Sheet files, deduplicated via Redis."""
    now = datetime.now(timezone.utc)
    cutoff = now - timedelta(seconds=AUTO_SYNC_COOLDOWN_SECONDS)
    queued: list[str] = []
    redis = None
    pool = None

    for file in files:
        if not is_google_sheet_file(file) or not file.source_url:
            continue
        if file.status in ("processing", "cancelled") or file.sync_status == "syncing":
            continue
        last_synced = _as_aware(file.last_synced_at)
        if last_synced is not None and last_synced > cutoff:
            continue

        try:
            if redis is None:
                redis = get_redis()
            claimed = await redis.set(auto_sync_key(file.id), "1", nx=True, ex=AUTO_SYNC_COOLDOWN_SECONDS)
        except Exception:
            logger.warning("google_sheets: redis unavailable checking auto-sync for %s", file.id, exc_info=True)
            continue

        if not claimed:
            continue

        try:
            if pool is None:
                pool = await get_arq_pool()
            await pool.enqueue_job("sync_google_sheet", file_id=file.id, requested_at=now_iso())
            queued.append(file.id)
        except Exception:
            logger.warning("google_sheets: failed to enqueue auto-sync for %s", file.id, exc_info=True)
            try:
                await redis.delete(auto_sync_key(file.id))
            except Exception:
                pass

    return queued


async def schedule_auto_sync_for_file_ids(file_ids: Iterable[str]) -> list[str]:
    """Load File documents for the given IDs and trigger 24h auto-sync if any are Google Sheets."""
    ids = [fid for fid in dict.fromkeys(file_ids) if fid]
    if not ids:
        return []
    docs = await get_db()[FILES].find(
        {"_id": {"$in": ids}, "source_type": "google_sheet"}
    ).to_list(length=len(ids))
    if not docs:
        return []
    return await schedule_auto_sync_for_files(File.from_mongo(d) for d in docs)


async def trigger_manual_refresh(file: File) -> None:
    """Enforce a 1-per-60s manual refresh limit and enqueue an immediate Google Sheet sync."""
    redis = get_redis()
    key = manual_refresh_key(file.id)
    claimed = await redis.set(key, "1", nx=True, ex=MANUAL_REFRESH_COOLDOWN_SECONDS)
    if not claimed:
        ttl = await redis.ttl(key)
        raise ManualRefreshRateLimited(ttl if ttl and ttl > 0 else MANUAL_REFRESH_COOLDOWN_SECONDS)

    try:
        await get_db()[FILES].update_one(
            {"_id": file.id},
            {"$set": {"sync_status": "syncing", "sync_error": None}},
        )
        file.sync_status = "syncing"
        file.sync_error = None
        await mark_auto_sync_checked(file.id)
        pool = await get_arq_pool()
        await pool.enqueue_job("sync_google_sheet", file_id=file.id, requested_at=now_iso())
    except Exception:
        try:
            await redis.delete(key)
        except Exception:
            pass
        raise
