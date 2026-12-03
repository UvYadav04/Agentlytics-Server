from shared.models.file import File

INGESTION_RESET_FIELDS: dict = {
    "output_ref": None,
    "schema_summary": None,
    "row_count": None,
    "page_count": None,
    "columns": None,
    "extracted_tables": [],
    "pages_done": None,
    "pages_total": None,
}


def cleanup_snapshot(file: File) -> dict | None:
    """Build a snapshot of prior parquet/vector artifacts to delete on re-ingestion or removal."""
    existing = file.pending_cleanup or {}
    output_refs = [
        ref for ref in [*(existing.get("output_refs") or []), file.output_ref]
        if ref and not ref.startswith("workspace_")
    ]
    tables = [*(existing.get("extracted_tables") or []), *(file.extracted_tables or [])]
    if not (file.output_ref or file.extracted_tables or existing):
        return None
    return {
        "output_refs": sorted(set(output_refs)),
        "extracted_tables": [{"output_ref": t.get("output_ref")} for t in tables if t.get("output_ref")],
        "vectors": True,
    }


def columns_snapshot(file: File) -> dict | None:
    """Capture current file and extracted-table columns for schema-drift warnings."""
    snapshot: dict = {}
    if file.columns:
        snapshot[file.id] = list(file.columns)
    for table in file.extracted_tables or []:
        columns = table.get("columns")
        if table.get("file_id") and isinstance(columns, list):
            snapshot[table["file_id"]] = [str(c) for c in columns]
    return snapshot or None


def build_reingest_update(file: File) -> dict:
    """Return the Mongo $set payload that resets ingestion fields and preserves cleanup metadata."""
    update = dict(INGESTION_RESET_FIELDS)
    update.update({
        "status": "processing",
        "error": None,
        "warning": None,
        "pending_cleanup": cleanup_snapshot(file),
        "previous_columns": columns_snapshot(file) or file.previous_columns,
    })
    return update
