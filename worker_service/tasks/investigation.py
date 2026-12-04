import asyncio
import json
import logging
import os
import shutil
import time
import uuid
from contextlib import nullcontext
from datetime import datetime, timedelta, timezone

from worker_service import engine_bootstrap  # noqa: F401

from analyzerEngine.agents.database.agent import DatabaseAgent
from analyzerEngine.agents.document.agent import DocumentAgent
from analyzerEngine.agents.json.agent import JsonAgent
from analyzerEngine.agents.orchestrator.agent import InvestigationCancelled, OrchestratorAgent
from analyzerEngine.agents.tabular.agent import TabularAgent
from analyzerEngine.agents.thread_context import (
    collapse_file_refs,
    database_findings_artifacts,
    format_database_executed,
    format_json_executed,
)
from analyzerEngine.ingestion.storage.local_store import LocalParquetStore
from analyzerEngine.llm_provider.errors import classify_llm_error
from analyzerEngine.sandbox.path_resolver import InvalidArtifactIdError, get_json_path, get_parquet_path
from analyzerEngine.tools.database.connection_manager import ConnectionManager
from analyzerEngine.tools.document.metadata import build_document_metadata_brief
from analyzerEngine.tools.json.models import FileRef as JsonFileRef
from analyzerEngine.tools.orchestrator.file_catalog import FileCatalog, is_tabular_output_ref, table_catalog_entry
from analyzerEngine.tools.orchestrator.memory import LongTermMemory
from analyzerEngine.tools.orchestrator.models import (
    FileCatalogEntry, FileRef, FinalResultCollector, OrchestratorResult,
)
from analyzerEngine.tools.orchestrator.thread_summary import (
    analyze_turn, compress_context, should_prune,
)
from analyzerEngine.tools.tabular.models import FileRef as TabularFileRef

from arq import Retry

from shared import intent_router
from shared import usage
from shared.workspace_cache import get_cached_file_catalog, set_cached_file_catalog
from shared.db import get_db
from shared.job_timing import log_job_finished, log_job_picked_up, now_iso
from shared.models.chart import COLLECTION as CHARTS
from shared.models.chart import Chart
from shared.models.chat import COLLECTION as CHATS
from shared.models.chat import normalize_recent_turns
from shared.models.dashboard import COLLECTION as DASHBOARDS
from shared.models.dashboard import ChartAxis, ChartConfig, Dashboard, TimeWindow
from shared.models.file import COLLECTION as FILES
from shared.models.investigation import COLLECTION as INVESTIGATIONS
from shared.models.investigation import InvestigationEvent
from shared.models.message import COLLECTION as MESSAGES
from shared.models.message import Message
from shared.models.report import COLLECTION as REPORTS
from shared.models.report import Report
from shared.observability import get_langfuse_client, get_meter, get_tracer
from shared.redis_client import get_redis, investigation_answer_key, investigation_channel
from shared.retry_modes import ORCHESTRATOR_ONLY_MODES, retry_constraints
from shared.services import DashboardService, FileSystemService, TableArtifactService, VisualizationService
from worker_service.tasks.database_access import WorkspaceDatabaseAccess
from shared.storage import build_chart_key, build_report_key, get_bucket_name, get_s3_client, new_file_id

_tracer = get_tracer("worker_service.investigation")
_meter = get_meter("worker_service.investigation")
_investigation_outcomes = _meter.create_counter(
    "investigation.outcomes", description="Investigations finished, keyed by route and outcome",
)

RECENT_TURNS_LIMIT = 25
FILE_LIST_LIMIT = 30

QUESTION_TIMEOUT_SECONDS = 300
ANSWER_POLL_SECONDS = 2
MAX_QUESTIONS_PER_INVESTIGATION = 3

NO_ANSWER_REPLY = (
    "The user did not answer in time. Continue with the most reasonable assumption and state "
    "that assumption clearly in your answer. Do not ask this question again."
)
CANCELLED_REPLY = "The investigation was cancelled while waiting for the user's answer. Stop here."
QUESTION_LIMIT_REPLY = (
    "You have already asked the user the maximum number of questions for this request. Continue "
    "with the most reasonable assumption and state it in your answer."
)

logger = logging.getLogger("worker.investigation")


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _artifact_exists(storage: LocalParquetStore, workspace_id: str, file_id: str, file_type: str | None = None) -> bool:
    if not file_id:
        return False
    resolver = get_json_path if file_type == "json" else get_parquet_path
    try:
        path = resolver(storage.root_dir, workspace_id, file_id)
    except InvalidArtifactIdError:
        return False
    return storage.exists(path)


def _serialize_catalog_entry(entry: FileCatalogEntry) -> dict:
    uploaded_at = entry.uploaded_at
    if isinstance(uploaded_at, datetime):
        uploaded_str = uploaded_at.isoformat()
    else:
        uploaded_str = str(uploaded_at) if uploaded_at is not None else _now().isoformat()
    return {
        "file_id": entry.file_id,
        "filename": entry.filename,
        "file_type": entry.file_type,
        "uploaded_at": uploaded_str,
        "size_bytes": entry.size_bytes,
        "output_ref": entry.output_ref,
        "row_count": entry.row_count,
        "page_count": entry.page_count,
        "columns": entry.columns,
        "tags": entry.tags,
    }


def _deserialize_catalog_entry(data: dict) -> FileCatalogEntry:
    uploaded_raw = data.get("uploaded_at")
    try:
        uploaded_at = datetime.fromisoformat(uploaded_raw) if uploaded_raw else _now()
    except (TypeError, ValueError):
        uploaded_at = _now()
    return FileCatalogEntry(
        file_id=data["file_id"],
        filename=data["filename"],
        file_type=data["file_type"],
        uploaded_at=uploaded_at,
        size_bytes=data.get("size_bytes") or 0,
        output_ref=data.get("output_ref") or "",
        row_count=data.get("row_count"),
        page_count=data.get("page_count"),
        columns=data.get("columns"),
        tags=data.get("tags"),
    )


async def _build_catalog(db, workspace_id: str, storage: LocalParquetStore) -> tuple[FileCatalog, list[str]]:
    cached = await get_cached_file_catalog(workspace_id)
    if cached is not None:
        catalog = FileCatalog()
        for item in cached:
            try:
                catalog.add_entry(_deserialize_catalog_entry(item))
            except (KeyError, TypeError):
                logger.warning("_build_catalog: invalid cached entry for workspace=%s; rebuilding", workspace_id)
                catalog = None
                break
        if catalog is not None:
            return catalog, []

    catalog = FileCatalog()
    stale_ids: list[str] = []
    skipped_filenames: list[str] = []

    t0 = time.perf_counter()
    docs = await db[FILES].find({"workspace_id": workspace_id, "status": "ready"}).to_list(length=None)

    refs_to_check: dict[tuple[str, str], str | None] = {}
    for doc in docs:
        output_ref = doc.get("output_ref") or ""
        ftype = doc.get("file_type")
        if is_tabular_output_ref(output_ref):
            refs_to_check[(output_ref, "json" if ftype == "json" else "parquet")] = ftype
        for table in doc.get("extracted_tables") or []:
            tref = table.get("output_ref") or ""
            if tref:
                refs_to_check[(tref, "parquet")] = "table"

    check_keys = list(refs_to_check.keys())
    existence_results = await asyncio.gather(
        *(asyncio.to_thread(_artifact_exists, storage, workspace_id, ref, kind) for ref, kind in check_keys)
    )
    exists_by_ref = dict(zip(check_keys, existence_results))
    logger.debug(
        "_build_catalog: checked %d file(s) on disk in %.1fms (workspace=%s)",
        len(check_keys), (time.perf_counter() - t0) * 1000, workspace_id,
    )

    for doc in docs:
        output_ref = doc.get("output_ref") or ""
        ftype = doc.get("file_type")
        ref_kind = "json" if ftype == "json" else "parquet"
        if is_tabular_output_ref(output_ref) and not exists_by_ref.get((output_ref, ref_kind), False):
            stale_ids.append(doc["_id"])
            skipped_filenames.append(doc["filename"])
            continue

        table_entries = []
        tables_ok = True
        for table in doc.get("extracted_tables") or []:
            if not exists_by_ref.get((table.get("output_ref") or "", "parquet"), False):
                tables_ok = False
                break
            table_entries.append(table_catalog_entry(
                table,
                source_id=doc["_id"],
                source_filename=doc["filename"],
                source_file_type=doc["file_type"],
                uploaded_at=doc["uploaded_at"],
            ))

        if not tables_ok:
            stale_ids.append(doc["_id"])
            skipped_filenames.append(doc["filename"])
            continue

        catalog.add_entry(FileCatalogEntry(
            file_id=doc["_id"],
            filename=doc["filename"],
            file_type=doc["file_type"],
            uploaded_at=doc["uploaded_at"],
            size_bytes=doc.get("size_bytes") or 0,
            output_ref=doc.get("output_ref") or "",
            row_count=doc.get("row_count"),
            page_count=doc.get("page_count"),
            columns=doc.get("columns"),
        ))
        for entry in table_entries:
            catalog.add_entry(entry)

    if not skipped_filenames:
        await set_cached_file_catalog(
            workspace_id,
            [_serialize_catalog_entry(entry) for entry in catalog.all()],
        )

    return catalog, skipped_filenames


async def _append_event(db, investigation_id: str, event_type: str, message: str, data: dict = None) -> None:
    event = InvestigationEvent(type=event_type, message=message, data=data or {})
    payload = event.model_dump(mode="json")
    await db[INVESTIGATIONS].update_one({"_id": investigation_id}, {"$push": {"events": payload}})
    try:
        await get_redis().publish(investigation_channel(investigation_id), json.dumps(payload))
    except Exception:
        logger.exception("failed to publish event to redis for investigation %s", investigation_id)


async def _is_cancelled(db, investigation_id: str) -> bool:
    doc = await db[INVESTIGATIONS].find_one({"_id": investigation_id}, {"cancel_requested": 1})
    return bool(doc and doc.get("cancel_requested"))


async def _wait_for_answer(redis, answer_key: str, question_id: str, expires_at: datetime, cancel_check):
    while True:
        if cancel_check is not None and await cancel_check():
            return None, "cancelled"
        remaining = (expires_at - _now()).total_seconds()
        if remaining <= 0:
            return None, "expired"
        popped = await redis.blpop([answer_key], timeout=max(1, min(ANSWER_POLL_SECONDS, int(remaining))))
        if not popped:
            continue
        try:
            payload = json.loads(popped[1])
        except (json.JSONDecodeError, TypeError):
            continue
        if payload.get("question_id") != question_id:
            continue
        answer = str(payload.get("answer") or "").strip()
        if answer:
            return answer, "answered"


def _make_ask_user(db, investigation_id: str, cancel_check):
    asked_count = 0

    async def ask_user(question: str, options: list, asked_by: str) -> str:
        nonlocal asked_count
        if not question:
            return "ask_user needs a non-empty question."
        if asked_count >= MAX_QUESTIONS_PER_INVESTIGATION:
            return QUESTION_LIMIT_REPLY
        asked_count += 1

        question_id = uuid.uuid4().hex[:12]
        asked_at = _now()
        expires_at = asked_at + timedelta(seconds=QUESTION_TIMEOUT_SECONDS)
        pending = {
            "question_id": question_id,
            "question": question,
            "options": options,
            "asked_by": asked_by,
            "asked_at": asked_at,
            "expires_at": expires_at,
        }
        redis = get_redis()
        answer_key = investigation_answer_key(investigation_id)
        await redis.delete(answer_key)
        await db[INVESTIGATIONS].update_one(
            {"_id": investigation_id},
            {"$set": {"pending_question": pending, "stage": "awaiting_input", "last_attempt_at": asked_at}},
        )
        await _append_event(db, investigation_id, "question", question, {
            "question_id": question_id,
            "options": options,
            "asked_by": asked_by,
            "expires_at": expires_at.isoformat(),
            "timeout_seconds": QUESTION_TIMEOUT_SECONDS,
        })
        logger.info(
            "investigation %s: %s asked question %s: %r", investigation_id, asked_by, question_id, question,
        )

        answer, outcome = await _wait_for_answer(redis, answer_key, question_id, expires_at, cancel_check)

        resolved_at = _now()
        await db[INVESTIGATIONS].update_one(
            {"_id": investigation_id},
            {
                "$set": {"pending_question": None, "stage": "running", "last_attempt_at": resolved_at},
                "$push": {"questions": {**pending, "answer": answer, "outcome": outcome, "resolved_at": resolved_at}},
            },
        )
        try:
            await redis.delete(answer_key)
        except Exception:
            logger.exception("failed to clear answer key for investigation %s", investigation_id)
        logger.info("investigation %s: question %s resolved (%s)", investigation_id, question_id, outcome)

        if outcome == "answered":
            await _append_event(db, investigation_id, "question_answered", answer, {"question_id": question_id})
            return f"The user answered: {answer}"
        if outcome == "cancelled":
            return CANCELLED_REPLY
        await _append_event(
            db, investigation_id, "question_expired",
            "No answer received - continuing with the most reasonable assumption.",
            {"question_id": question_id},
        )
        return NO_ANSWER_REPLY

    return ask_user


async def _set_stage(db, investigation_id: str, stage: str) -> None:
    try:
        await db[INVESTIGATIONS].update_one({"_id": investigation_id}, {"$set": {"stage": stage}})
    except Exception:
        logger.exception("failed to persist stage=%s for investigation %s", stage, investigation_id)


async def _maybe_prune_thread_context(
    db, chat_id: str, thread_context: dict, query: str, on_event, agent_key: str = "orchestrator",
) -> dict:
    summary = thread_context.get("summary", "")
    turns_map = normalize_recent_turns(thread_context.get("recent_turns"))
    recent_turns = turns_map.get(agent_key, [])
    if not should_prune(summary, recent_turns, query):
        return thread_context

    await on_event({
        "type": "status",
        "message": "Compressing conversation history to stay within limits...",
    })
    new_summary, kept_turns = await compress_context(summary, recent_turns)
    updated_map = {**turns_map, agent_key: kept_turns}
    await db[CHATS].update_one(
        {"_id": chat_id}, {"$set": {"summary": new_summary, "recent_turns": updated_map}},
    )
    return {**thread_context, "summary": new_summary, "recent_turns": updated_map}


async def _thread_context(db, chat_id: str) -> dict:
    doc = await db[CHATS].find_one(
        {"_id": chat_id}, {"summary": 1, "recent_turns": 1, "files_used": 1, "files_created": 1},
    ) or {}
    return {
        "summary": doc.get("summary", ""),
        "recent_turns": normalize_recent_turns(doc.get("recent_turns")),
        "files_used": doc.get("files_used", []),
        "files_created": doc.get("files_created", []),
    }


def _without_turn(thread_context: dict, message_id: str | None, query: str) -> dict:
    if not message_id:
        return thread_context
    turns_map = normalize_recent_turns(thread_context.get("recent_turns"))
    orch_turns = list(turns_map.get("orchestrator", []))
    kept = [t for t in orch_turns if t.get("message_id") != message_id]
    if len(kept) == len(orch_turns) and kept and not kept[-1].get("message_id") and kept[-1].get("query") == query:
        kept = kept[:-1]
    return {**thread_context, "recent_turns": {**turns_map, "orchestrator": kept}}


async def _retry_context(db, investigation_id: str) -> dict:
    doc = await db[INVESTIGATIONS].find_one(
        {"_id": investigation_id}, {"reply_to": 1, "retry_of_message_id": 1, "retry_mode": 1},
    ) or {}
    retry_of = doc.get("retry_of_message_id")
    previous = None
    if retry_of:
        previous = await db[MESSAGES].find_one({"_id": retry_of}, {"content": 1, "version": 1})
    return {
        "reply_to": doc.get("reply_to"),
        "retry_of": retry_of,
        "retry_mode": doc.get("retry_mode"),
        "previous_answer": (previous or {}).get("content"),
        "previous_version": (previous or {}).get("version") or 1,
    }


async def _supersede(db, old_message_id: str, new_message_id: str) -> None:
    await db[MESSAGES].update_one(
        {"_id": old_message_id, "superseded_by": None},
        {"$set": {"superseded_by": new_message_id, "superseded_at": _now()}},
    )


def _merge_capped(existing: list, new_items: list, cap: int) -> list:
    merged = list(existing)
    for item in new_items or []:
        if item not in merged:
            merged.append(item)
    return merged[-cap:]


def _build_turn_artifacts(
    result, chart_ids: list, report_id: str | None, csv_file_ids: list, dashboard_ids: list,
) -> list[dict]:
    items: list[dict] = []
    seen: set[str] = set()

    chart_paths = getattr(result, "chart_paths", None) or []
    for idx, cid in enumerate(chart_ids or []):
        if not cid or cid in seen:
            continue
        seen.add(cid)
        title = ""
        if idx < len(chart_paths) and isinstance(chart_paths[idx], dict):
            title = chart_paths[idx].get("title") or ""
        items.append({"id": cid, "kind": "chart", "title": title})

    if report_id and report_id not in seen:
        seen.add(report_id)
        items.append({"id": report_id, "kind": "report", "title": ""})

    for csv_id in csv_file_ids or []:
        if csv_id and csv_id not in seen:
            seen.add(csv_id)
            items.append({"id": csv_id, "kind": "csv", "title": ""})

    dash_specs = [
        a for a in (getattr(result, "artifacts", None) or [])
        if isinstance(a, dict) and a.get("type") == "live_dashboard"
    ]
    for idx, did in enumerate(dashboard_ids or []):
        if not did or did in seen:
            continue
        seen.add(did)
        title = ""
        if idx < len(dash_specs):
            spec = dash_specs[idx].get("spec") or {}
            title = spec.get("title") or ""
        items.append({"id": did, "kind": "dashboard", "title": title})

    return items


async def cleanup_staged_artifacts(
    ctx,
    workspace_id: str,
    file_ids: list[str],
    requested_at: str | None = None,
) -> None:
    """Background ARQ job: delete ephemeral staged Parquet files created during an investigation."""
    picked_up_at = log_job_picked_up(
        logger, ctx, "cleanup_staged_artifacts", requested_at=requested_at, workspace_id=workspace_id,
    )
    storage = ctx["storage"]
    cleaned = 0
    try:
        candidates = sorted({str(fid).strip() for fid in (file_ids or []) if fid})
        if not candidates:
            return
        db = get_db()
        protected_docs = await db[FILES].find(
            {
                "workspace_id": workspace_id,
                "$or": [
                    {"_id": {"$in": candidates}},
                    {"output_ref": {"$in": candidates}},
                    {"extracted_tables.output_ref": {"$in": candidates}},
                ],
            },
            {"_id": 1, "output_ref": 1, "extracted_tables.output_ref": 1},
        ).to_list(length=len(candidates) + 10)
        protected_ids: set[str] = set()
        for doc in protected_docs:
            if doc.get("_id"):
                protected_ids.add(doc["_id"])
            if doc.get("output_ref"):
                protected_ids.add(doc["output_ref"])
            for tbl in doc.get("extracted_tables") or []:
                if isinstance(tbl, dict) and tbl.get("output_ref"):
                    protected_ids.add(tbl["output_ref"])

        for fid in candidates:
            if fid in protected_ids:
                logger.warning(
                    "cleanup_staged_artifacts: skipping protected catalog artifact %s in workspace %s",
                    fid, workspace_id,
                )
                continue
            try:
                path = get_parquet_path(storage.root_dir, workspace_id, fid)
            except InvalidArtifactIdError:
                continue
            if await asyncio.to_thread(storage.exists, path):
                await asyncio.to_thread(storage.delete, path)
                cleaned += 1
        logger.info(
            "cleanup_staged_artifacts: deleted %d/%d staged parquet artifact(s) in workspace %s",
            cleaned, len(candidates), workspace_id,
        )
    finally:
        log_job_finished(
            logger, "cleanup_staged_artifacts", picked_up_at, workspace_id=workspace_id, cleaned=cleaned,
        )


async def update_chat_memory(
    ctx, chat_id: str, user_id: str, query: str, response: str,
    files_used: list, files_created: list, requested_at: str | None = None,
    message_id: str | None = None, supersedes: str | None = None,
    agent: str | None = None, created_artifacts: list[dict] | None = None,
) -> None:
    picked_up_at = log_job_picked_up(
        logger, ctx, "update_chat_memory", requested_at=requested_at, chat_id=chat_id,
    )
    db = get_db()

    try:
        doc = await db[CHATS].find_one(
            {"_id": chat_id}, {"summary": 1, "recent_turns": 1, "files_used": 1, "files_created": 1},
        ) or {}

        if message_id:
            current = await db[MESSAGES].find_one({"_id": message_id}, {"superseded_by": 1})
            if current is not None and current.get("superseded_by"):
                logger.info(
                    "update_chat_memory: message %s was superseded before its memory update ran - skipping",
                    message_id,
                )
                log_job_finished(logger, "update_chat_memory", picked_up_at, chat_id=chat_id)
                return

        artifacts_input = list(created_artifacts or [])
        if not artifacts_input and files_created:
            artifacts_input = [{"id": str(ref), "kind": "artifact", "title": ""} for ref in files_created if ref]

        turn_summary, artifact_summaries, new_preferences = await analyze_turn(
            query, response, created_artifacts=artifacts_input,
        )

        summarized_artifacts: list[dict] = []
        for art in artifacts_input:
            aid = str(art.get("id") or "")
            if not aid:
                continue
            desc = artifact_summaries.get(aid) or art.get("title") or art.get("kind") or "artifact"
            summarized_artifacts.append({
                "id": aid,
                "kind": art.get("kind") or "artifact",
                "title": art.get("title") or "",
                "summary": desc,
            })

        raw_recent = doc.get("recent_turns")
        turns_map = normalize_recent_turns(raw_recent)
        existing_turns = turns_map.get("orchestrator", [])
        if supersedes:
            existing_turns = _without_turn({"recent_turns": turns_map}, supersedes, query)["recent_turns"]["orchestrator"]
        new_turn = {
            "query": query,
            "summary": turn_summary,
            "files_used": list(files_used or []),
            "artifacts_created": summarized_artifacts,
        }
        if message_id:
            new_turn["message_id"] = message_id
        if agent:
            new_turn["agent"] = agent
        combined_turns = existing_turns + [new_turn]
        overflow_turns = combined_turns[:-RECENT_TURNS_LIMIT] if len(combined_turns) > RECENT_TURNS_LIMIT else []
        recent_turns = combined_turns[-RECENT_TURNS_LIMIT:]
        prev_summary = doc.get("summary", "")

        if overflow_turns:
            overflow_lines = [
                f"- {t.get('query', '')}: {t.get('summary') or ''}".strip()
                for t in overflow_turns
                if t.get("summary")
            ]
            if overflow_lines:
                prev_summary = f"{prev_summary}\n" if prev_summary else ""
                prev_summary += "\n".join(overflow_lines)

        merged_files_used = _merge_capped(doc.get("files_used", []), files_used, FILE_LIST_LIMIT)
        merged_files_created = _merge_capped(
            doc.get("files_created", []),
            [a["id"] for a in summarized_artifacts] or files_created,
            FILE_LIST_LIMIT,
        )

        update_set = {
            "summary": prev_summary,
            "files_used": merged_files_used,
            "files_created": merged_files_created,
        }
        if isinstance(raw_recent, dict):
            update_set["recent_turns.orchestrator"] = recent_turns
        else:
            update_set["recent_turns"] = {**turns_map, "orchestrator": recent_turns}

        await db[CHATS].update_one({"_id": chat_id}, {"$set": update_set})

        if new_preferences:
            memory = LongTermMemory(path=os.path.join(engine_bootstrap.MEMORY_ROOT, f"{user_id}.json"))
            for fact in new_preferences:
                memory.remember(fact)
    except Exception as exc:
        logger.exception(
            "update_chat_memory failed for chat %s (job_try=%s) - retrying", chat_id, ctx.get("job_try"),
        )
        raise Retry(defer=ctx["job_try"] * 5) from exc

    log_job_finished(logger, "update_chat_memory", picked_up_at, chat_id=chat_id)


async def summarize_agent_turn(
    ctx,
    chat_id: str,
    investigation_id: str,
    agent_name: str,
    query: str,
    response: str,
    files_used: list | None = None,
    created_artifacts: list[dict] | None = None,
    requested_at: str | None = None,
    executed: str | None = None,
) -> None:
    """Event-driven background job: summarize a single agent execution and append to recent_turns.<agent>."""
    picked_up_at = log_job_picked_up(
        logger, ctx, "summarize_agent_turn", requested_at=requested_at, chat_id=chat_id,
    )
    db = get_db()

    try:
        artifacts_input = list(created_artifacts or [])
        turn_summary, artifact_summaries, _ = await analyze_turn(
            query, response, created_artifacts=artifacts_input,
        )

        summarized_artifacts: list[dict] = []
        for art in artifacts_input:
            aid = str(art.get("id") or "")
            if not aid:
                continue
            desc = artifact_summaries.get(aid) or art.get("summary") or art.get("title") or art.get("kind") or "artifact"
            summarized_artifacts.append({
                "id": aid,
                "kind": art.get("kind") or "artifact",
                "title": art.get("title") or "",
                "summary": desc,
            })

        new_turn = {
            "query": query,
            "summary": turn_summary,
            "files_used": list(files_used or []),
            "artifacts_created": summarized_artifacts,
            "investigation_id": investigation_id,
        }
        if executed:
            new_turn["executed"] = executed

        doc = await db[CHATS].find_one({"_id": chat_id}, {"recent_turns": 1}) or {}
        raw_recent = doc.get("recent_turns")
        if isinstance(raw_recent, dict):
            await db[CHATS].update_one(
                {"_id": chat_id},
                {"$push": {f"recent_turns.{agent_name}": {"$each": [new_turn], "$slice": -RECENT_TURNS_LIMIT}}},
            )
        else:
            turns_map = normalize_recent_turns(raw_recent)
            agent_list = (turns_map.get(agent_name) or []) + [new_turn]
            turns_map[agent_name] = agent_list[-RECENT_TURNS_LIMIT:]
            await db[CHATS].update_one({"_id": chat_id}, {"$set": {"recent_turns": turns_map}})
    except Exception as exc:
        logger.exception(
            "summarize_agent_turn failed for chat %s agent=%s (job_try=%s) - retrying",
            chat_id, agent_name, ctx.get("job_try"),
        )
        raise Retry(defer=ctx["job_try"] * 5) from exc

    log_job_finished(logger, "summarize_agent_turn", picked_up_at, chat_id=chat_id)


def _artifact_title(path: str) -> str:
    name = os.path.basename(os.path.dirname(path))
    return name or "Untitled"


async def _persist_dashboard_bundle(
    db, s3, bucket: str, workspace_id: str, investigation_id: str, message_id: str, user_id: str, manifest_path: str,
    email: str | None = None,
) -> tuple[list, str | None]:

    folder = os.path.dirname(manifest_path)
    with open(manifest_path, encoding="utf-8") as f:
        manifest = json.load(f)

    chart_ids: list = []
    chart_configs: list[ChartConfig] = []

    for chart_meta in manifest.get("charts", []):
        if not await usage.has_chart_capacity(user_id, email):
            await _append_event(
                db, investigation_id, "status",
                "Credits exhausted - some dashboard charts were generated but not saved.",
            )
            break

        html_path = os.path.join(folder, chart_meta["html_filename"])
        if not os.path.isfile(html_path):
            continue

        chart_id = new_file_id()
        key = build_chart_key(workspace_id, chart_id)
        s3.upload_file(html_path, bucket, key, ExtraArgs={"ContentType": "text/html"})
        chart = Chart(
            id=chart_id, workspace_id=workspace_id, message_id=message_id,
            title=chart_meta.get("title") or "Untitled chart", storage_key=key,
        )
        await db[CHARTS].insert_one(chart.to_mongo())
        await usage.increment_charts(user_id)
        chart_ids.append(chart_id)
        chart_configs.append(ChartConfig(
            chart_id=chart_id,
            name=chart_meta["name"],
            chart_type=chart_meta.get("chart_type", "bar"),
            title=chart_meta.get("title"),
            label_column=chart_meta.get("label_column"),
            value_columns=chart_meta.get("value_columns"),
            time_column=chart_meta.get("time_column"),
            series_column=chart_meta.get("series_column"),
            value_column=chart_meta.get("value_column"),
            x_column=chart_meta.get("x_column"),
            y_column=chart_meta.get("y_column"),
            z_column=chart_meta.get("z_column"),
            bins=chart_meta.get("bins"),
        ))

    if not chart_configs:
        return chart_ids, None

    dashboard = Dashboard(
        workspace_id=workspace_id,
        name=manifest.get("title") or "Untitled dashboard",
        chart_ids=chart_ids,
        real_time=True,
        file_ids=manifest.get("file_ids") or [],
        transform_script=manifest.get("transform_script"),
        charts=chart_configs,
        last_refreshed_at=datetime.now(timezone.utc),
    )
    await db[DASHBOARDS].insert_one(dashboard.to_mongo())
    await usage.record_deliverable_usage(user_id, "dashboard")
    return chart_ids, dashboard.id


async def _persist_live_dashboard(
    db, workspace_id: str, investigation_id: str, message_id: str, user_id: str, artifact: dict,
    email: str | None = None,
) -> str | None:
    spec = artifact.get("spec") or {}
    charts: list[ChartConfig] = []
    for chart in spec.get("charts", []):
        if not await usage.has_chart_capacity(user_id, email):
            await _append_event(
                db, investigation_id, "status",
                "Credits exhausted - some live dashboard charts were not saved.",
            )
            break
        value_columns = chart.get("value_columns") or []
        charts.append(ChartConfig(
            name=chart["title"],
            title=chart["title"],
            description=chart.get("description"),
            chart_type=chart["chart_type"],
            x_column=chart.get("x_column"),
            label_column=chart.get("x_column"),
            value_columns=value_columns,
            value_column=value_columns[0] if len(value_columns) == 1 else None,
            series_column=chart.get("series_column"),
            aggregation=chart.get("aggregation"),
            axis=ChartAxis(**(chart.get("axis") or {})),
            labels=chart.get("labels") or {},
            query=chart.get("query"),
            validated_at=chart.get("validated_at"),
        ))
        await usage.increment_charts(user_id)
    if not charts:
        return None
    now = datetime.now(timezone.utc)
    window = spec.get("time_window")
    dashboard = Dashboard(
        workspace_id=workspace_id,
        name=spec.get("title") or "Live dashboard",
        description=spec.get("description"),
        created_by=user_id,
        created_at=now,
        updated_at=now,
        source=spec["db_type"],
        connection_id=artifact.get("connection_id"),
        database=spec.get("database"),
        tables=spec.get("tables") or [],
        time_window=TimeWindow(**window) if window else None,
        message_id=message_id,
        real_time=True,
        charts=charts,
    )
    await db[DASHBOARDS].insert_one(dashboard.to_mongo())
    await usage.record_deliverable_usage(user_id, "dashboard")
    return dashboard.id


async def _persist_artifacts(
    db, workspace_id: str, investigation_id: str, message_id: str, user_id: str,
    chart_paths: list, artifacts: list, email: str | None = None,
    visualization_service: VisualizationService | None = None,
    dashboard_service: DashboardService | None = None,
) -> tuple[list, str | None, list, list]:
    s3 = get_s3_client()
    bucket = get_bucket_name()
    chart_ids: list = []
    report_id = None
    csv_file_ids: list = []
    dashboard_ids: list = []

    for artifact in artifacts:
        if artifact.get("type") != "live_dashboard":
            continue
        try:
            dashboard_id = None
            if dashboard_service and artifact.get("ref"):
                dashboard_id = await dashboard_service.persist_dashboard(
                    artifact["ref"], db, workspace_id, message_id, user_id, email,
                )
            if not dashboard_id:
                dashboard_id = await _persist_live_dashboard(
                    db, workspace_id, investigation_id, message_id, user_id, artifact, email,
                )
            if dashboard_id:
                dashboard_ids.append(dashboard_id)
        except Exception:
            logger.exception("failed to persist live dashboard %s", artifact.get("ref"))

    for chart in chart_paths:
        cid = chart.get("chart_id")
        ref = chart.get("location")

        if visualization_service and cid and visualization_service.get_by_id(cid):
            try:
                persisted_id = await visualization_service.persist_chart(
                    cid, db, workspace_id, message_id, user_id, email,
                )
                if persisted_id:
                    chart_ids.append(persisted_id)
                    continue
            except Exception:
                logger.exception("visualization_service failed to persist chart %s", cid)

        if not isinstance(ref, str) or not os.path.isfile(ref):
            continue
        try:
            if not await usage.has_chart_capacity(user_id, email):
                await _append_event(
                    db, investigation_id, "status",
                    "Credits exhausted - a chart was generated but not saved.",
                )
                continue
            chart_id = new_file_id()
            key = build_chart_key(workspace_id, chart_id)
            s3.upload_file(ref, bucket, key, ExtraArgs={"ContentType": "text/html"})
            chart_doc = Chart(
                id=chart_id, workspace_id=workspace_id, message_id=message_id,
                title=chart.get("title") or _artifact_title(ref), storage_key=key,
            )
            await db[CHARTS].insert_one(chart_doc.to_mongo())
            await usage.increment_charts(user_id)
            chart_ids.append(chart_id)
        except Exception:
            logger.exception("failed to persist chart %s", ref)
        finally:
            shutil.rmtree(os.path.dirname(ref), ignore_errors=True)

    for artifact in artifacts:
        ref = artifact.get("ref")
        kind = artifact.get("type")
        
        if kind not in ("report", "dashboard_bundle"):
            continue
        if not isinstance(ref, str) or not os.path.isfile(ref):
            continue

        try:
            if kind == "dashboard_bundle":
                bundle_chart_ids, bundle_dashboard_id = await _persist_dashboard_bundle(
                    db, s3, bucket, workspace_id, investigation_id, message_id, user_id, ref,
                    email,
                )
                chart_ids.extend(bundle_chart_ids)
                if bundle_dashboard_id:
                    dashboard_ids.append(bundle_dashboard_id)
            else:
                if not await usage.has_report_capacity(user_id, email):
                    await _append_event(
                        db, investigation_id, "status",
                        "Credits exhausted - file generated but not saved.",
                    )
                    continue
                new_report_id = new_file_id()
                is_markdown = ref.endswith(".md")
                ext = "md" if is_markdown else "csv"
                fmt = "markdown" if is_markdown else "csv"
                content_type = "text/markdown" if is_markdown else "text/csv"
                key = build_report_key(workspace_id, new_report_id, ext=ext)
                s3.upload_file(ref, bucket, key, ExtraArgs={"ContentType": content_type})
                report = Report(
                    id=new_report_id, workspace_id=workspace_id, message_id=message_id,
                    title=_artifact_title(ref), status="ready", format=fmt, storage_key=key,
                )
                await db[REPORTS].insert_one(report.to_mongo())
                await usage.record_deliverable_usage(user_id, "csv" if fmt == "csv" else "report")
                if fmt == "csv":
                    csv_file_ids.append(report.id)
                else:
                    report_id = report.id
        except Exception:
            logger.exception("failed to persist artifact %s", ref)
        finally:
            shutil.rmtree(os.path.dirname(ref), ignore_errors=True)

    return chart_ids, report_id, csv_file_ids, dashboard_ids


_background_tasks: set[asyncio.Task] = set()


_RETRY_FAILED = object()


async def _with_retries(coro_fn, *, attempts: int = 3, base_delay: float = 1.0, description: str = "operation"):
    last_exc: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            return await coro_fn()
        except Exception as exc:
            last_exc = exc
            logger.warning("%s failed (attempt %d/%d): %s", description, attempt, attempts, exc)
            if attempt < attempts:
                await asyncio.sleep(base_delay * attempt)
    logger.error("%s failed after %d attempt(s), giving up: %s", description, attempts, last_exc)
    return _RETRY_FAILED


async def _finalize_investigation_bookkeeping(
    ctx, db, investigation_id: str, chat_id: str, user_id: str, query: str, final_answer: str,
    files_used: list, artifact_refs: list, message_id: str | None = None, supersedes: str | None = None,
    agent: str | None = None, created_artifacts: list[dict] | None = None,
    token_usage: dict | None = None,
) -> None:
    inv_set: dict = {
        "status": "completed", "stage": "completed",
        "final_answer": final_answer, "completed_at": _now(),
    }
    if token_usage is not None:
        inv_set["token_usage"] = token_usage
    await _with_retries(
        lambda: db[INVESTIGATIONS].update_one(
            {"_id": investigation_id},
            {"$set": inv_set},
        ),
        description=f"investigation status update (investigation {investigation_id})",
    )

    usage_result = await _with_retries(
        lambda: usage.increment_messages(user_id),
        description=f"usage increment (investigation {investigation_id})",
    )
    if token_usage and token_usage.get("total_tokens", 0) > 0:
        await _with_retries(
            lambda: usage.record_token_usage(
                user_id,
                prompt_tokens=token_usage.get("prompt_tokens", 0),
                completion_tokens=token_usage.get("completion_tokens", 0),
                total_tokens=token_usage.get("total_tokens", 0),
                cost_usd=token_usage.get("cost_usd", 0.0),
            ),
            description=f"token usage increment (investigation {investigation_id})",
        )
    if usage_result is not _RETRY_FAILED:
        await _with_retries(
            lambda: db[INVESTIGATIONS].update_one(
                {"_id": investigation_id}, {"$set": {"usage_counted": True}},
            ),
            description=f"usage_counted flag update (investigation {investigation_id})",
        )

    memory_result = await _with_retries(
        lambda: ctx["redis"].enqueue_job(
            "update_chat_memory",
            chat_id=chat_id, user_id=user_id, query=query, response=final_answer,
            files_used=files_used, files_created=artifact_refs, requested_at=now_iso(),
            message_id=message_id, supersedes=supersedes, agent=agent,
            created_artifacts=created_artifacts,
        ),
        description=f"chat memory enqueue (investigation {investigation_id})",
    )
    if memory_result is not _RETRY_FAILED:
        await _with_retries(
            lambda: db[INVESTIGATIONS].update_one(
                {"_id": investigation_id}, {"$set": {"chat_memory_enqueued": True}},
            ),
            description=f"chat_memory_enqueued flag update (investigation {investigation_id})",
        )

    logger.info("investigation %s: background bookkeeping complete", investigation_id)


def _schedule_finalize(
    ctx, db, investigation_id: str, chat_id: str, user_id: str, query: str, final_answer: str,
    files_used: list, artifact_refs: list, message_id: str | None = None, supersedes: str | None = None,
    agent: str | None = None, created_artifacts: list[dict] | None = None,
    token_usage: dict | None = None,
) -> None:
    task = asyncio.create_task(
        _finalize_investigation_bookkeeping(
            ctx, db, investigation_id, chat_id, user_id, query, final_answer, files_used, artifact_refs,
            message_id, supersedes, agent=agent, created_artifacts=created_artifacts,
            token_usage=token_usage,
        )
    )
    _background_tasks.add(task)
    task.add_done_callback(_background_tasks.discard)


def _resolve_orchestrator_agent(orchestrator) -> str:
    try:
        completed = getattr(getattr(getattr(orchestrator, "tools", None), "state", None), "completed_tasks", []) or []
        agent_types = set()
        for task in completed:
            evt = getattr(task, "event_type", None)
            if evt in ("tabular", "database"):
                agent_types.add(evt)
            elif evt in ("document", "document_processor"):
                agent_types.add("document")
        if len(agent_types) == 1:
            return next(iter(agent_types))
    except Exception:
        pass
    return "orchestrator"


def _select_direct_route_files(catalog: FileCatalog, mentioned_file_ids: list, kind: str) -> list | None:
    if kind == "tabular":
        eligible = [
            e for e in catalog.browsable()
            if is_tabular_output_ref(e.output_ref) and e.file_type != "json"
        ]
    elif kind == "json":
        eligible = [e for e in catalog.browsable() if e.file_type == "json"]
    else:
        eligible = [e for e in catalog.browsable() if e.file_type in ("pdf", "txt")]

    if not eligible:
        return None

    if mentioned_file_ids:
        matched = [e for e in eligible if e.file_id in mentioned_file_ids]
        return matched or None

    if len(eligible) == 1:
        return eligible

    return None


def _tabular_findings_artifacts(findings) -> list[dict]:
    """Extract durable artifacts (charts, dashboards) for cross-turn memory; omit ephemeral staging tables."""
    items: list[dict] = []
    seen: set[str] = set()
    for chart in getattr(findings, "charts", None) or []:
        cid = chart.get("chart_id") or chart.get("location")
        if cid and cid not in seen:
            seen.add(cid)
            items.append({"id": cid, "kind": "chart", "title": chart.get("title") or ""})
    for bundle in getattr(findings, "dashboard_bundles", None) or []:
        if isinstance(bundle, dict):
            bid = bundle.get("manifest_path") or bundle.get("title")
            if bid and bid not in seen:
                seen.add(bid)
                items.append({"id": bid, "kind": "dashboard", "title": bundle.get("title") or "Live dashboard"})
    return items


async def _run_tabular_direct(
    catalog: FileCatalog, storage: LocalParquetStore, chat_id: str, sandbox_manager,
    workspace_id: str, query: str, mentioned_file_ids: list, on_event, result_collector: FinalResultCollector,
    thread_context: dict | None = None, chart_capacity_checker=None, cancel_check=None, ask_user=None,
    constraints: dict | None = None, visualization_service=None, table_service=None, file_service=None,
    dashboard_service=None, on_agent_complete=None,
) -> OrchestratorResult | None:
    entries = _select_direct_route_files(catalog, mentioned_file_ids, "tabular")
    if entries is None:
        return None

    assigned_files = [TabularFileRef(file_id=e.file_id, filename=e.filename) for e in entries]
    agent = TabularAgent(
        assigned_files, storage=storage, workspace_id=workspace_id,
        chat_id=chat_id, sandbox_manager=sandbox_manager, direct_route=True,
        reports_dir=engine_bootstrap.REPORTS_ROOT, chart_capacity_checker=chart_capacity_checker,
        visualization_service=visualization_service, table_service=table_service,
        file_service=file_service, dashboard_service=dashboard_service,
    )
    findings = await agent.run(
        query, constraints=constraints or {}, on_event=on_event, thread_context=thread_context,
        cancel_check=cancel_check, ask_user=ask_user,
    )
    raw_files = getattr(findings, "files_used", None) or [e.file_id for e in entries]
    files_used = collapse_file_refs(raw_files)
    if on_agent_complete is not None:
        on_agent_complete(
            "tabular", query, findings.summary, files_used, _tabular_findings_artifacts(findings),
        )
    result_collector.add_tabular_findings(
        findings, "invoke_tabular_agent", files_used,
    )
    return OrchestratorResult(
        final_answer=findings.summary, chart_paths=result_collector.chart_paths,
        artifacts=result_collector.artifacts, files_used=result_collector.files_used,
        open_questions=[], follow_up_questions=findings.follow_up_questions,
    )


async def _run_json_direct(
    catalog: FileCatalog, storage: LocalParquetStore, chat_id: str,
    workspace_id: str, query: str, mentioned_file_ids: list, on_event, result_collector: FinalResultCollector,
    thread_context: dict | None = None, cancel_check=None, ask_user=None,
    constraints: dict | None = None, visualization_service=None, table_service=None, file_service=None,
    on_agent_complete=None,
) -> OrchestratorResult | None:
    entries = _select_direct_route_files(catalog, mentioned_file_ids, "json")
    if entries is None:
        return None

    assigned_files = [JsonFileRef(file_id=e.file_id, filename=e.filename) for e in entries]
    agent = JsonAgent(
        assigned_files,
        storage=storage,
        workspace_id=workspace_id,
        chat_id=chat_id,
        direct_route=True,
        reports_dir=engine_bootstrap.REPORTS_ROOT,
        visualization_service=visualization_service,
        table_service=table_service,
        file_service=file_service,
    )
    findings = await agent.run(
        query,
        constraints=constraints or {},
        on_event=on_event,
        thread_context=thread_context,
        cancel_check=cancel_check,
        ask_user=ask_user,
    )
    files_used = [e.file_id for e in entries]
    if on_agent_complete is not None:
        on_agent_complete(
            "json",
            query,
            findings.summary,
            files_used,
            _tabular_findings_artifacts(findings),
            executed=format_json_executed(getattr(findings, "query_results", None)),
        )
    result_collector.add_json_findings(findings, "invoke_json_agent", files_used)
    return OrchestratorResult(
        final_answer=findings.summary,
        chart_paths=result_collector.chart_paths,
        artifacts=result_collector.artifacts,
        files_used=result_collector.files_used,
        open_questions=[],
        follow_up_questions=findings.follow_up_questions,
    )


async def _run_document_direct(
    catalog: FileCatalog, vector_store, query: str, mentioned_file_ids: list, on_event,
    result_collector: FinalResultCollector, thread_context: dict | None = None, cancel_check=None,
    ask_user=None, constraints: dict | None = None, file_service=None, on_agent_complete=None,
) -> OrchestratorResult | None:
    entries = _select_direct_route_files(catalog, mentioned_file_ids, "document")
    if entries is None:
        return None

    assigned_files = [FileRef(file_id=e.file_id) for e in entries]
    metadata_brief = build_document_metadata_brief(catalog, vector_store, [e.file_id for e in entries])
    agent = DocumentAgent(assigned_files, vector_store=vector_store, direct_route=True, file_service=file_service)
    findings = await agent.run(
        query, constraints=constraints or {}, on_event=on_event, metadata_brief=metadata_brief,
        thread_context=thread_context, cancel_check=cancel_check, ask_user=ask_user,
    )
    files_used = getattr(findings, "files_used", None) or [e.file_id for e in entries]
    if on_agent_complete is not None:
        doc_artifacts = [
            {"id": ref, "kind": "table", "title": ""}
            for ref in (getattr(findings, "artifact_refs", None) or [])
            if ref
        ]
        on_agent_complete("document", query, findings.summary, files_used, doc_artifacts)
    result_collector.add_document_findings(
        findings, "invoke_document_agent", files_used,
    )
    return OrchestratorResult(
        final_answer=findings.summary, chart_paths=result_collector.chart_paths,
        artifacts=result_collector.artifacts, files_used=result_collector.files_used,
        open_questions=[], follow_up_questions=findings.follow_up_questions,
    )


async def _run_database_direct(
    database_access, database_connections: list, query: str, on_event,
    result_collector: FinalResultCollector, thread_context: dict | None = None,
    cancel_check=None, ask_user=None, constraints: dict | None = None,
    visualization_service=None, dashboard_service=None, workspace_id: str = "default",
    on_agent_complete=None,
) -> OrchestratorResult | None:
    if not database_connections:
        return None

    connection_id = None
    if len(database_connections) == 1:
        connection_id = database_connections[0].get("connection_id")

    connection_manager = ConnectionManager(database_access)
    agent = DatabaseAgent(
        connection_manager=connection_manager,
        available_connections=database_connections,
        visualization_service=visualization_service,
        dashboard_service=dashboard_service,
        workspace_id=workspace_id,
        reports_dir=engine_bootstrap.REPORTS_ROOT,
        direct_route=True,
    )
    findings = await agent.run(
        query, connection_id=connection_id, constraints=constraints or {}, on_event=on_event,
        thread_context=thread_context, cancel_check=cancel_check, ask_user=ask_user,
    )
    if on_agent_complete is not None:
        on_agent_complete(
            "database",
            query,
            findings.summary,
            [],
            database_findings_artifacts(findings),
            executed=format_database_executed(getattr(findings, "query_results", None)),
        )
    result_collector.add_database_findings(
        findings, "invoke_database_agent", findings.connection_id or connection_id or "direct",
    )
    return OrchestratorResult(
        final_answer=findings.summary, chart_paths=result_collector.chart_paths,
        artifacts=result_collector.artifacts, files_used=result_collector.files_used,
        open_questions=[], follow_up_questions=findings.follow_up_questions,
    )


async def run_investigation(
    ctx, investigation_id: str, chat_id: str, workspace_id: str, user_id: str, query: str,
    file_ids: list[str] | None = None, requested_at: str | None = None, route: str | None = None,
    email: str | None = None,
) -> None:
    picked_up_at = log_job_picked_up(
        logger, ctx, "run_investigation", requested_at=requested_at,
        investigation_id=investigation_id, chat_id=chat_id,
    )

    try:
        from monitoring import trace_scope
        monitoring_cm = trace_scope(
            investigation_id,
            tags={
                "chat_id": chat_id,
                "workspace_id": workspace_id,
                "user_id": user_id or "",
                "user_email": email or "",
                "route": route or "orchestrator",
                "query": query or "",
                "investigation_id": investigation_id,
            },
        )
    except Exception:
        monitoring_cm = nullcontext()

    monitoring_cm.__enter__()

    sandbox_manager = ctx["sandbox_manager"]

    mentioned_file_ids = file_ids or []
    if mentioned_file_ids:
        logger.info("investigation %s: received %d @-mentioned file id(s): %s",
                    investigation_id, len(mentioned_file_ids), mentioned_file_ids)
    db = get_db()

    retry = await _retry_context(db, investigation_id)
    constraints = retry_constraints(retry["retry_mode"], retry["previous_answer"])
    if retry["retry_of"]:
        logger.info(
            "investigation %s: regenerating message %s (mode=%s)",
            investigation_id, retry["retry_of"], retry["retry_mode"],
        )

    result_collector = FinalResultCollector()

    async def chart_capacity_checker() -> bool:
        return await usage.has_chart_capacity(user_id, email)

    async def on_event(event: dict) -> None:
        data = event.get("data")
        if data is None:
            data = {k: v for k, v in event.items() if k not in ("type", "message")}
        await _append_event(db, investigation_id, event.get("type", "status"), event.get("message", ""), data)

    async def cancel_check() -> bool:
        return await _is_cancelled(db, investigation_id)

    ask_user = _make_ask_user(db, investigation_id, cancel_check)

    await _set_stage(db, investigation_id, "building_catalog")
    storage = ctx["storage"]
    catalog_start = time.perf_counter()
    catalog, skipped_files = await _build_catalog(db, workspace_id, storage)
    logger.info(
        "investigation %s: catalog built in %.1fms (%d file(s), %d skipped)",
        investigation_id, (time.perf_counter() - catalog_start) * 1000,
        len(catalog.entries), len(skipped_files),
    )

    vector_store = ctx["vector_store"]
    memory = LongTermMemory(path=os.path.join(engine_bootstrap.MEMORY_ROOT, f"{user_id}.json"))

    root_parquet = getattr(storage, "root_dir", getattr(engine_bootstrap, "PARQUET_ROOT", "data/parquet"))
    file_service = FileSystemService(catalog=catalog, db=db, storage_root=root_parquet)
    visualization_service = VisualizationService(output_dir=engine_bootstrap.REPORTS_ROOT)
    dashboard_service = DashboardService(output_dir=engine_bootstrap.REPORTS_ROOT)
    table_service = TableArtifactService(root_dir=root_parquet)

    database_access = WorkspaceDatabaseAccess(db, workspace_id)
    try:
        database_connections = await database_access.summaries()
    except Exception:
        logger.exception("investigation %s: failed to load database connections", investigation_id)
        database_connections = []

    direct_route = None
    if intent_router.is_enabled() and retry["retry_mode"] not in ORCHESTRATOR_ONLY_MODES and route != "orchestrator":
        if route == "database" and database_connections:
            direct_route = "database"
        elif route == "json":
            direct_route = "json"
        elif route == "document":
            direct_route = "document"
        elif route == "tabular":
            has_non_json_tabular = _select_direct_route_files(catalog, mentioned_file_ids, "tabular") is not None
            has_json_target = _select_direct_route_files(catalog, mentioned_file_ids, "json") is not None
            if has_non_json_tabular and not database_connections:
                direct_route = "tabular"
            elif has_json_target and not has_non_json_tabular and not database_connections:
                direct_route = "json"
            elif not catalog.browsable() and not mentioned_file_ids and database_connections:
                direct_route = "database"
        elif not catalog.browsable() and database_connections and not mentioned_file_ids:
            direct_route = "database"

    if skipped_files:
        await on_event({
            "type": "status",
            "message": (
                f"{len(skipped_files)} file(s) need to be re-uploaded (missing from local "
                f"storage) and were excluded from this investigation: {', '.join(skipped_files)}"
            ),
            "data": {"skipped_files": skipped_files},
        })

    thread_context = await _thread_context(db, chat_id)
    thread_context = await _maybe_prune_thread_context(
        db, chat_id, thread_context, query, on_event, agent_key=direct_route or "orchestrator",
    )

    def on_agent_complete(
        agent_name: str,
        agent_query: str,
        agent_response: str,
        files_used: list | None = None,
        created_artifacts: list[dict] | None = None,
        executed: str | None = None,
    ) -> None:
        async def _enqueue():
            await _with_retries(
                lambda: ctx["redis"].enqueue_job(
                    "summarize_agent_turn",
                    chat_id=chat_id,
                    investigation_id=investigation_id,
                    agent_name=agent_name,
                    query=agent_query,
                    response=agent_response,
                    files_used=list(files_used or []),
                    created_artifacts=list(created_artifacts or []),
                    requested_at=now_iso(),
                    executed=executed,
                ),
                description=f"agent turn summary enqueue ({agent_name}, investigation {investigation_id})",
            )

        task = asyncio.create_task(_enqueue())
        _background_tasks.add(task)
        task.add_done_callback(_background_tasks.discard)

    langfuse = get_langfuse_client()
    langfuse_cm = nullcontext()
    if langfuse is not None:
        try:
            from langfuse import propagate_attributes
            langfuse_cm = propagate_attributes(
                user_id=user_id,
                session_id=chat_id,
                trace_name="investigation",
                metadata={
                    "investigation_id": investigation_id,
                    "workspace_id": workspace_id,
                    "route": direct_route or "orchestrator",
                },
            )
        except Exception:
            logger.exception(
                "failed to build Langfuse propagate_attributes context (SDK version mismatch?) - "
                "continuing without Langfuse user/session correlation for this investigation"
            )
            langfuse_cm = nullcontext()

    span_cm = _tracer.start_as_current_span(
        "investigation.run",
        attributes={
            "investigation.id": investigation_id,
            "chat.id": chat_id,
            "workspace.id": workspace_id,
            "user.id": user_id or "",
            "route": direct_route or "orchestrator",
        },
    )
    span_cm.__enter__()

    try:
        langfuse_cm.__enter__()
    except Exception:
        logger.exception("failed to enter Langfuse propagate_attributes context - continuing without it")
        langfuse_cm = nullcontext()
        langfuse_cm.__enter__()

    async def _dispatch(ctx_thread_context: dict):
        result = None
        target_agent = direct_route or "orchestrator"

        try:
            from monitoring.wrappers.base import trace_span
            from monitoring.schema import StepType
            assign_span_cm = trace_span(
                name=f"assign_agent_{target_agent}",
                component="workflow.dispatcher",
                step_type=StepType.ROUTER.value,
                inputs={"target_agent": target_agent, "direct_route": direct_route, "query": query},
                tags={"assigned_agent": target_agent, "route": target_agent, "query": query},
            )
        except Exception:
            assign_span_cm = nullcontext()

        with assign_span_cm as assign_span:
            if direct_route == "tabular":
                result = await _run_tabular_direct(
                    catalog, storage, chat_id, sandbox_manager, workspace_id, query,
                    mentioned_file_ids, on_event, result_collector, ctx_thread_context,
                    chart_capacity_checker, cancel_check, ask_user, constraints,
                    visualization_service=visualization_service,
                    table_service=table_service,
                    file_service=file_service,
                    dashboard_service=dashboard_service,
                    on_agent_complete=on_agent_complete,
                )
                if result is None:
                    logger.info(
                        "investigation %s: tabular direct-route unsafe (no unambiguous file "
                        "selection) - falling back to the Orchestrator", investigation_id,
                    )
            elif direct_route == "json":
                result = await _run_json_direct(
                    catalog, storage, chat_id, workspace_id, query,
                    mentioned_file_ids, on_event, result_collector, ctx_thread_context,
                    cancel_check, ask_user, constraints,
                    visualization_service=visualization_service,
                    table_service=table_service,
                    file_service=file_service,
                    on_agent_complete=on_agent_complete,
                )
                if result is None:
                    logger.info(
                        "investigation %s: json direct-route unsafe (no unambiguous file "
                        "selection) - falling back to the Orchestrator", investigation_id,
                    )
            elif direct_route == "document":
                result = await _run_document_direct(
                    catalog, vector_store, query, mentioned_file_ids, on_event, result_collector,
                    ctx_thread_context, cancel_check, ask_user, constraints,
                    file_service=file_service, on_agent_complete=on_agent_complete,
                )
                if result is None:
                    logger.info(
                        "investigation %s: document direct-route unsafe (no unambiguous file "
                        "selection) - falling back to the Orchestrator", investigation_id,
                    )
            elif direct_route == "database":
                result = await _run_database_direct(
                    database_access, database_connections, query, on_event, result_collector,
                    ctx_thread_context, cancel_check, ask_user, constraints,
                    visualization_service=visualization_service,
                    dashboard_service=dashboard_service,
                    workspace_id=workspace_id,
                    on_agent_complete=on_agent_complete,
                )
                if result is None:
                    logger.info(
                        "investigation %s: database direct-route unsafe (no connections available) - "
                        "falling back to the Orchestrator", investigation_id,
                    )

            handling_agent = "orchestrator"
            if result is not None:
                handling_agent = direct_route
                logger.info(
                    "investigation %s: handled directly by the %s agent (Orchestrator skipped)",
                    investigation_id, direct_route,
                )
            else:
                orchestrator = OrchestratorAgent(
                    catalog, vector_store=vector_store, memory=memory, storage=storage,
                    reports_dir=engine_bootstrap.REPORTS_ROOT, chat_id=chat_id,
                    sandbox_manager=sandbox_manager, result_collector=result_collector,
                    chart_capacity_checker=chart_capacity_checker, database_access=database_access,
                    visualization_service=visualization_service,
                    dashboard_service=dashboard_service,
                    table_service=table_service,
                    file_service=file_service,
                )
                result = await orchestrator.run(
                    query, workspace_id=workspace_id, constraints=constraints, thread_context=ctx_thread_context,
                    on_event=on_event, cancel_check=cancel_check, ask_user=ask_user,
                    database_connections=database_connections, mentioned_file_ids=mentioned_file_ids,
                    on_agent_complete=on_agent_complete,
                )
                handling_agent = _resolve_orchestrator_agent(orchestrator)

            if assign_span and hasattr(assign_span, "set_output"):
                assign_span.set_output("assigned_agent", handling_agent)
                assign_span.set_output("status", "completed")

        return result, handling_agent

    try:
        try:
            await on_event({
                "type": "status",
                "message": "Picked up your request",
            })
            await _set_stage(db, investigation_id, "running")

            try:
                from llm_provider.events import bind_event_callback
            except Exception:
                bind_event_callback = None

            dispatch_cm = bind_event_callback(on_event) if bind_event_callback is not None else nullcontext()
            with dispatch_cm:
                try:
                    result, handling_agent = await _dispatch(_without_turn(thread_context, retry["retry_of"], query))
                except Exception as exc:
                    error_info = classify_llm_error(exc)
                    active_key = direct_route or "orchestrator"
                    turns_map = normalize_recent_turns(thread_context.get("recent_turns"))
                    active_turns = turns_map.get(active_key, [])
                    safe_to_retry = (
                        error_info.kind == "token_limit"
                        and len(active_turns) > 1
                        and not result_collector.chart_paths
                        and not result_collector.artifacts
                    )
                    if safe_to_retry:
                        await on_event({
                            "type": "status",
                            "message": "Hit the AI provider's token limit - compressing context and retrying...",
                        })
                        await _set_stage(db, investigation_id, "retrying")
                        new_summary, kept_turns = await compress_context(
                            thread_context.get("summary", ""), active_turns,
                        )
                        updated_map = {**turns_map, active_key: kept_turns}
                        thread_context = {**thread_context, "summary": new_summary, "recent_turns": updated_map}
                        await db[CHATS].update_one(
                            {"_id": chat_id}, {"$set": {"summary": new_summary, "recent_turns": updated_map}},
                        )
                        await _set_stage(db, investigation_id, "running")
                        result, handling_agent = await _dispatch(_without_turn(thread_context, retry["retry_of"], query))
                    else:
                        raise
        except InvestigationCancelled:
            _investigation_outcomes.add(1, {"route": direct_route or "orchestrator", "outcome": "cancelled"})
            await db[INVESTIGATIONS].update_one(
                {"_id": investigation_id},
                {"$set": {"status": "cancelled", "stage": "cancelled", "completed_at": _now()}},
            )
            logger.info("investigation %s cancelled", investigation_id)
            return
        except Exception as exc:
            logger.exception("investigation %s failed", investigation_id)
            error_info = classify_llm_error(exc)
            if error_info.kind == "rate_limit":
                user_facing = (
                    "All configured AI providers are temporarily rate-limited. Please retry in a few seconds."
                )
            elif error_info.kind != "unknown":
                user_facing = error_info.user_message
            else:
                user_facing = f"Something went wrong while investigating: {exc}"
            failed_step = direct_route or "orchestrator"

            # Record explicit failed step span in monitoring traces
            try:
                import traceback
                from monitoring.wrappers.base import trace_span
                from monitoring.schema import SpanStatus
                with trace_span(
                    name=f"failed_step_{failed_step}",
                    component="investigation.error",
                    step_type="custom",
                    trace_id=investigation_id,
                    inputs={"query": query, "failed_step": failed_step, "error_type": error_info.kind},
                    tags={"investigation_id": investigation_id, "query": query, "error_type": error_info.kind},
                ) as err_span:
                    err_span.status = SpanStatus.ERROR.value
                    err_span.error = {
                        "type": type(exc).__name__,
                        "message": str(exc),
                        "traceback": traceback.format_exc(),
                        "error_type": error_info.kind,
                        "user_message": user_facing,
                    }
            except Exception:
                logger.exception("failed to record error span for investigation %s", investigation_id)

            if retry["retry_of"]:
                _investigation_outcomes.add(1, {"route": direct_route or "orchestrator", "outcome": "failed"})
                await _append_event(
                    db, investigation_id, "error", user_facing,
                    {
                        "error_type": error_info.kind,
                        "error_message": str(exc)[:2000],
                        "failed_step": failed_step,
                        "reason": str(exc),
                        "retry_of": retry["retry_of"],
                        "kept_previous": True,
                    },
                )
                await db[INVESTIGATIONS].update_one(
                    {"_id": investigation_id},
                    {"$set": {
                        "status": "failed", "stage": "failed", "completed_at": _now(),
                        "error_type": error_info.kind, "error_message": str(exc)[:2000],
                    }},
                )
                return

            message = Message(
                chat_id=chat_id, role="assistant",
                content=user_facing,
                investigation_id=investigation_id,
                reply_to=retry["reply_to"],
            )
            chart_ids: list = []
            report_id = None
            csv_file_ids: list = []
            dashboard_ids: list = []
            if result_collector.chart_paths or result_collector.artifacts:
                try:
                    chart_ids, report_id, csv_file_ids, dashboard_ids = await _persist_artifacts(
                        db, workspace_id, investigation_id, message.id, user_id,
                        result_collector.chart_paths, result_collector.artifacts, email,
                        visualization_service=visualization_service,
                        dashboard_service=dashboard_service,
                    )
                except Exception:
                    logger.exception(
                        "investigation %s: failed to persist partial results after error",
                        investigation_id,
                    )
                if chart_ids or report_id or csv_file_ids or dashboard_ids:
                    message.content += (
                        "\n\n_Some results were produced before this error - see below._"
                    )
            message.chart_ids = chart_ids
            message.report_id = report_id
            message.csv_file_ids = csv_file_ids
            message.dashboard_ids = dashboard_ids
            message.files_used = result_collector.files_used

            token_usage = None
            try:
                from monitoring import get_monitoring_store
                token_usage = get_monitoring_store().get_trace_usage_summary(investigation_id)
                if token_usage is not None:
                    token_usage["billed_cost_usd"] = round(
                        float(token_usage.get("cost_usd", 0.0) or 0.0) * usage.credit_markup_multiplier(),
                        8,
                    )
            except Exception:
                logger.debug("investigation %s: failed to collect failed trace token_usage", investigation_id, exc_info=True)
            if token_usage is not None:
                message.token_usage = token_usage
                if token_usage.get("total_tokens", 0) > 0:
                    try:
                        await usage.record_token_usage(
                            user_id,
                            prompt_tokens=token_usage.get("prompt_tokens", 0),
                            completion_tokens=token_usage.get("completion_tokens", 0),
                            total_tokens=token_usage.get("total_tokens", 0),
                            cost_usd=token_usage.get("cost_usd", 0.0),
                        )
                    except Exception:
                        logger.debug("investigation %s: failed to record failed run token usage", investigation_id, exc_info=True)

            _investigation_outcomes.add(1, {"route": direct_route or "orchestrator", "outcome": "failed"})
            await _append_event(
                db, investigation_id, "error", user_facing,
                {
                    "error_type": error_info.kind,
                    "error_message": str(exc)[:2000],
                    "failed_step": failed_step,
                    "reason": str(exc),
                },
            )
            inv_fail_set = {
                "status": "failed", "stage": "failed", "completed_at": _now(),
                "error_type": error_info.kind, "error_message": str(exc)[:2000],
            }
            if token_usage is not None:
                inv_fail_set["token_usage"] = token_usage
            await db[INVESTIGATIONS].update_one(
                {"_id": investigation_id},
                {"$set": inv_fail_set},
            )
            await db[MESSAGES].insert_one(message.to_mongo())
            return

        await _set_stage(db, investigation_id, "persisting_results")
        token_usage = None
        try:
            from monitoring import get_monitoring_store
            token_usage = get_monitoring_store().get_trace_usage_summary(investigation_id)
            if token_usage is not None:
                token_usage["billed_cost_usd"] = round(
                    float(token_usage.get("cost_usd", 0.0) or 0.0) * usage.credit_markup_multiplier(),
                    8,
                )
        except Exception:
            logger.debug("investigation %s: failed to collect trace token_usage", investigation_id, exc_info=True)

        message = Message(
            chat_id=chat_id, role="assistant", content=result.final_answer, investigation_id=investigation_id,
            follow_up_questions=result.follow_up_questions, files_used=result.files_used,
            token_usage=token_usage,
            reply_to=retry["reply_to"],
            version=retry["previous_version"] + 1 if retry["retry_of"] else 1,
            retry_of=retry["retry_of"],
            retry_mode=retry["retry_mode"],
        )
        chart_ids, report_id, csv_file_ids, dashboard_ids = await _persist_artifacts(
            db, workspace_id, investigation_id, message.id, user_id,
            result.chart_paths, result.artifacts, email,
            visualization_service=visualization_service,
            dashboard_service=dashboard_service,
        )
        message.chart_ids = chart_ids
        message.report_id = report_id
        message.csv_file_ids = csv_file_ids
        message.dashboard_ids = dashboard_ids
        await db[MESSAGES].insert_one(message.to_mongo())
        if retry["retry_of"]:
            await _supersede(db, retry["retry_of"], message.id)
        _investigation_outcomes.add(1, {"route": direct_route or "orchestrator", "outcome": "completed"})
        await _append_event(
            db, investigation_id, "completed", "Investigation complete.",
            {
                "message_id": message.id, "chart_ids": chart_ids, "report_id": report_id,
                "dashboard_ids": dashboard_ids, "replaces_message_id": retry["retry_of"],
                "token_usage": token_usage,
            },
        )
        logger.info(
            "investigation %s: result sent (message %s, %d chart(s), report=%s, %d csv(s), tokens=%s, cost=$%s); "
            "finalizing bookkeeping in background",
            investigation_id, message.id, len(chart_ids), report_id, len(csv_file_ids),
            token_usage.get("total_tokens") if token_usage else None,
            token_usage.get("cost_usd") if token_usage else None,
        )

        created_artifacts = _build_turn_artifacts(
            result, chart_ids, report_id, csv_file_ids, dashboard_ids,
        )
        durable_artifact_ids = [a["id"] for a in created_artifacts if a.get("id")]
        _schedule_finalize(
            ctx, db, investigation_id, chat_id, user_id, query, result.final_answer,
            result.files_used, durable_artifact_ids, message.id, retry["retry_of"],
            agent=handling_agent, created_artifacts=created_artifacts,
            token_usage=token_usage,
        )
    finally:
        staged_ids = table_service.staged_ids() if hasattr(table_service, "staged_ids") else []
        if staged_ids:
            try:
                await ctx["redis"].enqueue_job(
                    "cleanup_staged_artifacts",
                    workspace_id=workspace_id,
                    file_ids=staged_ids,
                    requested_at=now_iso(),
                )
            except Exception:
                logger.exception(
                    "investigation %s: failed to enqueue cleanup_staged_artifacts for %d file(s)",
                    investigation_id, len(staged_ids),
                )
        log_job_finished(logger, "run_investigation", picked_up_at, investigation_id=investigation_id, chat_id=chat_id)
        try:
            monitoring_cm.__exit__(None, None, None)
            from monitoring import get_monitoring_store
            get_monitoring_store().export_trace_to_file(investigation_id)
        except Exception:
            logger.exception("investigation %s: failed to finalize monitoring trace", investigation_id)
        try:
            langfuse_cm.__exit__(None, None, None)
        except Exception:
            logger.exception(
                "investigation %s: langfuse_cm.__exit__ raised - context bookkeeping only, "
                "the investigation result itself is unaffected", investigation_id,
            )
        try:
            span_cm.__exit__(None, None, None)
        except Exception:
            logger.exception(
                "investigation %s: span_cm.__exit__ raised - context bookkeeping only, the "
                "investigation result itself is unaffected", investigation_id,
            )
