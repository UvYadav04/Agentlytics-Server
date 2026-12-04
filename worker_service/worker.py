import asyncio
import logging
import os
import time

from arq import cron
from arq.worker import func as arq_func

from worker_service import engine_bootstrap
from worker_service.tasks.dashboard_refresh import refresh_dashboard
from worker_service.tasks.database_connections import purge_expired_database_credentials
from worker_service.tasks.google_sheets import sync_google_sheet
from worker_service.tasks.ingestion import purge_file_artifacts, run_ingestion
from worker_service.tasks.investigation import (
    cleanup_staged_artifacts,
    run_investigation,
    summarize_agent_turn,
    update_chat_memory,
)
from worker_service.tasks.reconciliation import reconcile_stuck_investigations

from analyzerEngine.ingestion.storage.local_store import LocalParquetStore
from analyzerEngine.sandbox.sandbox_manager import get_manager as get_sandbox_manager
from analyzerEngine.vectordb.chroma_store import ChromaVectorStore

from shared.db import close_client, ensure_indexes
from shared.logging_config import configure_logging
from shared.redis_client import close_redis, get_arq_redis_settings, get_redis

configure_logging("worker_service")

logging.getLogger("autogen_core.events").setLevel(logging.WARNING)

_ARQ_QUEUE_KEY = "arq:queue"
_queue_size_cache = {"value": 0}


async def _poll_queue_size():
    redis = get_redis()
    while True:
        try:
            _queue_size_cache["value"] = await redis.zcard(_ARQ_QUEUE_KEY)
        except Exception:
            logging.getLogger("worker").exception("failed to poll arq queue size - leaving last known value")
        await asyncio.sleep(15)


async def _warm_vector_store(vector_store: ChromaVectorStore) -> None:
    warm_start = time.perf_counter()
    try:
        await asyncio.to_thread(vector_store.warmup)
        logging.getLogger("worker").info(
            "vector store warmed in %.1fms", (time.perf_counter() - warm_start) * 1000,
        )
    except Exception:
        logging.getLogger("worker").exception(
            "failed to warm vector store at startup - continuing without it; "
            "vector operations will retry connecting on demand"
        )


async def on_startup(ctx):
    try:
        await ensure_indexes()
    except Exception:
        logging.getLogger("worker").exception(
            "on_startup: ensure_indexes failed - worker cannot start without a working Mongo "
            "connection, re-raising so the process exits with a clear traceback instead of "
            "hanging or crashing silently"
        )
        raise

    metrics_port = os.environ.get("PROMETHEUS_METRICS_PORT")
    if metrics_port:
        try:
            start_prometheus_metrics_server(int(metrics_port))
        except Exception:
            logging.getLogger("worker").exception(
                "failed to start Prometheus metrics server on port %s - continuing without it",
                metrics_port,
            )

    ctx["queue_size_poll_task"] = asyncio.create_task(_poll_queue_size())

    try:
        ctx["storage"] = LocalParquetStore(root_dir=engine_bootstrap.PARQUET_ROOT)
        ctx["vector_store"] = ChromaVectorStore()
        sandbox_manager = get_sandbox_manager(socket_root=engine_bootstrap.SANDBOX_SOCKET_ROOT)
        ctx["sandbox_manager"] = sandbox_manager
    except Exception:
        logging.getLogger("worker").exception(
            "on_startup: failed to construct storage/vector_store/sandbox_manager - re-raising "
            "so the crash reason is visible in logs instead of the container just exiting"
        )
        raise

    ctx["vector_store_warm_task"] = asyncio.create_task(_warm_vector_store(ctx["vector_store"]))

    warm_start = time.perf_counter()
    try:
        await asyncio.to_thread(sandbox_manager.warm_pool)
        logging.getLogger("worker").info(
            "sandbox pool warmed to min_size=%d in %.1fms",
            sandbox_manager.min_size, (time.perf_counter() - warm_start) * 1000,
        )
    except Exception:
        logging.getLogger("worker").exception(
            "failed to warm the sandbox pool at startup - continuing without it; the pool "
            "will grow on-demand as executions come in"
        )

    logging.getLogger("worker").info("worker started, engine loaded from %s", engine_bootstrap.ENGINE_DIR)


async def on_shutdown(ctx):
    for task_key in ("queue_size_poll_task", "vector_store_warm_task"):
        task = ctx.get(task_key)
        if task is not None:
            task.cancel()
    sandbox_manager = ctx.get("sandbox_manager")
    if sandbox_manager is not None:
        await asyncio.to_thread(sandbox_manager.shutdown_all)
    await close_redis()
    await close_client()


class WorkerSettings:
    functions = [
        run_ingestion,
        sync_google_sheet,
        purge_file_artifacts,
        run_investigation,
        refresh_dashboard,
        arq_func(update_chat_memory, max_tries=5),
        arq_func(summarize_agent_turn, max_tries=5),
        arq_func(cleanup_staged_artifacts, max_tries=3),
    ]
    cron_jobs = [
        cron(reconcile_stuck_investigations, minute=set(range(0, 60, 5)), timeout=300),
        cron(purge_expired_database_credentials, minute=set(range(0, 60, 15)), timeout=120),
    ]
    redis_settings = get_arq_redis_settings()
    on_startup = on_startup
    on_shutdown = on_shutdown
    job_timeout = 1800
    max_jobs = 4
    poll_delay = 0.05
