from shared.admin import is_admin_email
from shared.config import get_settings
from shared.db import get_db
from shared.models.message import COLLECTION as MESSAGES
from shared.models.usage import COLLECTION as USAGE
from shared.models.usage import Usage


def _limit(key: str, default: int) -> int:
    return int(get_settings().get(key, str(default)) or default)


def _float_setting(key: str, default: float) -> float:
    raw = get_settings().get(key)
    if raw is None or str(raw).strip() == "":
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def initial_credits_usd() -> float:
    return max(0.0, _float_setting("INITIAL_CREDITS_USD", 5.0))


def credit_markup_multiplier() -> float:
    return max(1.0, _float_setting("CREDIT_MARKUP_MULTIPLIER", 3.0))


def report_cost_usd() -> float:
    return max(0.0, _float_setting("REPORT_GENERATION_COST_USD", 0.50))


def csv_cost_usd() -> float:
    return max(0.0, _float_setting("CSV_GENERATION_COST_USD", 0.50))


def dashboard_cost_usd() -> float:
    return max(0.0, _float_setting("DASHBOARD_GENERATION_COST_USD", 1.00))


def credits_remaining(u: Usage) -> float:
    return round(max(0.0, float(u.credits_granted_usd) - float(u.credits_used_usd)), 6)


def messages_limit() -> int:
    return 0


def messages_per_chat_limit() -> int:
    return 0


def charts_limit() -> int:
    return 0


def reports_limit() -> int:
    return 0


def chats_limit() -> int:
    return 0


def workspaces_limit() -> int:
    return _limit("FREE_TIER_WORKSPACES", 2)


async def get_or_create_usage(user_id: str) -> Usage:
    db = get_db()
    doc = await db[USAGE].find_one({"user_id": user_id})
    if doc is not None:
        return Usage.from_mongo(doc)
    usage = Usage(user_id=user_id, credits_granted_usd=initial_credits_usd())
    await db[USAGE].insert_one(usage.to_mongo())
    return usage


async def has_credit_capacity(
    user_id: str,
    email: str | None = None,
    required_usd: float = 0.0,
) -> bool:
    if is_admin_email(email):
        return True
    usage = await get_or_create_usage(user_id)
    rem = credits_remaining(usage)
    if required_usd > 0:
        return rem >= required_usd
    return rem > 0.0


async def has_message_capacity(user_id: str, email: str | None = None) -> bool:
    return await has_credit_capacity(user_id, email=email)


async def has_chat_message_capacity(chat_id: str, email: str | None = None) -> bool:
    return True


async def has_chart_capacity(user_id: str, email: str | None = None) -> bool:
    return await has_credit_capacity(user_id, email=email)


async def has_report_capacity(user_id: str, email: str | None = None) -> bool:
    return await has_credit_capacity(user_id, email=email)


async def has_chat_creation_capacity(user_id: str, email: str | None = None) -> bool:
    return await has_credit_capacity(user_id, email=email)


async def has_workspace_creation_capacity(user_id: str, email: str | None = None) -> bool:
    if is_admin_email(email):
        return True
    from shared.models.workspace import COLLECTION as WORKSPACES

    active_count = await get_db()[WORKSPACES].count_documents({"user_id": user_id})
    return active_count < workspaces_limit()


async def increment_messages(user_id: str) -> None:
    await get_or_create_usage(user_id)
    await get_db()[USAGE].update_one({"user_id": user_id}, {"$inc": {"messages_sent": 1}})


async def increment_charts(user_id: str) -> None:
    await get_or_create_usage(user_id)
    await get_db()[USAGE].update_one({"user_id": user_id}, {"$inc": {"charts_created": 1}})


async def increment_reports(user_id: str) -> None:
    await record_deliverable_usage(user_id, "report")


async def increment_chats(user_id: str) -> None:
    await get_or_create_usage(user_id)
    await get_db()[USAGE].update_one({"user_id": user_id}, {"$inc": {"chats_created": 1}})


async def increment_workspaces(user_id: str) -> None:
    await get_or_create_usage(user_id)
    await get_db()[USAGE].update_one({"user_id": user_id}, {"$inc": {"workspaces_created": 1}})


async def decrement_workspaces(user_id: str) -> None:
    usage = await get_or_create_usage(user_id)
    if usage.workspaces_created > 0:
        await get_db()[USAGE].update_one({"user_id": user_id}, {"$inc": {"workspaces_created": -1}})


async def record_token_usage(
    user_id: str,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    total_tokens: int = 0,
    cost_usd: float = 0.0,
) -> float:
    if not user_id:
        return 0.0
    p = max(0, int(prompt_tokens or 0))
    c = max(0, int(completion_tokens or 0))
    t = max(0, int(total_tokens or (p + c)))
    raw_cost = max(0.0, float(cost_usd or 0.0))
    if p == 0 and c == 0 and t == 0 and raw_cost == 0.0:
        return 0.0
    billed_cost = round(raw_cost * credit_markup_multiplier(), 8)
    await get_or_create_usage(user_id)
    await get_db()[USAGE].update_one(
        {"user_id": user_id},
        {"$inc": {
            "total_prompt_tokens": p,
            "total_completion_tokens": c,
            "total_tokens": t,
            "total_cost_usd": raw_cost,
            "llm_cost_usd": raw_cost,
            "billed_llm_cost_usd": billed_cost,
            "credits_used_usd": billed_cost,
        }},
    )
    return billed_cost


async def record_deliverable_usage(user_id: str, kind: str) -> float:
    """Record creation of a billable deliverable ('report', 'csv', or 'dashboard').

    Dashboard refreshes without LLM usage incur $0 and should not call this.
    """
    if not user_id:
        return 0.0
    kind_norm = (kind or "").strip().lower()
    if kind_norm == "report":
        field = "reports_created"
        cost = report_cost_usd()
    elif kind_norm == "csv":
        field = "csvs_created"
        cost = csv_cost_usd()
    elif kind_norm == "dashboard":
        field = "dashboards_created"
        cost = dashboard_cost_usd()
    else:
        return 0.0

    await get_or_create_usage(user_id)
    inc: dict[str, int | float] = {field: 1}
    if cost > 0:
        inc["deliverable_cost_usd"] = cost
        inc["credits_used_usd"] = cost
    await get_db()[USAGE].update_one({"user_id": user_id}, {"$inc": inc})
    return cost
