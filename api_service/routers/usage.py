from fastapi import APIRouter, Depends
from pydantic import BaseModel

from api_service.deps import get_current_user
from shared import usage
from shared.models.user import User

router = APIRouter(tags=["usage"])


class UsageOut(BaseModel):
    credits_granted_usd: float = 5.0
    credits_used_usd: float = 0.0
    credits_remaining_usd: float = 5.0
    credit_markup_multiplier: float = 3.0
    llm_cost_usd: float = 0.0
    billed_llm_cost_usd: float = 0.0
    deliverable_cost_usd: float = 0.0
    report_cost_usd: float = 0.50
    csv_cost_usd: float = 0.50
    dashboard_cost_usd: float = 1.00
    messages_sent: int
    messages_limit: int
    messages_per_chat_limit: int
    charts_created: int
    charts_limit: int
    reports_created: int
    reports_limit: int
    csvs_created: int = 0
    dashboards_created: int = 0
    chats_created: int
    chats_limit: int
    workspaces_created: int
    workspaces_limit: int
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_tokens: int = 0
    total_cost_usd: float = 0.0


@router.get("/usage", response_model=UsageOut)
async def get_usage(user: User = Depends(get_current_user)):
    u = await usage.get_or_create_usage(user.id)
    return UsageOut(
        credits_granted_usd=round(u.credits_granted_usd, 6),
        credits_used_usd=round(u.credits_used_usd, 6),
        credits_remaining_usd=usage.credits_remaining(u),
        credit_markup_multiplier=usage.credit_markup_multiplier(),
        llm_cost_usd=round(u.llm_cost_usd, 6),
        billed_llm_cost_usd=round(u.billed_llm_cost_usd, 6),
        deliverable_cost_usd=round(u.deliverable_cost_usd, 6),
        report_cost_usd=usage.report_cost_usd(),
        csv_cost_usd=usage.csv_cost_usd(),
        dashboard_cost_usd=usage.dashboard_cost_usd(),
        messages_sent=u.messages_sent, messages_limit=usage.messages_limit(),
        messages_per_chat_limit=usage.messages_per_chat_limit(),
        charts_created=u.charts_created, charts_limit=usage.charts_limit(),
        reports_created=u.reports_created, reports_limit=usage.reports_limit(),
        csvs_created=u.csvs_created,
        dashboards_created=u.dashboards_created,
        chats_created=u.chats_created, chats_limit=usage.chats_limit(),
        workspaces_created=u.workspaces_created, workspaces_limit=usage.workspaces_limit(),
        total_prompt_tokens=u.total_prompt_tokens,
        total_completion_tokens=u.total_completion_tokens,
        total_tokens=u.total_tokens,
        total_cost_usd=round(u.total_cost_usd, 6),
    )
