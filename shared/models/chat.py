from datetime import datetime
from typing import Any

from pydantic import Field, field_validator

from shared.models.base import MongoModel, utcnow

COLLECTION = "chats"

DEFAULT_TITLE = "New chat"


def normalize_recent_turns(raw: Any) -> dict[str, list[dict]]:
    """Normalize legacy list recent_turns into {agent_name: [turn, ...]}."""
    if isinstance(raw, dict):
        return {str(k): list(v or []) for k, v in raw.items() if isinstance(v, list)}
    if isinstance(raw, list):
        return {"orchestrator": list(raw)} if raw else {}
    return {}


class Chat(MongoModel):
    workspace_id: str
    title: str = DEFAULT_TITLE
    created_at: datetime = Field(default_factory=utcnow)
    summary: str = ""
    files_used: list[str] = Field(default_factory=list)
    files_created: list[str] = Field(default_factory=list)
    recent_turns: dict[str, list[dict]] = Field(default_factory=dict)

    @field_validator("recent_turns", mode="before")
    @classmethod
    def _coerce_recent_turns(cls, value: Any) -> dict[str, list[dict]]:
        return normalize_recent_turns(value)
