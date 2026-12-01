"""LLM Tracing wrappers and AutoGen ChatCompletionClient interceptor.

Captures prompts, completions, tokens (prompt, completion, total),
TTFT (time-to-first-token for streaming), latency, and tool invocations.
"""

from __future__ import annotations

import functools
import inspect
import json
import logging
import time
from typing import Any, Callable, Optional, Sequence

from monitoring.context import get_current_span_id, get_current_trace_id
from monitoring.pricing import calculate_cost
from monitoring.sanitizer import safe_serialize
from monitoring.schema import StepType
from monitoring.wrappers.base import trace_span

logger = logging.getLogger("monitoring.wrappers.llm")


def _get_arg(bound_args: dict[str, Any], candidate_names: list[str], default: Any = None) -> Any:
    for name in candidate_names:
        if name in bound_args:
            return bound_args[name]
    return default


def _serialize_messages(messages: Any) -> list[dict[str, Any]]:
    """Converts diverse message objects (OpenAI, AutoGen, dicts) into standard dicts."""
    out = []
    if not messages:
        return out
    if isinstance(messages, str):
        return [{"role": "user", "content": safe_serialize(messages)}]
    for m in messages:
        if isinstance(m, dict):
            out.append(m)
        else:
            role = getattr(m, "type", None) or getattr(m, "role", None) or type(m).__name__
            content = getattr(m, "content", None)
            if not isinstance(content, (str, list, dict, type(None))):
                content = str(content)
            out.append({"role": role, "content": safe_serialize(content)})
    return out


def _serialize_tools(tools: Any) -> list[dict[str, Any]]:
    out = []
    for t in tools or []:
        try:
            schema = t.schema if hasattr(t, "schema") else t
            if isinstance(schema, dict):
                out.append({
                    "name": schema.get("name"),
                    "description": schema.get("description"),
                    "parameters": schema.get("parameters"),
                })
            else:
                out.append({"name": getattr(t, "name", str(t))})
        except Exception:
            out.append({"name": getattr(t, "name", str(t))})
    return out


def extract_usage(result: Any) -> dict[str, int]:
    """Extract token counts from various SDK response objects (OpenAI, AutoGen, etc.)."""
    usage = getattr(result, "usage", None)
    if usage is None:
        return {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

    prompt = getattr(usage, "prompt_tokens", None) or getattr(usage, "input_tokens", 0) or 0
    completion = getattr(usage, "completion_tokens", None) or getattr(usage, "output_tokens", 0) or 0
    total = getattr(usage, "total_tokens", None) or (prompt + completion)
    return {
        "prompt_tokens": int(prompt),
        "completion_tokens": int(completion),
        "total_tokens": int(total),
    }


_extract_usage = extract_usage


def record_sdk_llm_span(
    name: str,
    provider: str,
    model: str,
    messages: Any,
    response: Any = None,
    duration_ms: Optional[float] = None,
    error: Optional[str] = None,
    tags: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Record a standalone OpenAI-compatible SDK LLM call as a traced span with tokens & cost."""
    usage = extract_usage(response)
    cost = calculate_cost(provider, model, usage["prompt_tokens"], usage["completion_tokens"])
    summary = {**usage, "cost_usd": cost["cost_usd"], "provider": provider, "model": model}

    try:
        span_tags = {"provider": provider, "model": model, **(tags or {})}
        with trace_span(
            name=name,
            component=f"llm.{provider}",
            step_type=StepType.LLM.value,
            inputs={
                "messages": _serialize_messages(messages),
                "provider": provider,
                "model": model,
            },
            tags=span_tags,
        ) as span:
            if duration_ms is not None:
                # Preserve the measured SDK call wall time rather than wrapper overhead.
                span.start_time = time.time() - (duration_ms / 1000.0)
            span.set_metric("prompt_tokens", usage["prompt_tokens"])
            span.set_metric("completion_tokens", usage["completion_tokens"])
            span.set_metric("total_tokens", usage["total_tokens"])
            span.set_metric("cost_usd", cost["cost_usd"])
            span.set_metric("input_cost_usd", cost["input_cost_usd"])
            span.set_metric("output_cost_usd", cost["output_cost_usd"])
            span.set_metric("pricing_source", cost["pricing_source"])
            span.set_metric("provider", provider)
            span.set_metric("model", model)
            if response is not None and hasattr(response, "choices") and response.choices:
                content = getattr(response.choices[0].message, "content", None)
                span.set_output("content", safe_serialize(content))
            if error:
                span.status = "error"
                span.error = {"type": "LLMError", "message": str(error)}
    except Exception:
        logger.debug("record_sdk_llm_span failed cleanly", exc_info=True)

    return summary


def trace_llm(name: str = "llm_call", provider: Optional[str] = None, model: Optional[str] = None):
    """Decorator for standalone LLM calls (e.g. OpenAI / Groq SDK calls)."""
    def decorator(fn: Callable):
        sig = inspect.signature(fn)

        def _extract_inputs(args, kwargs):
            try:
                bound = sig.bind_partial(*args, **kwargs).arguments
            except Exception:
                bound = {}
            messages = _get_arg(bound, ["messages", "prompt", "input"], [])
            call_model = model or _get_arg(bound, ["model", "model_name"], "unknown")
            call_provider = provider or _get_arg(bound, ["provider", "provider_name"], "unknown")
            temperature = _get_arg(bound, ["temperature", "temp"], None)
            return {
                "messages": _serialize_messages(messages),
                "model": call_model,
                "provider": call_provider,
                "temperature": temperature,
            }, call_provider, call_model

        @functools.wraps(fn)
        async def async_wrapper(*args, **kwargs):
            inputs, call_provider, call_model = _extract_inputs(args, kwargs)
            tags = {"provider": call_provider, "model": call_model}

            with trace_span(name=name, component=f"llm.{call_provider}", step_type=StepType.LLM.value, inputs=inputs, tags=tags) as span:
                result = await fn(*args, **kwargs)
                usage = _extract_usage(result)
                span.set_metric("prompt_tokens", usage["prompt_tokens"])
                span.set_metric("completion_tokens", usage["completion_tokens"])
                span.set_metric("total_tokens", usage["total_tokens"])

                content = getattr(result, "content", None)
                if content is None and hasattr(result, "choices") and result.choices:
                    content = getattr(result.choices[0].message, "content", None)
                span.set_output("completion", safe_serialize(content or str(result)))
                return result

        @functools.wraps(fn)
        def sync_wrapper(*args, **kwargs):
            inputs, call_provider, call_model = _extract_inputs(args, kwargs)
            tags = {"provider": call_provider, "model": call_model}

            with trace_span(name=name, component=f"llm.{call_provider}", step_type=StepType.LLM.value, inputs=inputs, tags=tags) as span:
                result = fn(*args, **kwargs)
                usage = _extract_usage(result)
                span.set_metric("prompt_tokens", usage["prompt_tokens"])
                span.set_metric("completion_tokens", usage["completion_tokens"])
                span.set_metric("total_tokens", usage["total_tokens"])

                content = getattr(result, "content", None)
                if content is None and hasattr(result, "choices") and result.choices:
                    content = getattr(result.choices[0].message, "content", None)
                span.set_output("completion", safe_serialize(content or str(result)))
                return result

        return async_wrapper if inspect.iscoroutinefunction(fn) else sync_wrapper

    return decorator


class MonitoringTracedChatCompletionClient:
    """Wrapper around AutoGen ChatCompletionClient to trace all agent LLM calls."""

    def __init__(self, inner: Any, provider_name: str, model: Optional[str] = None):
        self._inner = inner
        self._provider_name = provider_name
        self._model = model

    def _resolve_active_identity(self) -> tuple[str, str, bool]:
        """Return (actual_provider, actual_model, fallback_used), unwrapping Langfuse/Fallback layers."""
        cur = self._inner
        for _ in range(4):
            if cur is None:
                break
            if hasattr(cur, "active_provider") or hasattr(cur, "fallback_used"):
                prov = getattr(cur, "active_provider", None) or self._provider_name
                mod = getattr(cur, "active_model", None) or self._model or prov
                fb = bool(getattr(cur, "fallback_used", False))
                return str(prov), str(mod), fb
            cur = getattr(cur, "_inner", None)
        return str(self._provider_name), str(self._model or self._provider_name), False

    @staticmethod
    def _record_usage_and_cost(span: Any, provider: str, model: str, usage: dict[str, int]) -> None:
        span.set_metric("prompt_tokens", usage["prompt_tokens"])
        span.set_metric("completion_tokens", usage["completion_tokens"])
        span.set_metric("total_tokens", usage["total_tokens"])
        cost = calculate_cost(provider, model, usage["prompt_tokens"], usage["completion_tokens"])
        span.set_metric("cost_usd", cost["cost_usd"])
        span.set_metric("input_cost_usd", cost["input_cost_usd"])
        span.set_metric("output_cost_usd", cost["output_cost_usd"])
        span.set_metric("pricing_source", cost["pricing_source"])
        span.set_metric("provider", provider)
        span.set_metric("model", model)
        span.tags["provider"] = provider
        span.tags["model"] = model

    async def create(self, messages, *, tools=[], tool_choice="auto", json_output=None,
                      extra_create_args={}, cancellation_token=None):
        inputs = {
            "messages": _serialize_messages(messages),
            "tools": _serialize_tools(tools),
            "tool_choice": str(tool_choice),
            "model": self._model or self._provider_name,
            "provider": self._provider_name,
        }
        tags = {
            "provider": self._provider_name,
            "model": self._model or "default",
            "tool_count": len(tools or []),
        }

        with trace_span(
            name=f"{self._provider_name}.create",
            component=f"llm.{self._provider_name}",
            step_type=StepType.LLM.value,
            inputs=inputs,
            tags=tags,
        ) as span:
            result = await self._inner.create(
                messages, tools=tools, tool_choice=tool_choice, json_output=json_output,
                extra_create_args=extra_create_args, cancellation_token=cancellation_token,
            )

            actual_provider, actual_model, fallback_used = self._resolve_active_identity()
            if fallback_used:
                span.component = f"llm.{actual_provider}"
                span.name = f"{actual_provider}.create"
                span.tags["fallback_used"] = True
                span.tags["primary_provider"] = self._provider_name
                span.inputs["provider"] = actual_provider
                span.inputs["model"] = actual_model

            usage = _extract_usage(result)
            self._record_usage_and_cost(span, actual_provider, actual_model, usage)

            tool_calls = [
                c for c in (result.content if isinstance(result.content, list) else [])
                if hasattr(c, "name") or hasattr(c, "arguments")
            ]

            span.set_output("content", safe_serialize(result.content))
            span.set_output("finish_reason", getattr(result, "finish_reason", None))
            if tool_calls:
                span.set_output("tool_calls", safe_serialize(tool_calls))

            return result

    async def create_stream(self, messages, *, tools=[], tool_choice="auto", json_output=None,
                             extra_create_args={}, cancellation_token=None):
        inputs = {
            "messages": _serialize_messages(messages),
            "tools": _serialize_tools(tools),
            "tool_choice": str(tool_choice),
            "model": self._model or self._provider_name,
            "provider": self._provider_name,
            "streaming": True,
        }
        tags = {
            "provider": self._provider_name,
            "model": self._model or "default",
            "tool_count": len(tools or []),
            "streaming": True,
        }

        with trace_span(
            name=f"{self._provider_name}.create_stream",
            component=f"llm.{self._provider_name}",
            step_type=StepType.LLM.value,
            inputs=inputs,
            tags=tags,
        ) as span:
            start_stream = time.perf_counter()
            first_chunk_received = False
            last_chunk = None
            chunk_count = 0

            async for chunk in self._inner.create_stream(
                messages, tools=tools, tool_choice=tool_choice, json_output=json_output,
                extra_create_args=extra_create_args, cancellation_token=cancellation_token,
            ):
                if not first_chunk_received:
                    first_chunk_received = True
                    ttft_ms = (time.perf_counter() - start_stream) * 1000
                    span.set_ttft(ttft_ms)

                chunk_count += 1
                last_chunk = chunk
                yield chunk

            actual_provider, actual_model, fallback_used = self._resolve_active_identity()
            if fallback_used:
                span.component = f"llm.{actual_provider}"
                span.name = f"{actual_provider}.create_stream"
                span.tags["fallback_used"] = True
                span.tags["primary_provider"] = self._provider_name
                span.inputs["provider"] = actual_provider
                span.inputs["model"] = actual_model

            usage = _extract_usage(last_chunk)
            self._record_usage_and_cost(span, actual_provider, actual_model, usage)
            span.set_metric("chunk_count", chunk_count)
            span.set_output("content", safe_serialize(getattr(last_chunk, "content", last_chunk)))

    async def close(self) -> None:
        await self._inner.close()

    def actual_usage(self):
        return self._inner.actual_usage()

    def total_usage(self):
        return self._inner.total_usage()

    def count_tokens(self, messages: Sequence[Any], *, tools: Sequence[Any] = []) -> int:
        return self._inner.count_tokens(messages, tools=tools)

    def remaining_tokens(self, messages: Sequence[Any], *, tools: Sequence[Any] = []) -> int:
        return self._inner.remaining_tokens(messages, tools=tools)

    @property
    def capabilities(self):
        return self._inner.capabilities

    @property
    def model_info(self):
        return self._inner.model_info
