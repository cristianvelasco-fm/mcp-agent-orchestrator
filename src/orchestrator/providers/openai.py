"""OpenAI Chat Completions adapter for the `LLMClient` protocol.

Translates the orchestrator's provider-neutral message shape to the Chat
Completions wire format and maps the first tool call back to `ModelResponse`.

Known limitation: one tool call per turn. If the model emits parallel tool
calls, only the first is used; the orchestrator loop is sequential by design.

Install the SDK with `pip install "mcp-agent-orchestrator[openai]"`.
"""

from __future__ import annotations

import json
from typing import Any

from ..llm import ModelResponse


class OpenAIClient:
    """`LLMClient` backed by `openai.AsyncOpenAI`.

    Pass `client` to inject a preconfigured (or fake) client; otherwise an
    `AsyncOpenAI` is built lazily so importing this module needs no SDK.
    """

    def __init__(
        self,
        client: Any | None = None,
        *,
        api_key: str | None = None,
        timeout: float = 30.0,
    ) -> None:
        if client is None:
            try:
                # Absolute import: resolves to the SDK, not this module.
                import openai
            except ImportError as e:
                raise ImportError(
                    "The OpenAI adapter needs the openai package: install with "
                    'pip install "mcp-agent-orchestrator[openai]"'
                ) from e
            # Retries belong to the orchestrator (resilience.py); SDK retries would compound.
            client = openai.AsyncOpenAI(api_key=api_key, timeout=timeout, max_retries=0)
        self._client = client

    async def complete(
        self,
        model: str,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        temperature: float,
    ) -> ModelResponse:
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": [{"role": "system", "content": system}, *_to_openai_messages(messages)],
            "temperature": temperature,
        }
        if tools:
            kwargs["tools"] = [_to_openai_tool(t) for t in tools]

        response = await self._client.chat.completions.create(**kwargs)

        message = response.choices[0].message
        usage = response.usage
        input_tokens = usage.prompt_tokens if usage is not None else 0
        output_tokens = usage.completion_tokens if usage is not None else 0

        tool_calls = getattr(message, "tool_calls", None)
        if not tool_calls:
            return ModelResponse(
                text=message.content, input_tokens=input_tokens, output_tokens=output_tokens
            )

        call = tool_calls[0]  # one tool call per turn
        return ModelResponse(
            text=message.content,
            tool_name=call.function.name,
            tool_args=_parse_arguments(call.function.arguments),
            tool_call_id=call.id,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )


def _parse_arguments(raw: str | None) -> dict[str, Any]:
    """Decode tool arguments without ever raising.

    Malformed or non-object JSON maps to a single-key dict holding the raw
    payload. Tool schemas forbid extra fields, so strict validation rejects it
    and the orchestrator's normal correction path runs. An empty dict would
    instead be indistinguishable from "no arguments" and could pass a tool
    whose fields are all optional.
    """
    try:
        parsed = json.loads(raw or "")
    except json.JSONDecodeError:
        return {"_unparsed_arguments": raw}
    if not isinstance(parsed, dict):
        return {"_unparsed_arguments": raw}
    return parsed


def _to_openai_tool(tool: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": tool["name"],
            "description": tool["description"],
            "parameters": tool["parameters"],
        },
    }


def _dump(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value)


def _to_openai_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for m in messages:
        role = m["role"]
        if role == "assistant" and m.get("tool_calls"):
            out.append(
                {
                    "role": "assistant",
                    "content": m.get("content"),
                    "tool_calls": [
                        {
                            "id": c["id"],
                            "type": "function",
                            "function": {"name": c["name"], "arguments": _dump(c["arguments"])},
                        }
                        for c in m["tool_calls"]
                    ],
                }
            )
        elif role == "tool":
            out.append(
                {"role": "tool", "tool_call_id": m["tool_call_id"], "content": _dump(m["content"])}
            )
        else:
            out.append({"role": role, "content": m["content"]})
    return out
