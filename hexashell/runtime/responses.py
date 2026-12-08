"""OpenAI Responses transport for HexaShell's multimodal tool conversations."""

from __future__ import annotations

import json
from typing import Any

from .llm import Gateway, _out_of_credit


def response_input(messages: list[dict]) -> list[dict]:
    items: list[dict] = []
    for message in messages:
        role, content = message["role"], message["content"]
        if role == "tool":
            items.append({"type": "function_call_output", "call_id": message["tool_call_id"], "output": content})
        elif role == "assistant":
            if "_blocks" in message:
                items.extend(message["_blocks"])
                continue
            if content:
                items.append({"role": "assistant", "content": content})
            for call in message.get("tool_calls", []):
                items.append({"type": "function_call", "call_id": call["id"], **call["function"]})
        else:
            if isinstance(content, list):
                content = [{"type": "input_image", "image_url": part["image_url"]["url"], "detail": "auto"}
                           if part["type"] == "image_url" else {"type": "input_text", "text": part["text"]}
                           for part in content]
            items.append({"role": "developer" if role == "system" else role, "content": content})
    return items


class _ResponsesStream:
    def __init__(self):
        self.response: dict | None = None
        self.first_s: float | None = None

    def add(self, data: str) -> tuple[int, Any, str] | None:
        try:
            event = json.loads(data)
        except ValueError:
            return 0, None, "unreadable Responses stream event"
        if not isinstance(event, dict):
            return 0, None, "invalid Responses stream event"
        if event.get("type") == "error" or event.get("error"):
            problem = json.dumps(event)[:500]
            return (403 if _out_of_credit(problem) else 0), event, problem
        if event.get("type") in ("response.completed", "response.incomplete", "response.failed"):
            self.response = event.get("response")
        return None

    def answer(self) -> tuple[int, Any, str | None]:
        if self.response is None:
            return 0, None, "the Responses stream broke off before completion"
        return 200, {**self.response, "first_s": round(self.first_s or 0.0, 2)}, None


class ResponsesGateway(Gateway):
    pieces = _ResponsesStream

    def __init__(self, base_url: str, api_key: str, model: str, **kwargs):
        super().__init__(base_url, api_key, model, **kwargs)
        self.url = base_url.rstrip("/") + "/responses"

    def body(self, messages: list[dict], tools: list[dict]) -> dict[str, Any]:
        body: dict[str, Any] = {"model": self.model, "input": response_input(messages), "store": False,
                               "include": ["reasoning.encrypted_content"], "stream": self.stream}
        if tools:
            body.update(tools=[{"type": "function", **tool["function"], "strict": False} for tool in tools],
                        tool_choice="auto")
        if self.max_tokens:
            body["max_output_tokens"] = self.max_tokens
        if self.reasoning_effort:
            body["reasoning"] = {"effort": self.reasoning_effort}
        return body

    def _post(self, payload: bytes, timeout_s: float) -> tuple[int, Any, str | None]:
        status, data, problem = super()._post(payload, timeout_s)
        if status != 200:
            return status, data, problem
        if not isinstance(data, dict) or data.get("status") not in ("completed", "incomplete"):
            problem = str(data.get("error") or data.get("status"))[:500] if isinstance(data, dict) else ""
            return (403 if _out_of_credit(problem) else 0), data, f"invalid or failed Responses result: {problem}"

        text, calls, items = [], [], []
        for item in data.get("output") or []:
            kind = item.get("type")
            if kind == "message":
                text.extend(part.get("text") or part.get("refusal") or "" for part in item.get("content") or [])
                if item.get("status") != "incomplete":
                    items.append(item)
            elif kind == "reasoning" and item.get("encrypted_content"):
                items.append(item)
            elif kind == "function_call" and item.get("status") in (None, "completed") and item.get("call_id"):
                items.append(item)
                calls.append({"id": item["call_id"], "type": "function",
                              "function": {"name": item["name"], "arguments": item.get("arguments", "")}})

        message = {"role": "assistant", "content": "".join(text), "tool_calls": calls, "_blocks": items,
                   "model": data.get("model")}
        reason = (data.get("incomplete_details") or {}).get("reason")
        finish = {"max_output_tokens": "length", "content_filter": "content_filter"}.get(reason)
        if finish is None:
            finish = "tool_calls" if calls else "stop"
        usage = data.get("usage") or {}
        answer = {"choices": [{"message": message, "finish_reason": finish}], "usage": {
            "prompt_tokens": usage.get("input_tokens"), "completion_tokens": usage.get("output_tokens"),
            "prompt_tokens_details": usage.get("input_tokens_details"),
            "completion_tokens_details": usage.get("output_tokens_details"),
        }}
        if "first_s" in data:
            answer["first_s"] = data["first_s"]
        return 200, answer, None
