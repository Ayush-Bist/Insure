"""Model adapters. The harness talks to one interface; four implementations:

AnthropicModel  - Claude via the official SDK (Messages API, beta surface for refusal fallbacks).
OpenAICompatibleModel - Groq (default: openai/gpt-oss-120b) or any OpenAI-style Chat Completions API.
LocalModel      - deterministic keyword-intent model used when no API credentials are
                  configured (and as a degraded-mode fallback). It drives the *same*
                  harness loop with real tool calls, so the whole platform is demoable offline.
ScriptedModel   - replays a fixed script of responses; used by the eval harness to test
                  harness mechanics (permissions, validation, approvals, loop limits).

All return `anthropic.types.beta.BetaMessage`, so the loop has one code path.
Pick one with ASSISTANT_PROVIDER = auto | groq | anthropic | local.
"""
from __future__ import annotations

import itertools
import json
import logging
import os
import re
from typing import Any, Protocol

import anthropic
from anthropic.types.beta import BetaMessage

import common.config  # noqa: F401  (loads .env before the settings below are read)

MODEL_ID = os.getenv("ASSISTANT_MODEL", "claude-opus-5-5")
EFFORT = os.getenv("ASSISTANT_EFFORT", "medium")  # low | medium | high | xhigh | max
MAX_TOKENS = int(os.getenv("ASSISTANT_MAX_TOKENS", "16000"))


class ModelAdapter(Protocol):
    name: str

    async def create(self, *, system: list[dict], messages: list[dict], tools: list[dict]) -> BetaMessage: ...


class AnthropicModel:
    def __init__(self, model: str = MODEL_ID, effort: str = EFFORT):
        self.name = model
        self.effort = effort
        # SDK retries 408/409/429/5xx and connection errors with backoff.
        self.client = anthropic.AsyncAnthropic(max_retries=3, timeout=120.0)

    async def create(self, *, system, messages, tools) -> BetaMessage:
        return await self.client.beta.messages.create(
            model=self.name,
            max_tokens=MAX_TOKENS,
            system=system,
            messages=messages,
            tools=tools,
            output_config={"effort": self.effort},
            # On a safety-classifier decline, the API re-runs the request on a fallback model.
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )


_ids = itertools.count(1)


def _message(content: list[dict], stop_reason: str, model: str, in_tok: int = 0, out_tok: int = 0) -> BetaMessage:
    return BetaMessage.model_validate({
        "id": f"msg_local_{next(_ids)}", "type": "message", "role": "assistant", "model": model,
        "content": content, "stop_reason": stop_reason, "stop_sequence": None,
        "usage": {"input_tokens": in_tok, "output_tokens": out_tok},
    })


def _tool_use(name: str, args: dict) -> dict:
    return {"type": "tool_use", "id": f"toolu_local_{next(_ids)}", "name": name, "input": args}


def _blocks(msg: dict) -> list[Any]:
    c = msg["content"]
    return [{"type": "text", "text": c}] if isinstance(c, str) else c


def _get(block: Any, key: str, default=None):
    return block.get(key, default) if isinstance(block, dict) else getattr(block, key, default)


# ------------------------------------------------------------------ local model
class LocalModel:
    """Keyword-intent model. Not intelligent - it exists so the harness, tools, approvals,
    tracing and evals all work without credentials."""

    name = "local-intent-model"

    CLIENT_INTENTS = [
        (r"\bpay\b.*\binvoice\s*#?(\d+)", "pay_invoice", lambda m: {"invoice_id": int(m.group(1))}),
        (r"\b(buy|bind|purchase)\b.*\bquote\s*#?(\d+)", "bind_quote", lambda m: {"quote_id": int(m.group(2))}),
        (r"\bmy (profile|details|kyc)\b|\bkyc\b", "get_my_profile", None),
        (r"\bpolic(y|ies)\b", "list_my_policies", None),
        (r"\bclaims?\b", "list_my_claims", None),
        (r"\binvoice|\bbill\b|\bdue\b|\bowe\b", "list_my_invoices", None),
        (r"\bquotes?\b", "list_my_quotes", None),
        (r"\bproducts?\b|\bwhat (insurance|cover)|\bofferings?\b|\bplans?\b", "list_products", None),
    ]
    ADMIN_INTENTS = [
        (r"\b(assess|triage|risk|evaluate)\b.*?#?(\d+)", "assess_claim_risk", lambda m: {"claim_id": int(m.group(2))}),
        (r"\b(start|begin)\b.*\breview\b.*?#?(\d+)", "start_claim_review", lambda m: {"claim_id": int(m.group(2))}),
        (r"\bclaim\s*#?(\d+)", "get_claim", lambda m: {"claim_id": int(m.group(1))}),
        (r"\b(overview|portfolio|dashboard|stats|kpis?|summary)\b", "portfolio_overview", None),
        (r"\bhigh[- ]risk|\bsuspicious|\bfraud", "list_claims", lambda m: {"min_fraud_score": 0.5}),
        (r"\b(submitted|under review|approved|rejected|paid)\b.*\bclaims|\bclaims\b.*\b(submitted|under review|approved|rejected|paid)\b",
         "list_claims", lambda m: {"status": (m.group(1) or m.group(2)).replace(" ", "_")}),
        (r"\bclaims\b|\bqueue\b", "list_claims", lambda m: {}),
        (r"\bcustomers?\b(?:\s+(?:named|called)\s+(\w+))?", "list_customers", lambda m: {"query": m.group(1)} if m.group(1) else {}),
        (r"\bpolicies\b", "list_policies", lambda m: {}),
    ]
    KNOWLEDGE_HINT = re.compile(r"\b(how|what|why|when|can i|does|do you|is there|exclu|waiting period|deductible|cover)\b", re.I)

    async def create(self, *, system, messages, tools) -> BetaMessage:
        available = {t["name"] for t in tools}
        last = messages[-1]
        results = [b for b in _blocks(last) if _get(b, "type") == "tool_result"]
        if results:
            return _message([{"type": "text", "text": self._render_results(messages, results)}], "end_turn", self.name, 50, 80)

        text = "\n".join(_get(b, "text", "") for b in _blocks(messages[0]) if _get(b, "type") == "text")
        m = re.search(r"<user_message>\n(.*)\n</user_message>", text, re.S)
        question = (m.group(1) if m else text).strip()
        role = "admin" if "portfolio_overview" in available else "client"
        intents = self.ADMIN_INTENTS if role == "admin" else self.CLIENT_INTENTS

        personal = re.search(r"\b(my|mine|i have|do i have)\b|\bpay\b|\bquote\s*#?\d|\bclaim\s*#?\d|\binvoice\s*#?\d", question, re.I) or role == "admin"
        if not personal and self.KNOWLEDGE_HINT.search(question) and "search_knowledge" in available:
            return _message([_tool_use("search_knowledge", {"query": question[:300]})], "tool_use", self.name, 40, 20)
        for pattern, tool_name, arg_fn in intents:
            hit = re.search(pattern, question, re.I)
            if hit and tool_name in available:
                args = arg_fn(hit) if arg_fn else {}
                return _message([{"type": "text", "text": "Let me check that for you."}, _tool_use(tool_name, args)], "tool_use", self.name, 40, 20)
        if re.search(r"^\s*(hi|hello|hey|thanks|thank you)\b", question, re.I):
            reply = "Hello! I can help with your policies, quotes, invoices and claims, or answer questions about our cover. What would you like to do?"
        elif "search_knowledge" in available and len(question) > 8:
            return _message([_tool_use("search_knowledge", {"query": question[:300]})], "tool_use", self.name, 40, 20)
        else:
            reply = "I'm running in offline mode with limited understanding. Try asking about your policies, claims, invoices, quotes or our products."
        return _message([{"type": "text", "text": reply}], "end_turn", self.name, 40, 30)

    # -------------------------------------------------------------- rendering
    def _render_results(self, messages: list[dict], results: list[Any]) -> str:
        out = []
        for r in results:
            content = _get(r, "content")
            raw = content if isinstance(content, str) else "".join(_get(b, "text", "") for b in content)
            if _get(r, "is_error"):
                out.append(f"Sorry, that didn't work: {re.sub(r'</?tool_output[^>]*>', '', raw).strip()}")
                continue
            body = re.sub(r"^<tool_output[^>]*>\n|\n</tool_output>$", "", raw.strip())
            if body.startswith("PENDING_CONFIRMATION"):
                out.append(body.split("\n", 1)[1] if "\n" in body else body)
                continue
            try:
                data = json.loads(body)
            except ValueError:
                out.append(body)
                continue
            out.append(self._render(data))
        return "\n\n".join(out)

    def _render(self, data: Any) -> str:
        if isinstance(data, list):
            if not data:
                return "I didn't find any records."
            if all(isinstance(d, dict) and "source" in d and "text" in d for d in data):
                top = data[0]
                return f"{top['text']}\n\n(Source: {top['source']})"
            lines = [f"I found {len(data)} record(s):"]
            for d in data[:15]:
                lines.append("- " + self._summarise(d))
            return "\n".join(lines)
        if isinstance(data, dict):
            if "result" in data and len(data) == 1:
                return str(data["result"])
            lines = []
            for k, v in data.items():
                if isinstance(v, dict):
                    lines.append(f"**{k}**: " + ", ".join(f"{kk}={vv}" for kk, vv in v.items()))
                elif isinstance(v, list):
                    lines.append(f"**{k}**: " + ("; ".join(self._summarise(x) if isinstance(x, dict) else str(x) for x in v[:8]) or "none"))
                else:
                    lines.append(f"**{k}**: {v}")
            return "\n".join(lines)
        return str(data)

    @staticmethod
    def _summarise(d: dict) -> str:
        prefer = ["id", "policy_number", "claim_number", "invoice_number", "quote_number", "code", "name", "product_name", "full_name",
                  "claim_type", "status", "kyc_status", "amount", "amount_claimed", "annual_premium", "coverage_amount", "due_date", "fraud_score"]
        parts = [f"{k}: {d[k]:,.2f}" if isinstance(d[k], float) else f"{k}: {d[k]}" for k in prefer if k in d and d[k] is not None]
        return ", ".join(parts[:7])


# ------------------------------------------------------------------ scripted model
class ScriptedModel:
    """Each script step: {"text": "...", "tool_calls": [{"name": ..., "input": {...}}]}.
    A step with tool_calls ends in tool_use; otherwise end_turn. Special: {"refusal": true}."""

    name = "scripted"

    def __init__(self, script: list[dict]):
        self.script = list(script)
        self.requests: list[dict] = []

    async def create(self, *, system, messages, tools) -> BetaMessage:
        self.requests.append({"system": system, "messages": list(messages), "tools": [t["name"] for t in tools]})
        if not self.script:
            return _message([{"type": "text", "text": "(script exhausted)"}], "end_turn", self.name)
        step = self.script.pop(0)
        if step.get("refusal"):
            return _message([], "refusal", self.name)
        content = [{"type": "text", "text": step["text"]}] if step.get("text") else []
        content += [_tool_use(c["name"], c.get("input", {})) for c in step.get("tool_calls", [])]
        return _message(content, "tool_use" if step.get("tool_calls") else "end_turn", self.name, 100, 20)


# ------------------------------------------------------------------ OpenAI-compatible (Groq)
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
COMPAT_MAX_TOKENS = int(os.getenv("COMPAT_MAX_TOKENS", "8192"))

_FINISH_TO_STOP = {"tool_calls": "tool_use", "stop": "end_turn", "length": "max_tokens", "content_filter": "refusal"}


class OpenAICompatibleModel:
    """Any provider with an OpenAI-style Chat Completions API (Groq by default).

    The harness speaks the Anthropic message shape internally; this adapter translates
    both directions so the loop, tools, approvals, guardrails and tracing are unchanged:
      text/tool_use blocks      -> assistant message with `tool_calls`
      tool_result blocks        -> one `role: tool` message per call (errors prefixed)
      finish_reason             -> stop_reason (tool_calls->tool_use, length->max_tokens, ...)
    """

    TOOL_CALL_RETRIES = 2  # Groq returns 400 `tool_use_failed` when a model emits a malformed call

    def __init__(self, *, model: str = GROQ_MODEL, api_key: str | None = None, base_url: str = GROQ_BASE_URL,
                 effort: str = EFFORT, provider: str = "groq", client: Any = None, reasoning: bool | None = None):
        import openai  # imported lazily so the Anthropic-only setup doesn't need the package

        self._openai = openai
        self.name = f"{provider}:{model}"
        self.model = model
        self.effort = effort if effort in ("low", "medium", "high") else "medium"
        # reasoning_effort is only sent to reasoning models; Azure deployment names don't say which they are.
        self.reasoning = ("gpt-oss" in model) if reasoning is None else reasoning
        self.client = client or openai.AsyncOpenAI(api_key=api_key or os.getenv("GROQ_API_KEY"), base_url=base_url,
                                                   max_retries=3, timeout=90.0)

    # ---- request translation
    @staticmethod
    def _text(blocks: list[Any]) -> str:
        return "\n\n".join(_get(b, "text", "") for b in blocks if _get(b, "type") == "text" and _get(b, "text"))

    def _convert_messages(self, system: list[dict], messages: list[dict]) -> list[dict]:
        out: list[dict] = [{"role": "system", "content": self._text(system)}]
        for m in messages:
            blocks = _blocks(m)
            if m["role"] == "system":
                out.append({"role": "system", "content": self._text(blocks)})
            elif m["role"] == "assistant":
                calls = [{"id": _get(b, "id"), "type": "function",
                          "function": {"name": _get(b, "name"), "arguments": json.dumps(_get(b, "input") or {})}}
                         for b in blocks if _get(b, "type") == "tool_use"]
                msg: dict = {"role": "assistant", "content": self._text(blocks) or None}
                if calls:
                    msg["tool_calls"] = calls
                out.append(msg)
            else:
                results = [b for b in blocks if _get(b, "type") == "tool_result"]
                for r in results:
                    content = _get(r, "content")
                    text = content if isinstance(content, str) else self._text(content or [])
                    out.append({"role": "tool", "tool_call_id": _get(r, "tool_use_id"),
                                "content": ("ERROR: " + text) if _get(r, "is_error") else text})
                text = self._text(blocks)
                if text:
                    out.append({"role": "user", "content": text})
        return out

    @staticmethod
    def _convert_tools(tools: list[dict]) -> list[dict]:
        return [{"type": "function", "function": {"name": t["name"], "description": t["description"],
                                                  "parameters": t["input_schema"]}} for t in tools]

    # ---- response translation
    def _to_message(self, resp: Any) -> BetaMessage:
        choice = resp.choices[0]
        msg = choice.message
        content: list[dict] = []
        if msg.content and msg.content.strip():
            content.append({"type": "text", "text": msg.content.strip()})
        for call in msg.tool_calls or []:
            try:
                args = json.loads(call.function.arguments or "{}")
                if not isinstance(args, dict):
                    raise ValueError
            except ValueError:
                # An unknown key makes the harness's schema validation reject it with a clear error.
                args = {"__unparseable_arguments__": (call.function.arguments or "")[:500]}
            content.append({"type": "tool_use", "id": call.id, "name": call.function.name, "input": args})
        stop = _FINISH_TO_STOP.get(choice.finish_reason, "end_turn")
        if stop == "end_turn" and msg.tool_calls:
            stop = "tool_use"
        usage = resp.usage
        cached = getattr(getattr(usage, "prompt_tokens_details", None), "cached_tokens", 0) or 0
        prompt = getattr(usage, "prompt_tokens", 0) or 0
        return BetaMessage.model_validate({
            "id": resp.id or f"msg_compat_{next(_ids)}", "type": "message", "role": "assistant", "model": resp.model or self.model,
            "content": content, "stop_reason": stop, "stop_sequence": None,
            "usage": {"input_tokens": max(prompt - cached, 0), "output_tokens": getattr(usage, "completion_tokens", 0) or 0,
                      "cache_read_input_tokens": cached},
        })

    async def create(self, *, system, messages, tools) -> BetaMessage:
        params: dict = {
            "model": self.model,
            "messages": self._convert_messages(system, messages),
            "max_completion_tokens": COMPAT_MAX_TOKENS,
        }
        if tools:
            params["tools"] = self._convert_tools(tools)
            params["tool_choice"] = "auto"
        if self.reasoning:
            params["reasoning_effort"] = self.effort
        for attempt in range(self.TOOL_CALL_RETRIES + 1):
            try:
                return self._to_message(await self.client.chat.completions.create(**params))
            except self._openai.BadRequestError as exc:
                if "tool_use_failed" not in str(exc) or attempt == self.TOOL_CALL_RETRIES:
                    raise
        raise RuntimeError("unreachable")


def model_errors() -> tuple[type[BaseException], ...]:
    """Provider exceptions the harness treats as model failures (eligible for degraded mode)."""
    errors: list[type[BaseException]] = [anthropic.APIStatusError, anthropic.APIConnectionError]
    try:
        import openai
        errors += [openai.APIStatusError, openai.APIConnectionError]
    except ImportError:
        pass
    return tuple(errors)


# ------------------------------------------------------------------ provider selection
def _has_anthropic() -> bool:
    return bool(os.getenv("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_AUTH_TOKEN") or os.getenv("ANTHROPIC_PROFILE"))


def _has_groq() -> bool:
    return bool(os.getenv("GROQ_API_KEY"))


def _has_azure() -> bool:
    from common.azure import openai_configured

    return openai_configured("AZURE_OPENAI_CHAT_DEPLOYMENT")


def azure_openai_model() -> OpenAICompatibleModel:
    """Azure OpenAI chat deployment through the same OpenAI-compatible adapter as Groq."""
    import openai

    from common.azure import openai_settings, require

    s = openai_settings()
    deployment = require("AZURE_OPENAI_CHAT_DEPLOYMENT")
    client = openai.AsyncAzureOpenAI(azure_endpoint=s.endpoint, api_key=s.api_key, api_version=s.api_version,
                                     max_retries=3, timeout=90.0)
    reasoning = os.getenv("AZURE_OPENAI_REASONING", "").lower() in ("1", "true", "yes")
    return OpenAICompatibleModel(model=deployment, provider="azure", client=client, reasoning=reasoning)


def active_provider() -> str:
    """ASSISTANT_PROVIDER = auto | groq | azure | anthropic | local (ASSISTANT_MODEL_MODE kept for compatibility).
    auto picks the first configured of: anthropic, azure, groq, else local."""
    choice = (os.getenv("ASSISTANT_PROVIDER") or os.getenv("ASSISTANT_MODEL_MODE") or "auto").lower()
    if choice in ("groq", "azure", "anthropic", "local"):
        return choice
    if _has_anthropic():
        return "anthropic"
    if _has_azure():
        return "azure"
    if _has_groq():
        return "groq"
    return "local"


def provider_configured(provider: str) -> bool:
    return {"anthropic": _has_anthropic, "groq": _has_groq, "azure": _has_azure}.get(provider, lambda: False)()


def credentials_configured() -> bool:
    return provider_configured(active_provider())


def make_model(provider: str) -> ModelAdapter:
    if provider == "anthropic":
        return AnthropicModel()
    if provider == "groq":
        return OpenAICompatibleModel()
    if provider == "azure":
        return azure_openai_model()
    return LocalModel()


def default_model() -> ModelAdapter:
    provider = active_provider()
    try:
        return make_model(provider)
    except RuntimeError as exc:  # e.g. ASSISTANT_PROVIDER=azure with a setting missing
        logging.getLogger("assistant.model").error("provider '%s' not usable (%s); using the offline model", provider, exc)
        return LocalModel()
