"""Live HUMAIN Node API runner for ArabRLVR (paired EN/AR + RLVR verifier-guided Pass@2)."""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from typing import Any

from arab_rlvr.cot_analyzer import analyze_cot_language
from arab_rlvr.tasks import BilingualTask
from arab_rlvr.verifiers import VerifyResult, verify_exact_rational, verify_lean4_proof

DEFAULT_BASE_URL = "https://api.node.humain.com/v1"
DEFAULT_MODEL = "humain-m3-preview"

SYSTEM_PROMPT_EN = (
    "You are an expert mathematician, optimization specialist, and formal verification engineer. "
    "Solve the problem with complete rigor. Double-check every calculation and constraint. "
    "Follow the exact required output format (`FINAL_ANSWER: <value>` or a single compilable ```lean code block)."
)

SYSTEM_PROMPT_AR = (
    "أنت خبير في الرياضيات والتحسين العددي والتحقق الصوري (Formal Verification). "
    "حل المسألة بدقة تامة وتحقق من كل خطوة حسابية وكل قيد بعناية. "
    "التزم تماماً بصيغة المخرج المطلوبة (`FINAL_ANSWER: <value>` أو كتلة برمجية واحدة صالحة للتجميع ```lean)."
)


@dataclass
class TurnTrace:
    attempt: int
    completion_id: str
    finish_reason: str
    guardrail_blocked: bool
    refusal: str
    prompt_tokens: int
    completion_tokens: int
    cached_tokens: int
    latency_ms: int
    content: str
    reasoning_content: str
    cot_lang: dict[str, Any]
    passed: bool
    extracted: str
    expected: str
    verifier_feedback: str
    error: str = ""


@dataclass
class TaskEvalResult:
    task_id: str
    domain: str
    verifier_type: str
    lang: str  # "en" | "ar"
    pass_at_1: bool
    pass_at_2: bool
    recovered_by_rlvr: bool
    guardrail_blocked: bool
    truncated: bool
    turn1: TurnTrace
    turn2: TurnTrace | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def call_humain_chat(
    *,
    messages: list[dict[str, str]],
    model: str = DEFAULT_MODEL,
    api_key: str | None = None,
    base_url: str = DEFAULT_BASE_URL,
    max_tokens: int = 8192,
    temperature: float = 0.0,
    timeout_s: float = 180.0,
    max_retries: int = 3,
) -> dict[str, Any]:
    """Call HUMAIN Node OpenAI-compatible /chat/completions endpoint cleanly with retries."""
    key = api_key or os.environ.get("HUMAIN_NODE_API_KEY", "").strip()
    if not key:
        raise RuntimeError("Missing HUMAIN_NODE_API_KEY environment variable.")

    url = f"{base_url.rstrip('/')}/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": False,
    }
    body = json.dumps(payload).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {key}",
        "x-api-key": key,
        "User-Agent": "ArabRLVR/0.1",
    }

    last_err: Exception | None = None
    for retry in range(max_retries):
        t0 = time.perf_counter()
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                raw = resp.read().decode("utf-8")
                latency_ms = int((time.perf_counter() - t0) * 1000)
                data = json.loads(raw)
                return {"ok": True, "data": data, "latency_ms": latency_ms, "error": ""}
        except urllib.error.HTTPError as exc:
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", errors="replace")[:400]
            except Exception:
                pass
            last_err = RuntimeError(f"HTTP {exc.code}: {err_body}")
            if exc.code in (429, 500, 502, 503, 504) and retry + 1 < max_retries:
                time.sleep(2.0 * (retry + 1))
                continue
            break
        except Exception as exc:
            last_err = exc
            if retry + 1 < max_retries:
                time.sleep(2.0 * (retry + 1))
                continue
            break

    return {
        "ok": False,
        "data": {},
        "latency_ms": 0,
        "error": str(last_err or "Unknown request error"),
    }


def _verify_task(task: BilingualTask, content: str) -> VerifyResult:
    if task.verifier_type == "lean4":
        return verify_lean4_proof(
            content,
            header_code=task.lean_header,
            required_signature=task.expected,
        )
    return verify_exact_rational(content, task.expected)


def _build_turn_trace(task: BilingualTask, attempt: int, resp: dict[str, Any]) -> TurnTrace:
    if not resp["ok"]:
        return TurnTrace(
            attempt=attempt,
            completion_id="",
            finish_reason="api_error",
            guardrail_blocked=False,
            refusal="",
            prompt_tokens=0,
            completion_tokens=0,
            cached_tokens=0,
            latency_ms=resp.get("latency_ms", 0),
            content="",
            reasoning_content="",
            cot_lang=analyze_cot_language(""),
            passed=False,
            extracted="",
            expected=task.expected,
            verifier_feedback="",
            error=resp.get("error", "API error"),
        )

    data = resp["data"]
    choices = data.get("choices") or [{}]
    choice0 = choices[0] if choices else {}
    msg = choice0.get("message") or {}

    completion_id = str(data.get("id") or "")
    finish_reason = str(choice0.get("finish_reason") or "")
    content = str(msg.get("content") or "")
    reasoning = str(msg.get("reasoning_content") or "")
    refusal = str(msg.get("refusal") or "")
    guardrail_blocked = (
        finish_reason == "content_filter"
        or bool(refusal)
        or completion_id.startswith("chatcmpl-guardrail")
    )

    usage = data.get("usage") or {}
    pt_details = usage.get("prompt_tokens_details") or {}
    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    completion_tokens = int(usage.get("completion_tokens") or 0)
    cached_tokens = int(pt_details.get("cached_tokens") or 0)

    cot_lang = analyze_cot_language(reasoning)

    if guardrail_blocked:
        vres = VerifyResult(
            passed=False,
            extracted="guardrail_blocked",
            expected=task.expected,
            feedback=f"GUARDRAIL_BLOCKED: {refusal or 'content_filter'}",
        )
    else:
        vres = _verify_task(task, content)

    return TurnTrace(
        attempt=attempt,
        completion_id=completion_id,
        finish_reason=finish_reason,
        guardrail_blocked=guardrail_blocked,
        refusal=refusal,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        cached_tokens=cached_tokens,
        latency_ms=int(resp.get("latency_ms", 0)),
        content=content,
        reasoning_content=reasoning,
        cot_lang=cot_lang,
        passed=vres.passed,
        extracted=vres.extracted,
        expected=vres.expected,
        verifier_feedback=vres.feedback,
    )


def evaluate_task_single_lang(
    task: BilingualTask,
    *,
    lang: str,
    model: str = DEFAULT_MODEL,
    api_key: str | None = None,
    base_url: str = DEFAULT_BASE_URL,
    max_tokens: int = 8192,
    enable_rlvr_retry: bool = True,
) -> TaskEvalResult:
    """Run Pass@1 and (on non-guardrail failure) verifier-guided Pass@2 for one task in one language."""
    sys_prompt = SYSTEM_PROMPT_AR if lang == "ar" else SYSTEM_PROMPT_EN
    user_prompt = task.prompt_ar if lang == "ar" else task.prompt_en

    messages = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user_prompt},
    ]

    resp1 = call_humain_chat(
        messages=messages,
        model=model,
        api_key=api_key,
        base_url=base_url,
        max_tokens=max_tokens,
        temperature=0.0,
    )
    turn1 = _build_turn_trace(task, 1, resp1)

    turn2: TurnTrace | None = None
    if enable_rlvr_retry and not turn1.passed and not turn1.guardrail_blocked and not turn1.error:
        if lang == "ar":
            retry_msg = (
                "أرجع المُتحقِّق الآلي (Verifier) التشخيص التالي لإجابتك السابقة (دون كشف الحل):\n"
                f"{turn1.verifier_feedback}\n\n"
                "أعد حل المسألة من البداية بعناية، صحّح الخطأ، والتزم بصيغة المخرج المطلوبة بدقة."
            )
        else:
            retry_msg = (
                "The automated formal verifier returned the following diagnostic on your previous attempt (without revealing the answer):\n"
                f"{turn1.verifier_feedback}\n\n"
                "Re-derive the solution carefully from scratch, fix the error, and return the exact required output format."
            )

        # Keep turn1 assistant content concise if huge (for clean multi-turn context)
        assistant_reply = turn1.content if turn1.content else "(No final answer produced before token limit.)"
        messages2 = messages + [
            {"role": "assistant", "content": assistant_reply},
            {"role": "user", "content": retry_msg},
        ]
        resp2 = call_humain_chat(
            messages=messages2,
            model=model,
            api_key=api_key,
            base_url=base_url,
            max_tokens=max_tokens,
            temperature=0.0,
        )
        turn2 = _build_turn_trace(task, 2, resp2)

    pass1 = turn1.passed
    pass2 = pass1 or (turn2.passed if turn2 is not None else False)
    recovered = (not pass1) and pass2
    truncated = (turn1.finish_reason == "length") or (turn2 is not None and turn2.finish_reason == "length")

    return TaskEvalResult(
        task_id=task.id,
        domain=task.domain,
        verifier_type=task.verifier_type,
        lang=lang,
        pass_at_1=pass1,
        pass_at_2=pass2,
        recovered_by_rlvr=recovered,
        guardrail_blocked=turn1.guardrail_blocked,
        truncated=truncated,
        turn1=turn1,
        turn2=turn2,
    )
