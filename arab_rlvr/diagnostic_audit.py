"""Deep failure taxonomy & CoT efficiency audit over saved ArabRLVR live traces."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


def classify_failure_mode(trace_obj: dict[str, Any]) -> str:
    """Classify Turn 1 outcome into an exact, verifiable failure category."""
    if trace_obj["pass_at_1"]:
        return "pass_at_1"
    t1 = trace_obj["turn1"]
    if t1.get("guardrail_blocked"):
        return "guardrail_blocked"
    if t1.get("error"):
        return "api_error"
    if t1.get("finish_reason") == "length":
        # Check if exact expected integer/fraction already appeared near the end of reasoning_content!
        exp = str(t1.get("expected", "")).strip()
        cot = str(t1.get("reasoning_content", ""))
        if trace_obj.get("verifier_type") == "exact" and exp:
            if re.search(rf"(?<!\d){re.escape(exp)}(?!\d)", cot):
                return "length_trunc_answer_already_in_cot"
        return "length_trunc_mid_derivation"
    if trace_obj.get("verifier_type") == "lean4":
        fb = str(t1.get("verifier_feedback", ""))
        if "LEAN_VERIFIER_FAIL" in fb:
            return "lean4_signature_or_cheat_error"
        return "lean4_kernel_error"
    if not t1.get("extracted"):
        return "format_parse_fail"
    return "wrong_answer"


def audit_traces_dir(traces_dir: Path) -> dict[str, Any]:
    counts: dict[str, dict[str, int]] = {"en": {}, "ar": {}}
    trunc_with_ans: list[str] = []
    for p in sorted(traces_dir.glob("*.json")):
        obj = json.loads(p.read_text(encoding="utf-8"))
        lang = obj["lang"]
        cat = classify_failure_mode(obj)
        counts[lang][cat] = counts[lang].get(cat, 0) + 1
        if cat == "length_trunc_answer_already_in_cot":
            trunc_with_ans.append(f"{obj['task_id']}[{lang.upper()}]")
    return {
        "failure_taxonomy": counts,
        "truncated_despite_correct_answer_in_cot": trunc_with_ans,
    }


if __name__ == "__main__":
    import sys

    td = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("results_live/traces")
    print(json.dumps(audit_traces_dir(td), indent=2, ensure_ascii=False))
