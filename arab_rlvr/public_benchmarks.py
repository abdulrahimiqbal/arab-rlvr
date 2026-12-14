"""Fetch and locally cache read-only public Arabic benchmark test splits from Hugging Face.

Benchmarks (strictly evaluation-only, zero training overlap):
  1. IFM/Arabic-gsm8k_verified (main_test)  - Verified Arabic GSM8K multi-step math
  2. khalidalt/arMath (test)                - Arabic math word problems (AraMath source)
  3. OALL/Arabic_EXAMS (test)               - Official Open Arabic LLM Leaderboard Arabic EXAMS
"""

from __future__ import annotations

import json
import re
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

CACHE_DIR = Path(__file__).resolve().parent.parent / "data_public_cache"


def _fetch_hf_rows(dataset: str, config: str, split: str, limit: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    offset = 0
    while len(rows) < limit:
        batch = min(100, limit - len(rows))
        qs = urllib.parse.urlencode(
            {"dataset": dataset, "config": config, "split": split, "offset": offset, "length": batch}
        )
        url = f"https://datasets-server.huggingface.co/rows?{qs}"
        req = urllib.request.Request(url, headers={"User-Agent": "ArabRLVR/0.2"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        chunk = data.get("rows") or []
        if not chunk:
            break
        for item in chunk:
            rows.append(item["row"])
        offset += len(chunk)
        if len(chunk) < batch:
            break
    return rows[:limit]


def load_arabic_gsm8k_test(limit: int = 100) -> list[dict[str, Any]]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / f"arabic_gsm8k_test_{limit}.json"
    if cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8"))

    raw = _fetch_hf_rows("IFM/Arabic-gsm8k_verified", "default", "main_test", limit)
    out = []
    for idx, r in enumerate(raw):
        ans_raw = str(r.get("answer", ""))
        m = re.search(r"####\s*([^\n]+)", ans_raw)
        expected = m.group(1).replace(",", "").strip() if m else ""
        if not expected:
            continue
        out.append(
            {
                "id": f"GSM8K_AR_{idx:04d}",
                "question": str(r["question"]).strip(),
                "expected": expected,
            }
        )
    cache_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def load_armath_test(limit: int = 100) -> list[dict[str, Any]]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / f"armath_test_{limit}.json"
    if cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8"))

    raw = _fetch_hf_rows("khalidalt/arMath", "default", "test", limit)
    out = []
    for idx, r in enumerate(raw):
        val = r.get("answer")
        if val is None:
            continue
        fval = float(val)
        expected = str(int(round(fval))) if abs(fval - round(fval)) < 1e-6 else f"{fval:.6g}"
        out.append(
            {
                "id": f"ARMATH_{idx:04d}",
                "question": str(r["question"]).strip(),
                "expected": expected,
                "equation": str(r.get("equation", "")),
            }
        )
    cache_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def load_arabic_exams_test(limit: int = 120) -> list[dict[str, Any]]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / f"arabic_exams_test_{limit}.json"
    if cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8"))

    # Pull all 537 test rows and take deterministic stratified sample across subjects
    raw = _fetch_hf_rows("OALL/Arabic_EXAMS", "default", "test", 537)
    by_subj: dict[str, list[dict[str, Any]]] = {}
    for r in raw:
        subj = str(r.get("subject", "unknown"))
        by_subj.setdefault(subj, []).append(r)

    selected: list[dict[str, Any]] = []
    # Round-robin across subjects for balanced subject coverage
    subjects = sorted(by_subj.keys())
    idx_map = {s: 0 for s in subjects}
    while len(selected) < limit:
        added_any = False
        for s in subjects:
            if idx_map[s] < len(by_subj[s]) and len(selected) < limit:
                r = by_subj[s][idx_map[s]]
                idx_map[s] += 1
                ans = str(r.get("answer", "")).strip().upper()
                if ans in ("A", "B", "C", "D"):
                    selected.append(
                        {
                            "id": str(r.get("id", f"EXAMS_{len(selected)}")),
                            "subject": s,
                            "question": str(r.get("question", "")).strip(),
                            "A": str(r.get("A", "")).strip(),
                            "B": str(r.get("B", "")).strip(),
                            "C": str(r.get("C", "")).strip(),
                            "D": str(r.get("D", "")).strip(),
                            "answer": ans,
                        }
                    )
                    added_any = True
        if not added_any:
            break

    cache_path.write_text(json.dumps(selected, ensure_ascii=False, indent=2), encoding="utf-8")
    return selected
