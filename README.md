# ArabRLVR — Procedural Arabic & Sovereign Saudi RLVR Gym + `ALLaM-7B` Post-Training

[![ArabRLVR CI](https://github.com/abdulrahimiqbal/arab-rlvr/actions/workflows/ci.yml/badge.svg)](https://github.com/abdulrahimiqbal/arab-rlvr/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**An 8-domain zero-contamination procedural Arabic & Sovereign Saudi RLVR environment (`Z3 SMT`, `Lean 4.36.0`, exact zero-float `fractions.Fraction`, and deterministic `Ar-IFEval` verifiers), paired with a reproducible six-way RFT + Online GRPO + Model Soup post-training ablation on HUMAIN's [`humain-ai/ALLaM-7B-Instruct-preview`](https://huggingface.co/humain-ai/ALLaM-7B-Instruct-preview) and live diagnostics on `humain-m3-preview` / `humain-m3-research-preview`.**

- **🏆 #1 Open 7B–9B Model (`ALLaM-7B-ArabRLVR-v2`, `63.30%` Macro, `p = 1.91e-7`):** https://huggingface.co/Rahimiqbal/ALLaM-7B-ArabRLVR-v2
- **Live 11-Model Leaderboard & Side-by-Side Trace Explorer (HF Space):** https://huggingface.co/spaces/Rahimiqbal/Sovereign-Arabic-RLVR-Leaderboard
- **Post-Trained Model v1 (`55.49%` OALL/Arabic_EXAMS):** https://huggingface.co/Rahimiqbal/ALLaM-7B-ArabRLVR-v1
- **Pure Zero-SFT GRPO Adapter (`88.0%` `ArMATH` OOD):** https://huggingface.co/Rahimiqbal/ALLaM-7B-Zero-GRPO
- **Verifier-Checked Dataset (`1,180` episodes):** https://huggingface.co/datasets/Rahimiqbal/ArabRLVR-1K

Every ground truth across the procedural gym and benchmark tasks is verified programmatically in [`tests/`](tests/) (`12/12` pytest green, zero LLM-as-a-judge).

---

## Part 1: Sovereign Arabic RLVR Leaderboard (`n = 1,097` Zero-Leakage Items)

Interactive leaderboard, 8-domain heatmap, and side-by-side RTL trace explorer: https://huggingface.co/spaces/Rahimiqbal/Sovereign-Arabic-RLVR-Leaderboard  
Full breakdown & domain heatmap: [`LEADERBOARD_REPORT.md`](LEADERBOARD_REPORT.md).

| Rank | Model | Org / Region | Params | `ArabRLVR-Test` (`160`) | `Arabic-GSM8K` (`200`) | `ArMATH` (`200`, OOD) | `Arabic_EXAMS` (`537`, OOD) | **Macro Avg** |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | `humain-m3-research-preview` | HUMAIN (Saudi Arabia) | 428B MoE | 94.38% | 94.50% | 96.50% | 64.06%* | **87.36%** |
| **2 (#1 Open 7B–9B)** | **`ALLaM-7B-ArabRLVR-v2` (3-Way Soup)** | **ArabRLVR (on ALLaM-7B)** | **7B** | **51.25%** | **60.00%** | **87.00%** | **54.93%** | **63.30%** |
| 3 | `QCRI/Fanar-1-9B-Instruct` | QCRI (Qatar) | 9B | 35.00% | 74.50% | 89.00% | 54.19% | **63.17%** |
| 4 | **`ALLaM-7B M3-Distill RFT (v2 Pre-Soup)`** | **ArabRLVR (on ALLaM-7B)** | **7B** | **56.88%** | 59.00% | 82.00% | 53.45% | **62.83%** |
| 5 | `Qwen/Qwen2.5-7B-Instruct` | Alibaba Qwen (Global) | 7B | 32.50% | 72.50% | 92.50% | 51.02% | **62.13%** |
| 6 | **`ALLaM-7B Cold-Start RFT`** | ArabRLVR (on ALLaM-7B) | 7B | 55.00% | 52.50% | 77.00% | 54.56% | **59.77%** |
| 7 | **`ALLaM-7B RFT + Online GRPO`** | ArabRLVR (on ALLaM-7B) | 7B | 53.12% (`Ar-IFEval 95%`) | 51.00% | 79.00% | 53.82% | **59.23%** |
| 8 | **`ALLaM-7B-ArabRLVR-v1` (Soup)** | ArabRLVR (on ALLaM-7B) | 7B | 32.50% | 61.00% | 81.00% | **55.49%** | **57.50%** |
| 9 | `silma-ai/SILMA-9B-Instruct-v1.0` | SILMA AI (Pan-Arabic) | 9B | 17.50% | 64.00% | 90.50% | 49.53% | **55.38%** |
| 10 | **`ALLaM-7B-Zero-GRPO`** | ArabRLVR (on ALLaM-7B) | 7B | 18.12% | 57.50% | **88.00%** | 54.75% | **54.59%** |
| 11 | `humain-ai/ALLaM-7B-Instruct` (Base) | HUMAIN / SDAIA | 7B | 21.88% | 55.50% | 82.50% | 54.56% | **53.61%** |

*\*Open-weight 7B–9B models use exact next-token logprob scoring on `OALL/Arabic_EXAMS`; closed API model `humain-m3-research-preview` uses greedy generative MCQ extraction (`temp=0`). Across all 1,097 Arabic items, `humain-m3-research-preview` hit `0/1,097` guardrail blocks and averaged `7.4%` Arabic characters inside internal `reasoning_content`.*

---

## Part 2: Six-Way Post-Training Ablation on `humain-ai/ALLaM-7B-Instruct-preview` (`n = 1,097` Zero-Leakage Items)

Full paired flips, McNemar exact significance tests, and per-domain breakdowns: [`ALLAM_7B_ARABRLVR_REPORT.md`](ALLAM_7B_ARABRLVR_REPORT.md).

Evaluated in full `bf16` on NVIDIA L40S with `0%` train/test overlap across four benchmarks:
- **`ArabRLVR-Test` (`n=160`):** Unseen procedural seeds (`900,000+`) across 8 domains (Saudi Qudrat, Number Theory, Combinatorics, ZATCA/RETT, Saudi Labor Law Art. 84–85 / Mirath / Zakat, Z3 Optimization, Arabic Orthography/Abjad, deterministic `Ar-IFEval`).
- **`IFM/Arabic-gsm8k_verified` (`n=200`):** Official `main_test` split.
- **`khalidalt/arMath` (`n=200`, 100% OOD):** Official `test` split (source of HUMAIN's `AraMath` benchmark).
- **`OALL/Arabic_EXAMS` (`n=537`, 100% OOD):** Complete official Open Arabic LLM Leaderboard test split (exact single-pass log-likelihood MCQ).

| Checkpoint | `ArabRLVR-Test` (`n=160`) | `Arabic-GSM8K` (`n=200`) | `ArMATH` (`n=200`, OOD) | `Arabic_EXAMS` (`n=537`, OOD) | **Macro Avg** | **Total (`n=1,097`)** | **McNemar `p` vs Base** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Base `ALLaM-7B-Instruct` (`v2.33.0.30`) | 21.88% | 55.50% | 82.50% | 54.56% | **53.61%** | 604/1097 (55.06%) | — |
| Stage 1a: Cold-Start RFT (`ArabRLVR-1K`, 3 ep) | **55.00%** (`+33.1 pp`) | 52.50% | 77.00% | 54.56% | **59.77%** | **640/1097 (58.34%)** | **`0.0113`** |
| Stage 1b: Mixed SFT (`ArabRLVR-1K` + GSM8K-train) | 48.12% | 48.00%* | 86.50% | 54.75% | **59.34%** | **640/1097 (58.34%)** | **`0.0046`** |
| Pure Online GRPO (`ALLaM-7B-Zero-GRPO`, zero SFT) | 18.12% | 57.50% | **88.00%** (`+5.5 pp`) | 54.75% | **54.59%** | 614/1097 (55.97%) | `0.3584` |
| Two-Stage `RFT + Online GRPO` | 53.12% (`Ar-IFEval 95%`) | 51.00% | 79.00% | 53.82% | **59.23%** | 634/1097 (57.79%) | **`0.0267`** |
| **`ALLaM-7B-ArabRLVR-v1` (Model Soup `0.6/0.4`)** | **32.50%** (`+10.6 pp`) | **61.00%** (`+5.5 pp`) | 81.00% | **55.49%** (`+0.93 pp`) | **57.50%** | **634/1097 (57.79%)** | **`0.0140`** |

*\*Diagnostic finding: SFT on GSM8K's terse 2–3 line human annotations compressed `ALLaM-7B`'s natural Arabic CoT by 65% (`732 → 259` chars), lifting short `ArMATH` (`+4.0 pp`) while hurting 5-step `Arabic-GSM8K`. Pure Online GRPO avoided CoT compression entirely, and Task-Arithmetic Model Soup (`0.60` Pure-GRPO + `0.40` RFT+GRPO) beat both parents super-additively on `Arabic-GSM8K` (`61.0%`) and `OALL/Arabic_EXAMS` (`55.49%`).*

---

## Part 3: Live Diagnostics on `humain-m3-preview` (52 Paired EN/AR Runs + Lean 4.36.0)

Full report & verified `chatcmpl-guardrail-*` IDs: [`ARAB_RLVR_REPORT.md`](ARAB_RLVR_REPORT.md).

- **Symbolic Math + Z3 (16 paired tasks):** AR **`15/16` (`93.8%`) → `16/16` (`100.0%` Pass@2)** vs EN `13/16` (`81.2%`); Arabic used `34.1%` fewer tokens (`2,831` vs `4,294`) and `31.4%` lower latency.
- **99% English Internal CoT + Spelling Corruption:** `22/22` unblocked Arabic prompts were English-dominant inside `reasoning_content` (`1.6%` mean Arabic chars). On Eastern Abjad (`SR05`), pivoting `"الرياض"` → English `"Al-Riyadh"` caused M3 to spell Saudi Arabia's capital as `ا-ل-ر-ي-ا-ض-د` (`1590` vs `1586`).
- **Sovereign Saudi Output-Guardrail Blocks:** `8/8` runs across Islamic Inheritance, Saudi Labor Law Articles 84–85, and Zakat were killed by HUMAIN Node's **output** guardrail after `4.9s–28.3s` of live GPU inference (`usage: 0`).
- **Core Lean 4.36.0 Proofs:** `0/4` EN, `0/4` AR baseline (`7/8` burned all `8,192` tokens inside `reasoning_content` returning `content: ""`); `1/4` recovered via 3-turn Lean 4.36.0 compiler loop.

---

## Repository Layout

- [`arab_rlvr/gym.py`](arab_rlvr/gym.py) — 8-domain procedural Arabic/Saudi RLVR environment with strict seed-disjoint train (`0..799,999`) vs held-out test (`900,000+`) splits.
- [`arab_rlvr/verifiers.py`](arab_rlvr/verifiers.py) — Exact zero-float `Fraction` rational verifier (Arabic-Indic `٠-٩`, LaTeX `\dfrac`) + real **Lean 4.36.0** kernel verifier banning `sorry`/`axiom`/helper-definition tampering.
- [`arab_rlvr/symbolic_solvers.py`](arab_rlvr/symbolic_solvers.py) — Verifier-checked native-Arabic step-by-step derivation builders for Saudi Labor Law, Mirath, Zakat, and Eastern Abjad.
- [`data_rlvr_train/verified_episodes.jsonl`](data_rlvr_train/verified_episodes.jsonl) — `ArabRLVR-1K`: `1,180` strictly verifier-checked (`reward == 1.0`) native-Arabic reasoning episodes across all 8 domains.
- [`modal_train/allam_rlvr_modal.py`](modal_train/allam_rlvr_modal.py) — Reproducible Modal L40S `bf16` pipeline for Base Eval, Stage 1 RFT, Online GRPO (clipped surrogate + K3 KL penalty), and Task-Arithmetic Model Soup.
- [`eval/build_ablation_report.py`](eval/build_ablation_report.py) — Recomputes the 6-way ablation table and exact two-sided McNemar `p`-values.

## Quickstart

```bash
python3 -m venv .venv
.venv/bin/pip install z3-solver pytest

# 1. Verify all procedural gym splits (0% leakage), Z3 ground truths, and Lean 4.36.0 proofs
PYTHONPATH=. .venv/bin/python -m pytest -v

# 2. Reproduce the Modal L40S GPU ablation (base_eval -> stage1 -> pure_grpo -> rft_plus_grpo -> soup)
.venv/bin/pip install modal
.venv/bin/modal run modal_train/allam_rlvr_modal.py --mode base_eval
.venv/bin/modal run modal_train/allam_rlvr_modal.py --mode pure_grpo
.venv/bin/modal run modal_train/allam_rlvr_modal.py --mode soup
```
