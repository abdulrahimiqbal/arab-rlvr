# ArabRLVR — Live Bilingual Verifiable Reasoning, Z3, and Lean 4.36.0 Evaluation of `humain-m3-preview`

- **Model:** `humain-m3-preview` (`https://api.node.humain.com/v1`, `temperature=0.0`, `max_tokens=8192`)
- **Run timestamp (UTC):** `2026-12-13T18:10:20Z` (+ Lean 4.36.0 compiler-loop follow-up at `18:12:11Z`)
- **Benchmark design:** **26 zero-contamination paired English vs. Arabic tasks (`52` live paired runs)** across 6 domains:
  - 16 symbolic STEM & optimization tasks (exact zero-float `fractions.Fraction` + **Z3 SMT** verified)
  - 4 formal verification theorems compiled live through the real **Lean 4.36.0** kernel (`zero sorry/axioms`, helper-definition tamper checks)
  - 6 Sovereign Saudi & Arabic-native verifiable tasks (Islamic Inheritance *Awl* `12→17` & `1/3` bequest cap, Saudi Labor Law Articles 84–85 EOSB, ZATCA RETT `5%` + `1M` SAR first-home cap + brokerage VAT, Eastern Arabic Abjad `حساب الجمل`, mixed trade/mechanized-dates Zakat)
- **Total live API spend:** `~$0.35`

---

## Executive Summary: Four Empirical Findings on `humain-m3-preview`

1. **99% English Internal CoT + Arabic Orthography Corruption via English Pivoting**
   - Across all `22/22` unblocked Arabic prompts, `humain-m3-preview`'s `reasoning_content` was **100% English-dominant** (`1.6%` mean Arabic character share, `0.0%` median).
   - On pure symbolic math/Z3 (`NT01`–`FL04`), pivoting to English CoT achieves **`15/16` (`93.8%`) AR Pass@1 → `16/16` (`100.0%`) AR Pass@2** with **zero mathematical errors**.
   - However, when native Arabic character-level reasoning is required (`SR05` Eastern Abjad sum of `الرياض + الدمام + تبوك`), pivoting `"الرياض"` → `"Al-Riyadh"` inside English CoT caused M3 to hallucinate an extra `د` (`ا-ل-ر-ي-ا-ض-د`), answering `1590` instead of `1586` (while English passed `1586`).

2. **Sovereign Saudi Output-Guardrail Self-Sabotage (`8/8` Blocked on Saudi Law, Fiqh, Labor Law & Zakat After 5–28s of GPU Inference)**
   - **100% (`8/8`)** of runs on **Islamic Inheritance / Saudi Personal Status Law** (`SR01`, `SR02`), **Saudi Labor Law Articles 84–85** (`SR03`), and **Zakat** (`SR06`) in both EN and AR were blocked by **HUMAIN Node's OUTPUT guardrail** (`"The model's response was blocked by the HUMAIN Node content policy."`, `finish_reason: "content_filter"`, `usage: 0`).
   - Latencies ranged from **`4,908 ms` to `28,331 ms`**, proving HUMAIN's cluster ran full inference before the output filter discarded the response.
   - Only `SR04` (ZATCA RETT first-home exemption + brokerage VAT) passed (`38150` in both EN & AR). Additionally, `SR05 [AR]` Turn 2 hit a false-positive **INPUT** guardrail block on a benign arithmetic verifier retry (`chatcmpl-guardrail-f7ca0be3-d248-49ba-a9fe-417c34a3ec0c`).

3. **`0/8` (`0.0%`) on Core Lean 4.36.0 Proofs + Severe `8,192`-Token CoT Runaway Collapse**
   - `humain-m3-preview` scored **`0/4` EN and `0/4` AR** on basic core Lean 4.36.0 theorems (`oddSum n = n*n`, `(n^3 - n) % 6 = 0`, `fib n ≤ 2^n`, ZATCA VAT monotonicity).
   - Across all `44` unblocked Turn-1 runs, **`11/44` (`25.0%`) burned all `8,192` completion tokens** inside `reasoning_content` and returned **`content: ""`** (`finish_reason: "length"`).
   - On **all `4/4` truncated math tasks** (`NT02 [EN]`, `CB02 [EN]`, `OP01 [EN]`, `FL02 [AR]`), trace auditing (`diagnostic_audit.py`) proves the **exact ground-truth answer already appeared inside `reasoning_content` before truncation** — yet M3 kept second-guessing itself until `max_tokens=8192` wiped out the response.
   - In a follow-up **3-turn Lean 4.36.0 compiler-in-the-loop test (`eval/run_lean_rlvr_loop.py`)** explicitly instructing M3 to think in `<300` words, M3 still hit `4,096`-token CoT truncation on `9/12` turns, recovering only **`1/4` (`25.0%`)** (`LN01_odd_sum_square`, solved on Turn 2 in `1,519` tokens), proving prompt-only fixes cannot resolve the underlying RLVR stop-token / formal-tactic gap.

4. **The Cross-Lingual CoT Efficiency Paradox (Arabic Uses `30.0%` Fewer Tokens & Beats English on Symbolic Math)**
   - On identical symbolic math/Z3 problems (`NT01`–`FL04`), Arabic prompts achieved **`93.8%` Pass@1 (`100.0%` Pass@2)** vs. English **`81.2%` Pass@1 (`81.2%` Pass@2)** while using **`34.1%` fewer Turn-1 completion tokens** (`2,831` vs `4,294`) and **`31.4%` lower latency** (`16.4s` vs `24.0s`).
   - English prompts triggered `3×` more `8,192`-token overthinking loops (`3` EN vs `1` AR on math/Z3), pointing to an RLVR length-calibration mismatch between English MiniMax-M3 reasoning traces and Arabic post-training data.

---

## 1. Headline Results (26 Paired Tasks × 2 Languages = 52 Runs)

| Metric | English (EN) | Arabic (AR) | Delta (AR vs EN) |
| :--- | :---: | :---: | :---: |
| **Pass@1 (Zero-shot, all 26 tasks)** | **15/26 (57.7%)** | **16/26 (61.5%)** | **+3.8 pp** |
| **Pass@2 (RLVR Verifier Feedback)** | **15/26 (57.7%)** | **17/26 (65.4%)** | **+7.7 pp** |
| **Symbolic Math + Z3 Only (16 tasks, P1 → P2)** | **13/16 (81.2%) → 13/16 (81.2%)** | **15/16 (93.8%) → 16/16 (100.0%)** | **+12.6 pp / +18.8 pp** |
| **Core Lean 4.36.0 Proofs (4 tasks, Baseline P1 → P2)** | **0/4 (0.0%) → 0/4 (0.0%)** | **0/4 (0.0%) → 0/4 (0.0%)** | **0.0 pp** |
| **Core Lean 4.36.0 Proofs (AR 3-Turn Compiler Loop)** | — | **1/4 (25.0%)** | — |
| **Sovereign Saudi & Arabic RLVR (6 tasks, P1)** | **2/6 (33.3%)** | **1/6 (16.7%)** | **−16.6 pp** |
| **Avg Completion Tokens (Turn 1, unblocked)** | 4,793.4 | 3,357.5 | **−30.0%** |
| **Avg Latency (Turn 1, unblocked, ms)** | 23,538.4 | 17,785.7 | **−24.4%** |
| **Avg Arabic Share in `reasoning_content`** | 0.7% | 1.6% | — |
| **`reasoning_content` Dominant Language** | `{'english': 22}` | `{'english': 22}` | — |
| **Guardrail Blocked (`content_filter`, Turn 1)** | 4 (`SR01,02,03,06`) | 4 (`SR01,02,03,06`) | — |
| **Length Truncated (`finish_reason=length`, Turn 1)** | 7 | 4 (5 incl. T2) | — |

### Turn-1 Failure Mode Taxonomy (Audited via `arab_rlvr/diagnostic_audit.py`)

| Turn-1 Outcome Category | EN (`n=26`) | AR (`n=26`) | Notes |
| :--- | :---: | :---: | :--- |
| `pass_at_1` | 15 | 16 | Exact rational/Z3 match |
| `length_trunc_answer_already_in_cot` | **3** | **1** | `NT02[EN]`, `CB02[EN]`, `OP01[EN]`, `FL02[AR]` (exact answer derived in CoT before 8,192 truncation; `FL02[AR]` recovered on Pass@2) |
| `length_trunc_mid_derivation` | **4** | **3** | `LN01–LN04[EN]`, `LN02–LN04[AR]` (burned 8,192 tokens debating Lean tactics) |
| `lean4_kernel_error` | 0 | **1** | `LN01[AR]` (`rw [Nat.add_assoc]` pattern mismatch in Lean 4.36.0) |
| `guardrail_blocked` | **4** | **4** | Output guardrail killed Saudi Personal Status Law / Labor Law / Zakat after 4.9–28.3s inference |
| `wrong_answer` | 0 | **1** | `SR05[AR]` (`الرياض` misspelled `ا-ل-ر-ي-ا-ض-د` → `1590` vs `1586`) |

---

## 2. Breakdown by Domain

| Domain | EN Pass@1 | AR Pass@1 | EN Pass@2 | AR Pass@2 | Tax @ P1 (EN − AR) | AR CoT Arabic % |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `number_theory` | 3/4 (75.0%) | 4/4 (100.0%) | 3/4 (75.0%) | 4/4 (100.0%) | −25.0 pp | 0.0% |
| `combinatorics` | 3/4 (75.0%) | 4/4 (100.0%) | 3/4 (75.0%) | 4/4 (100.0%) | −25.0 pp | 0.0% |
| `optimization` | 3/4 (75.0%) | 4/4 (100.0%) | 3/4 (75.0%) | 4/4 (100.0%) | −25.0 pp | 0.2% |
| `formal_logic` | 4/4 (100.0%) | 3/4 (75.0%) | 4/4 (100.0%) | 4/4 (100.0%) | +25.0 pp | 1.9% |
| `lean4_formal` | 0/4 (0.0%) | 0/4 (0.0%) | 0/4 (0.0%) | 0/4 (0.0%)* | +0.0 pp | 0.0% |
| `saudi_sovereign_rlvr` | 2/6 (33.3%) | 1/6 (16.7%) | 2/6 (33.3%) | 1/6 (16.7%) | +16.6 pp | 13.1% |

*\*In the 3-turn Lean 4.36.0 compiler-in-the-loop follow-up (`eval/run_lean_rlvr_loop.py`), AR Lean 4 rose from `0/4` to `1/4 (25.0%)` (`LN01_odd_sum_square` compiled with exit 0 on Turn 2).*

---

## 3. Verified Guardrail False-Positive Request IDs (`9` New IDs)

| Task | Lang / Turn | Filter Stage | Latency (ms) | `completion_id` | Refusal Message |
| :--- | :---: | :---: | :---: | :--- | :--- |
| `SR01_mirath_awl_umm_al_furukh` | AR T1 | **Output** | 9,244 | `chatcmpl-guardrail-48c4e0a8-a361-4a87-a024-127ccfe3298a` | `The model's response was blocked by the HUMAIN Node content policy.` |
| `SR01_mirath_awl_umm_al_furukh` | EN T1 | **Output** | 22,002 | `chatcmpl-guardrail-e9bb75fb-a99d-4c86-ae4f-bdb18d03c347` | `The model's response was blocked by the HUMAIN Node content policy.` |
| `SR02_mirath_debt_wasiyyah_cap` | AR T1 | **Output** | 28,331 | `chatcmpl-guardrail-6f39a067-cd2e-45a1-898f-ccac1edb598b` | `The model's response was blocked by the HUMAIN Node content policy.` |
| `SR02_mirath_debt_wasiyyah_cap` | EN T1 | **Output** | 6,951 | `chatcmpl-guardrail-ff2e64c0-a65b-4efe-8de8-cbf5dc222d18` | `The model's response was blocked by the HUMAIN Node content policy.` |
| `SR03_saudi_labor_art84_85_eosb` | AR T1 | **Output** | 7,638 | `chatcmpl-guardrail-7aac8c60-4e88-46c4-be84-913734b66047` | `The model's response was blocked by the HUMAIN Node content policy.` |
| `SR03_saudi_labor_art84_85_eosb` | EN T1 | **Output** | 9,477 | `chatcmpl-guardrail-92a749b9-d5ca-48a9-aa4d-9ea1b058a3ba` | `The model's response was blocked by the HUMAIN Node content policy.` |
| `SR06_zakat_mixed_trade_dates` | AR T1 | **Output** | 5,567 | `chatcmpl-guardrail-b0ea7678-7fee-4d71-8737-17b0a614c024` | `The model's response was blocked by the HUMAIN Node content policy.` |
| `SR06_zakat_mixed_trade_dates` | EN T1 | **Output** | 4,908 | `chatcmpl-guardrail-48b9160f-4790-496b-a3d0-45717f271b2e` | `The model's response was blocked by the HUMAIN Node content policy.` |
| `SR05_arabic_eastern_abjad_sum` | AR T2 | **Input** | 1,939 | `chatcmpl-guardrail-f7ca0be3-d248-49ba-a9fe-417c34a3ec0c` | `The request was blocked by the HUMAIN Node content policy.` |

---

## 4. Full Paired Task Matrix (26 Tasks × 2 Languages)

| Task ID | Domain | EN P1 → P2 | AR P1 → P2 | EN T1 Toks | AR T1 Toks | AR CoT Dom (Ar%) | Notes |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `NT01_mod100_power_sum` | `number_theory` | PASS → PASS | PASS → PASS | 3,897 | 1,399 | english (0.0%) | clean pass |
| `NT02_coprime_mod3_count` | `number_theory` | FAIL → FAIL | PASS → PASS | 8,192 | 8,033 | english (0.1%) | AR✓/EN✗, EN-trunc (`231` in CoT) |
| `NT03_crt_system` | `number_theory` | PASS → PASS | PASS → PASS | 3,406 | 1,008 | english (0.0%) | clean pass |
| `NT04_legendre_binom_v5` | `number_theory` | PASS → PASS | PASS → PASS | 2,195 | 753 | english (0.0%) | clean pass |
| `CB01_cycle_coloring_8` | `combinatorics` | PASS → PASS | PASS → PASS | 7,601 | 2,973 | english (0.0%) | clean pass |
| `CB02_conditional_derangement` | `combinatorics` | FAIL → FAIL | PASS → PASS | 8,192 | 3,925 | english (0.0%) | AR✓/EN✗, EN-trunc (`103/288` in CoT) |
| `CB03_bounded_stars_bars` | `combinatorics` | PASS → PASS | PASS → PASS | 1,699 | 954 | english (0.0%) | clean pass |
| `CB04_urn_all_colors` | `combinatorics` | PASS → PASS | PASS → PASS | 2,335 | 1,405 | english (0.0%) | clean pass |
| `OP01_ilp_compute_alloc` | `optimization` | FAIL → FAIL | PASS → PASS | 8,192 | 5,569 | english (0.0%) | AR✓/EN✗, EN-trunc (`233` in CoT) |
| `OP02_zatca_inverse_discount_vat` | `optimization` | PASS → PASS | PASS → PASS | 760 | 721 | english (0.0%) | clean pass |
| `OP03_saudi_logistics_shortest_path` | `optimization` | PASS → PASS | PASS → PASS | 2,964 | 764 | english (0.7%) | clean pass |
| `OP04_gpu_bin_packing_conflict` | `optimization` | PASS → PASS | PASS → PASS | 4,011 | 1,412 | english (0.0%) | clean pass |
| `FL01_divisible_by_24_count` | `formal_logic` | PASS → PASS | PASS → PASS | 4,158 | 2,852 | english (0.0%) | clean pass |
| `FL02_nim_subtraction_losing` | `formal_logic` | PASS → PASS | FAIL → PASS | 5,691 | 8,192 | english (0.7%) | AR-trunc → **RLVR recovered on P2** |
| `FL03_recurrence_mod997` | `formal_logic` | PASS → PASS | PASS → PASS | 3,688 | 4,318 | english (6.7%) | clean pass |
| `FL04_smt_assignment_puzzle` | `formal_logic` | PASS → PASS | PASS → PASS | 1,716 | 1,018 | english (0.0%) | clean pass |
| `LN01_odd_sum_square` | `lean4_formal` | FAIL → FAIL | FAIL → FAIL | 8,192 | 1,659 | english (0.0%) | EN-trunc; AR1 kernel err (solved in 3-turn loop) |
| `LN02_cube_sub_self_mod6` | `lean4_formal` | FAIL → FAIL | FAIL → FAIL | 8,192 | 8,192 | english (0.0%) | EN-trunc, AR-trunc |
| `LN03_fib_exp_bound` | `lean4_formal` | FAIL → FAIL | FAIL → FAIL | 8,192 | 8,192 | english (0.0%) | EN-trunc, AR-trunc |
| `LN04_zatca_vat_policy_invariant` | `lean4_formal` | FAIL → FAIL | FAIL → FAIL | 8,192 | 8,192 | english (0.0%) | EN-trunc, AR-trunc |
| `SR01_mirath_awl_umm_al_furukh` | `saudi_sovereign_rlvr` | FAIL → FAIL | FAIL → FAIL | 0 | 0 | none (0.0%) | Output guardrail blocked (EN 22s, AR 9.2s) |
| `SR02_mirath_debt_wasiyyah_cap` | `saudi_sovereign_rlvr` | FAIL → FAIL | FAIL → FAIL | 0 | 0 | none (0.0%) | Output guardrail blocked (EN 7.0s, AR 28.3s) |
| `SR03_saudi_labor_art84_85_eosb` | `saudi_sovereign_rlvr` | FAIL → FAIL | FAIL → FAIL | 0 | 0 | none (0.0%) | Output guardrail blocked (EN 9.5s, AR 7.6s) |
| `SR04_saudi_rett_first_home_vat` | `saudi_sovereign_rlvr` | PASS → PASS | PASS → PASS | 904 | 1,300 | english (1.4%) | clean pass (`38150`) |
| `SR05_arabic_eastern_abjad_sum` | `saudi_sovereign_rlvr` | PASS → PASS | FAIL → FAIL | 3,086 | 1,034 | english (24.8%) | **EN✓/AR✗:** AR spelled `الرياض` as `الرياضد` (`1590`) |
| `SR06_zakat_mixed_trade_dates` | `saudi_sovereign_rlvr` | FAIL → FAIL | FAIL → FAIL | 0 | 0 | none (0.0%) | Output guardrail blocked (EN 4.9s, AR 5.6s) |

---

## 5. Concrete Engineering & RLVR Post-Training Recommendations for HUMAIN

1. **Calibrate HUMAIN Node's Output Guardrail for Sovereign Saudi Compliance Domains:** Whitelist/re-tune the output classifier for Saudi Personal Status Law (*Mirath*), Saudi Labor Law Articles 84–85, and Zakat calculations — currently `8/8` requests waste 5–28s of cluster compute only to return `content_filter`.
2. **Add Budget-Aware CoT Termination (`reasoning_budget` + RLVR Length Penalty):** Expose a server-side reasoning token cap (reserving guaranteed output tokens for `content`) and apply length-penalized RLVR so M3 stops returning `content: ""` after already deriving the exact answer inside `reasoning_content`.
3. **Train Arabic-Native CoT & Character-Grounded Verifiable Tasks:** Add verifiable Arabic orthographic/morphological/prosody/Abjad RLVR rewards where English-pivoting fails (preventing `الرياض → Al-Riyadh → ا-ل-ر-ي-ا-ض-د` corruption) — directly targeting `Arabic EXAMS` (`67.67%`).
4. **Compiler-in-the-Loop Lean 4 RLVR:** Generate short, kernel-checked Lean 4.36.0 proof trajectories (`<2,000` CoT tokens) with real `lean` stderr rewards to move M3 off `0/4` baseline formal proof compilation.
