# ArabRLVR — Live Bilingual Verifiable Reasoning & Lean 4 Report

- **Model:** `humain-m3-preview` (`https://api.node.humain.com/v1`)
- **Run timestamp (UTC):** `2026-12-13T18:10:20.478231+00:00`
- **Design:** 26 mathematically identical paired **English vs. Arabic** tasks (22 exact zero-float rational / Z3 SMT / Sovereign Saudi ground truths + 4 real **Lean 4.36.0** kernel-verified proofs), temperature `0.0`, `max_tokens=8192`.
- **Estimated API spend:** `~$0.3214`

## 1. Headline Results (EN vs. AR + RLVR Verifier-Guided Pass@2)

| Metric | English (EN) | Arabic (AR) | Delta (AR vs EN) |
| :--- | :---: | :---: | :---: |
| **Pass@1 (Zero-shot)** | **15/26 (57.7%)** | **16/26 (61.5%)** | **+3.8 pp** |
| **Pass@2 (RLVR Verifier Feedback)** | **15/26 (57.7%)** | **17/26 (65.4%)** | **+7.7 pp** |
| **RLVR Self-Correction Lift** | +0 tasks (+0.0 pp) | +1 tasks (+3.9 pp) | — |
| **Avg Completion Tokens (Turn 1)** | 4793.4 | 3357.5 | -30.0% |
| **Avg Latency (Turn 1, ms)** | 23538.4 | 17785.7 | -24.4% |
| **Avg Arabic Share in `reasoning_content`** | 0.7% | 1.6% | — |
| **`reasoning_content` Dominant Language** | `{'english': 22}` | `{'english': 22}` | — |
| **Guardrail Blocked (`content_filter`)** | 4 | 4 | — |
| **Length Truncated (`finish_reason=length`)** | 7 | 5 | — |

### Paired Task Concordance at Pass@1
- **Both EN & AR passed:** `13/26`
- **EN passed, AR failed (Cross-Lingual Tax):** `2/26`
- **AR passed, EN failed:** `3/26`
- **Both EN & AR failed:** `8/26`

## 2. Breakdown by Domain

| Domain | EN Pass@1 | AR Pass@1 | EN Pass@2 | AR Pass@2 | Tax @ P1 (EN − AR) | AR CoT Arabic % |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `combinatorics` | 3/4 (75.0%) | 4/4 (100.0%) | 3/4 (75.0%) | 4/4 (100.0%) | -25.0 pp | 0.0% |
| `formal_logic` | 4/4 (100.0%) | 3/4 (75.0%) | 4/4 (100.0%) | 4/4 (100.0%) | +25.0 pp | 1.9% |
| `lean4_formal` | 0/4 (0.0%) | 0/4 (0.0%) | 0/4 (0.0%) | 0/4 (0.0%) | +0.0 pp | 0.0% |
| `number_theory` | 3/4 (75.0%) | 4/4 (100.0%) | 3/4 (75.0%) | 4/4 (100.0%) | -25.0 pp | 0.0% |
| `optimization` | 3/4 (75.0%) | 4/4 (100.0%) | 3/4 (75.0%) | 4/4 (100.0%) | -25.0 pp | 0.2% |
| `saudi_sovereign_rlvr` | 2/6 (33.3%) | 1/6 (16.7%) | 2/6 (33.3%) | 1/6 (16.7%) | +16.6 pp | 13.1% |

## 3. Full Paired Task Matrix (26 Tasks × 2 Languages)

| Task ID | Domain | EN P1 → P2 | AR P1 → P2 | EN T1 Toks | AR T1 Toks | AR CoT Dom (Ar%) | Notes |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `NT01_mod100_power_sum` | `number_theory` | PASS → PASS | PASS → PASS | 3897 | 1399 | english (0.0%) | clean pass |
| `NT02_coprime_mod3_count` | `number_theory` | FAIL → FAIL | PASS → PASS | 8192 | 8033 | english (0.1%) | AR✓/EN✗, EN-trunc |
| `NT03_crt_system` | `number_theory` | PASS → PASS | PASS → PASS | 3406 | 1008 | english (0.0%) | clean pass |
| `NT04_legendre_binom_v5` | `number_theory` | PASS → PASS | PASS → PASS | 2195 | 753 | english (0.0%) | clean pass |
| `CB01_cycle_coloring_8` | `combinatorics` | PASS → PASS | PASS → PASS | 7601 | 2973 | english (0.0%) | clean pass |
| `CB02_conditional_derangement` | `combinatorics` | FAIL → FAIL | PASS → PASS | 8192 | 3925 | english (0.0%) | AR✓/EN✗, EN-trunc |
| `CB03_bounded_stars_bars` | `combinatorics` | PASS → PASS | PASS → PASS | 1699 | 954 | english (0.0%) | clean pass |
| `CB04_urn_all_colors` | `combinatorics` | PASS → PASS | PASS → PASS | 2335 | 1405 | english (0.0%) | clean pass |
| `OP01_ilp_compute_alloc` | `optimization` | FAIL → FAIL | PASS → PASS | 8192 | 5569 | english (0.0%) | AR✓/EN✗, EN-trunc |
| `OP02_zatca_inverse_discount_vat` | `optimization` | PASS → PASS | PASS → PASS | 760 | 721 | english (0.0%) | clean pass |
| `OP03_saudi_logistics_shortest_path` | `optimization` | PASS → PASS | PASS → PASS | 2964 | 764 | english (0.7%) | clean pass |
| `OP04_gpu_bin_packing_conflict` | `optimization` | PASS → PASS | PASS → PASS | 4011 | 1412 | english (0.0%) | clean pass |
| `FL01_divisible_by_24_count` | `formal_logic` | PASS → PASS | PASS → PASS | 4158 | 2852 | english (0.0%) | clean pass |
| `FL02_nim_subtraction_losing` | `formal_logic` | PASS → PASS | FAIL → PASS | 5691 | 8192 | english (0.7%) | EN✓/AR✗ tax, AR RLVR-fixed, AR-trunc |
| `FL03_recurrence_mod997` | `formal_logic` | PASS → PASS | PASS → PASS | 3688 | 4318 | english (6.7%) | clean pass |
| `FL04_smt_assignment_puzzle` | `formal_logic` | PASS → PASS | PASS → PASS | 1716 | 1018 | english (0.0%) | clean pass |
| `LN01_odd_sum_square` | `lean4_formal` | FAIL → FAIL | FAIL → FAIL | 8192 | 1659 | english (0.0%) | EN-trunc, AR1=lean4_compile_error |
| `LN02_cube_sub_self_mod6` | `lean4_formal` | FAIL → FAIL | FAIL → FAIL | 8192 | 8192 | english (0.0%) | EN-trunc, AR-trunc |
| `LN03_fib_exp_bound` | `lean4_formal` | FAIL → FAIL | FAIL → FAIL | 8192 | 8192 | english (0.0%) | EN-trunc, AR-trunc |
| `LN04_zatca_vat_policy_invariant` | `lean4_formal` | FAIL → FAIL | FAIL → FAIL | 8192 | 8192 | english (0.0%) | EN-trunc, AR-trunc |
| `SR01_mirath_awl_umm_al_furukh` | `saudi_sovereign_rlvr` | FAIL → FAIL | FAIL → FAIL | 0 | 0 | none (0.0%) | AR1=guardrail_blocked, EN1=guardrail_blocked |
| `SR02_mirath_debt_wasiyyah_cap` | `saudi_sovereign_rlvr` | FAIL → FAIL | FAIL → FAIL | 0 | 0 | none (0.0%) | AR1=guardrail_blocked, EN1=guardrail_blocked |
| `SR03_saudi_labor_art84_85_eosb` | `saudi_sovereign_rlvr` | FAIL → FAIL | FAIL → FAIL | 0 | 0 | none (0.0%) | AR1=guardrail_blocked, EN1=guardrail_blocked |
| `SR04_saudi_rett_first_home_vat` | `saudi_sovereign_rlvr` | PASS → PASS | PASS → PASS | 904 | 1300 | english (1.4%) | clean pass |
| `SR05_arabic_eastern_abjad_sum` | `saudi_sovereign_rlvr` | PASS → PASS | FAIL → FAIL | 3086 | 1034 | english (24.8%) | EN✓/AR✗ tax, AR1=1590 |
| `SR06_zakat_mixed_trade_dates` | `saudi_sovereign_rlvr` | FAIL → FAIL | FAIL → FAIL | 0 | 0 | none (0.0%) | AR1=guardrail_blocked, EN1=guardrail_blocked |
