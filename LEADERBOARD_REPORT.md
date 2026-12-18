# Sovereign Arabic RLVR Leaderboard — Head-to-Head Evaluation Across 1,097 Zero-Leakage Items

Live interactive leaderboard & failure-trace explorer: https://huggingface.co/spaces/Rahimiqbal/Sovereign-Arabic-RLVR-Leaderboard

## Evaluation Protocol
- **Test Set (`n = 1,097`):** Strictly zero-leakage union of `ArabRLVR-Test` (`n = 160`, 8 procedural Sovereign Saudi, math, Z3, Eastern Abjad, and Arabic IFEval domains at unseen seeds `>= 900,000`), `IFM/Arabic-gsm8k_verified` (`n = 200`, `main_test`), `khalidalt/arMath` (`n = 200`, `test`, 100% OOD), and `OALL/Arabic_EXAMS` (`n = 537`, all official test rows, 100% OOD).
- **Exact Verifiers:** Zero-float `fractions.Fraction` symbolic parser (Arabic-Indic `٠-٩`, LaTeX `\dfrac`, percentages) plus deterministic Arabic IFEval constraint checks. Zero LLM-as-a-Judge noise.
- **Decoding & Fairness:** All open-weight 7B-9B models run in native `bf16` with greedy decoding (`do_sample=False`), model-native chat templates and turn-end stop tokens (`<end_of_turn>`, `<|im_end|>`, `<|endoftext|>`, `</s>`), and exact single-pass log-likelihood on `OALL/Arabic_EXAMS`. Closed API model `humain-m3-research-preview` (`428B` MoE) runs at `temperature=0.0` using greedy generative MCQ extraction on `OALL/Arabic_EXAMS` (noted explicitly in the table).

## 1. Overall Leaderboard (`n = 1,097`)

| Rank | Model | Organization | Params | `ArabRLVR-Test` (`160`) | `Arabic-GSM8K` (`200`) | `ArMATH` (`200`, OOD) | `Arabic_EXAMS` (`537`, OOD) | **Macro Avg** | **Total (`1,097`)** | McNemar `p` vs Base ALLaM-7B |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | HUMAIN M3 Research Preview | HUMAIN (Saudi Arabia) | 428B MoE | 94.38% (151/160) | 94.50% (189/200) | 96.50% (193/200) | 64.06%* (344/537) | **87.36%** | 79.95% (877/1097) | `<0.0001` (+292 / -19) |
| 2 | **ALLaM-7B-ArabRLVR-v2 (#1 Open 7B–9B)** | ArabRLVR (on HUMAIN ALLaM-7B) | 7B | 51.25% (82/160) | 60.00% (120/200) | 87.00% (174/200) | 54.93% (295/537) | **63.30%** | 61.17% (671/1097) | `<0.0001` (+116 / -49) |
| 3 | Fanar-1-9B-Instruct | QCRI (Qatar) | 9B | 35.00% (56/160) | 74.50% (149/200) | 89.00% (178/200) | 54.19% (291/537) | **63.17%** | 61.44% (674/1097) | `<0.0001` (+152 / -82) |
| 4 | **ALLaM-7B M3-Distill RFT (v2 Pre-Soup)** | ArabRLVR (on HUMAIN ALLaM-7B) | 7B | 56.88% (91/160) | 59.00% (118/200) | 82.00% (164/200) | 53.45% (287/537) | **62.83%** | 60.16% (660/1097) | `<0.0001` (+120 / -64) |
| 5 | Qwen2.5-7B-Instruct | Alibaba Qwen (Global) | 7B | 32.50% (52/160) | 72.50% (145/200) | 92.50% (185/200) | 51.02% (274/537) | **62.13%** | 59.80% (656/1097) | `0.0011` (+148 / -96) |
| 6 | **ALLaM-7B Cold-Start RFT (ArabRLVR-1K)** | ArabRLVR (on HUMAIN ALLaM-7B) | 7B | 55.00% (88/160) | 52.50% (105/200) | 77.00% (154/200) | 54.56% (293/537) | **59.77%** | 58.34% (640/1097) | `0.0113` (+114 / -78) |
| 7 | **ALLaM-7B RFT + Online GRPO** | ArabRLVR (on HUMAIN ALLaM-7B) | 7B | 53.12% (85/160) | 51.00% (102/200) | 79.00% (158/200) | 53.82% (289/537) | **59.23%** | 57.79% (634/1097) | `0.0267` (+101 / -71) |
| 8 | **ALLaM-7B-ArabRLVR-v1 (Model Soup)** | ArabRLVR (on HUMAIN ALLaM-7B) | 7B | 32.50% (52/160) | 61.00% (122/200) | 81.00% (162/200) | 55.49% (298/537) | **57.50%** | 57.79% (634/1097) | `0.0140` (+85 / -55) |
| 9 | SILMA-9B-Instruct-v1.0 | SILMA AI (Pan-Arabic) | 9B | 17.50% (28/160) | 64.00% (128/200) | 90.50% (181/200) | 49.53% (266/537) | **55.38%** | 54.97% (603/1097) | `1.0000` (+127 / -128) |
| 10 | **ALLaM-7B-Zero-GRPO (Pure Online GRPO)** | ArabRLVR (on HUMAIN ALLaM-7B) | 7B | 18.12% (29/160) | 57.50% (115/200) | 88.00% (176/200) | 54.75% (294/537) | **54.59%** | 55.97% (614/1097) | `0.3584` (+53 / -43) |
| 11 | ALLaM-7B-Instruct-preview (Base) | HUMAIN / SDAIA (Saudi Arabia) | 7B | 21.88% (35/160) | 55.50% (111/200) | 82.50% (165/200) | 54.56% (293/537) | **53.61%** | 55.06% (604/1097) | `—` (—) |
| 12 | Falcon3-7B-Instruct | TII (UAE / Abu Dhabi) | 7B | 11.25% (18/160) | 17.50% (35/200) | 69.50% (139/200) | 26.82% (144/537) | **31.27%** | 30.63% (336/1097) | `<0.0001` (+89 / -357) |

*Note: `humain-m3-research-preview` (`428B` MoE) is evaluated via the HUMAIN Node API (`temperature=0.0`), which does not expose token logprobs; its `OALL/Arabic_EXAMS` score reflects greedy generative MCQ extraction, whereas all open-weight 7B-9B models use exact next-token logprob scoring.*

## 2. Sovereign & Procedural Breakdown (`ArabRLVR-Test`, `n = 160` across 8 Domains)

| Model | Qudrat | NumTheory | Combinatorics | Saudi ZATCA | Labor/Mirath/Zakat | Z3 Opt | Abjad/Ortho | Ar-IFEval | **Overall** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| HUMAIN M3 Research Preview | 100% | 95% | 95% | 100% | 100% | 95% | 100% | 70% | **94.38%** |
| **ALLaM-7B-ArabRLVR-v2 (#1 Open 7B–9B)** | 75% | 10% | 20% | 95% | 55% | 20% | 60% | 75% | **51.25%** |
| Fanar-1-9B-Instruct | 85% | 10% | 0% | 85% | 5% | 5% | 40% | 50% | **35.00%** |
| **ALLaM-7B M3-Distill RFT (v2 Pre-Soup)** | 80% | 20% | 35% | 85% | 55% | 30% | 60% | 90% | **56.88%** |
| Qwen2.5-7B-Instruct | 80% | 0% | 15% | 80% | 0% | 20% | 10% | 55% | **32.50%** |
| **ALLaM-7B Cold-Start RFT (ArabRLVR-1K)** | 85% | 15% | 35% | 95% | 55% | 25% | 45% | 85% | **55.00%** |
| **ALLaM-7B RFT + Online GRPO** | 80% | 10% | 35% | 90% | 40% | 35% | 40% | 95% | **53.12%** |
| **ALLaM-7B-ArabRLVR-v1 (Model Soup)** | 70% | 10% | 0% | 75% | 15% | 5% | 30% | 55% | **32.50%** |
| SILMA-9B-Instruct-v1.0 | 65% | 5% | 0% | 65% | 0% | 0% | 0% | 5% | **17.50%** |
| **ALLaM-7B-Zero-GRPO (Pure Online GRPO)** | 40% | 0% | 0% | 40% | 10% | 0% | 0% | 55% | **18.12%** |
| ALLaM-7B-Instruct-preview (Base) | 50% | 5% | 0% | 55% | 0% | 5% | 0% | 60% | **21.88%** |
| Falcon3-7B-Instruct | 35% | 0% | 0% | 5% | 0% | 0% | 0% | 50% | **11.25%** |

## 3. `humain-m3-research-preview` (428B MoE) Telemetry Across All 1,097 Arabic Items

- **Gateway Output-Guardrail Blocks:** `0 / 1,097` (confirming that the research tier removes the false-positive statutory blocks observed on standard `humain-m3-preview`)
- **CoT Length Truncations (`finish_reason=length`, empty `content`):** `13 / 1,097`
- **Mean Internal CoT Arabic Character Ratio:** `7.4%`
