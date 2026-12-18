---
title: Sovereign Arabic RLVR Leaderboard
emoji: 🧭
colorFrom: green
colorTo: gray
sdk: static
app_file: index.html
pinned: false
license: apache-2.0
models:
  - humain-ai/ALLaM-7B-Instruct-preview
  - Rahimiqbal/ALLaM-7B-ArabRLVR-v2
  - Rahimiqbal/ALLaM-7B-ArabRLVR-v1
  - Rahimiqbal/ALLaM-7B-Zero-GRPO
  - tiiuae/Falcon3-7B-Instruct
  - QCRI/Fanar-1-9B-Instruct
  - silma-ai/SILMA-9B-Instruct-v1.0
  - Qwen/Qwen2.5-7B-Instruct
datasets:
  - Rahimiqbal/ArabRLVR-1K
  - IFM/Arabic-gsm8k_verified
  - khalidalt/arMath
  - OALL/Arabic_EXAMS
tags:
  - leaderboard
  - arabic
  - rlvr
  - grpo
  - reasoning
  - allam
  - saudi
short_description: 1,097-item Arabic & Saudi RLVR benchmark (12 LLMs)
---

# Sovereign Arabic RLVR Leaderboard

Open, deterministic, zero-leakage evaluation of sovereign GCC and global language models across **1,097 Arabic reasoning & Saudi statutory tasks**:

- **`ArabRLVR-Test` (`n = 160`)**: Unseen procedural tasks across 8 domains (Qudrat multi-step math, Number Theory, Combinatorics, Saudi ZATCA VAT/RETT/WHT, Saudi Labor Law Art. 84-85 + Islamic Inheritance *Mirath* + Zakat, Z3 Optimization, Eastern Abjad Orthography, and Arabic IFEval Constraints).
- **`IFM/Arabic-gsm8k_verified` (`n = 200`)**: Official verified Arabic GSM8K test split.
- **`khalidalt/arMath` (`n = 200`)**: 100% out-of-distribution Arabic math word problems.
- **`OALL/Arabic_EXAMS` (`n = 537`)**: Full official Open Arabic LLM Leaderboard school-exam test split (100% OOD).

All scoring uses exact symbolic/rational verification (`fractions.Fraction` + Z3 + deterministic constraint verifiers) — **zero LLM-as-a-Judge noise**.

- Code, Verifiers & Reproducible Pipeline: https://github.com/abdulrahimiqbal/arab-rlvr
- **#1 Open 7B–9B Model (`ALLaM-7B-ArabRLVR-v2`, `63.30%` Macro):** https://huggingface.co/Rahimiqbal/ALLaM-7B-ArabRLVR-v2
- Post-Trained Model (`ALLaM-7B-ArabRLVR-v1`): https://huggingface.co/Rahimiqbal/ALLaM-7B-ArabRLVR-v1
- Pure Online GRPO Adapter (`ALLaM-7B-Zero-GRPO`): https://huggingface.co/Rahimiqbal/ALLaM-7B-Zero-GRPO
- Verified Dataset (`ArabRLVR-1K`): https://huggingface.co/datasets/Rahimiqbal/ArabRLVR-1K
- RTL Visual Agent Benchmark (`arab-cua`): https://github.com/abdulrahimiqbal/arab-cua
