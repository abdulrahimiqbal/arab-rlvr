"""Stress tests for ArabRLVR-Gym procedural generator (800 episodes, zero leakage)."""

from __future__ import annotations

import json

from arab_rlvr.gym import (
    DOMAINS,
    generate_split,
    verify_episode,
    verify_ifeval_constraints,
)


def test_generate_800_episodes_all_domains_deterministic():
    train_eps = generate_split(per_domain=80, seed_offset=0)
    test_eps = generate_split(per_domain=20, seed_offset=900_000)
    assert len(train_eps) == 80 * len(DOMAINS) == 640
    assert len(test_eps) == 20 * len(DOMAINS) == 160

    # Strict disjoint prompt check (zero leakage between train and held-out test)
    train_prompts = {e.prompt for e in train_eps}
    test_prompts = {e.prompt for e in test_eps}
    assert len(train_prompts & test_prompts) == 0, "Train/test prompt collision detected!"

    # Determinism check
    test_eps_2 = generate_split(per_domain=20, seed_offset=900_000)
    assert [e.prompt for e in test_eps] == [e.prompt for e in test_eps_2]
    assert [e.expected for e in test_eps] == [e.expected for e in test_eps_2]


def test_exact_episodes_round_trip_verifier():
    eps = generate_split(per_domain=15, seed_offset=50_000)
    for ep in eps:
        if ep.verifier_type == "exact":
            ok = verify_episode(ep, f"خطوات الحل...\nFINAL_ANSWER: {ep.expected}")
            assert ok.passed, f"Failed round-trip on {ep.id}: {ok.feedback}"
            bad = verify_episode(ep, "FINAL_ANSWER: -99999999")
            assert not bad.passed


def test_ifeval_verifier_strictness():
    c = json.dumps(
        {
            "exact_bullets": 3,
            "required_words": ["الشمسية", "الطاقة"],
            "forbidden_words": ["البترول"],
            "exact_ending": "انتهى الملخص.",
        },
        ensure_ascii=False,
    )
    good = "- تسهم الطاقة الشمسية في الاستدامة.\n- تخفض الانبعاثات.\n- تدعم رؤية ٢٠٣٠.\nانتهى الملخص."
    assert verify_ifeval_constraints(good, c).passed

    bad_forbidden = good.replace("الاستدامة", "البترول")
    assert not verify_ifeval_constraints(bad_forbidden, c).passed

    bad_bullets = "- نقطة أولى الطاقة الشمسية.\n- نقطة ثانية.\nانتهى الملخص."
    assert not verify_ifeval_constraints(bad_bullets, c).passed

    bad_ending = good + " شكراً"
    assert not verify_ifeval_constraints(bad_ending, c).passed
