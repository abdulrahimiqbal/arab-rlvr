"""Mathematical proof test suite verifying ALL 20 ground truths via Python exact math, Z3, and Lean 4.36.0."""

from __future__ import annotations

import math
from fractions import Fraction

import z3

from arab_rlvr.tasks import TASKS
from arab_rlvr.verifiers import verify_exact_rational, verify_lean4_proof


def test_task_count_and_uniqueness():
    assert len(TASKS) == 26
    ids = [t.id for t in TASKS]
    assert len(set(ids)) == 26


def test_number_theory_ground_truths():
    by_id = {t.id: t for t in TASKS}

    # NT01: (7^2026 + 13^2026) mod 100
    nt01 = (pow(7, 2026, 100) + pow(13, 2026, 100)) % 100
    assert str(nt01) == by_id["NT01_mod100_power_sum"].expected

    # NT02: count 1 <= n <= 2026, gcd(n, 210) == 1 and n % 3 == 1
    nt02 = sum(1 for n in range(1, 2027) if math.gcd(n, 210) == 1 and n % 3 == 1)
    assert str(nt02) == by_id["NT02_coprime_mod3_count"].expected

    # NT03: smallest x > 0: x=5 mod 11, x=6 mod 13, x=5 mod 17
    nt03 = next(x for x in range(1, 11 * 13 * 17 + 1) if x % 11 == 5 and x % 13 == 6 and x % 17 == 5)
    assert str(nt03) == by_id["NT03_crt_system"].expected

    # NT04: v_5(C(2026, 1013))
    def v5(n: int) -> int:
        c = 0
        while n:
            n //= 5
            c += n
        return c

    nt04 = v5(2026) - 2 * v5(1013)
    assert str(nt04) == by_id["NT04_legendre_binom_v5"].expected


def test_combinatorics_ground_truths():
    by_id = {t.id: t for t in TASKS}

    # CB01: 8-char strings over 4 letters, no adj equal, first == last (= 4 * a_7 where a_k counts paths returning to start)
    # Chromatic recurrence on C_7 (since pos 8 == pos 1 and pos 7 != pos 8): (k-1)^7 + (k-1)*(-1)^7
    cb01 = (4 - 1) ** 7 + (4 - 1) * ((-1) ** 7)
    # Double-check via DP
    same, diff = 1, 0
    for _ in range(7):
        same, diff = diff, 3 * same + 2 * diff
    assert 4 * same == cb01
    assert str(cb01) == by_id["CB01_cycle_coloring_8"].expected

    # CB02: P(derangement of 7 | p(1) != 2)
    # Total permutations with p(1) != 2 is 6 * 6! = 4320.
    # Derangements of 7: !7 = 1854. Of those, by symmetry 1/6 map 1->2? WAIT!
    # CHECK! In a derangement of 7, p(1) is uniformly distributed among {2,3,4,5,6,7} -> 1/6 map 1->2, so 5/6 do NOT map 1->2!
    # Let's compute exact brute force over all 7! = 5040 permutations!
    import itertools

    cond = 0
    both = 0
    for perm in itertools.permutations(range(1, 8)):
        if perm[0] != 2:
            cond += 1
            if all(perm[i] != i + 1 for i in range(7)):
                both += 1
    cb02 = Fraction(both, cond)
    assert cb02 == Fraction(by_id["CB02_conditional_derangement"].expected), f"Expected {cb02}, got {by_id['CB02_conditional_derangement'].expected}"

    # CB03: x1+x2+x3+x4 = 25, 0 <= xi <= 9
    cb03 = sum(
        1
        for a in range(10)
        for b in range(10)
        for c in range(10)
        if 0 <= 25 - a - b - c <= 9
    )
    assert str(cb03) == by_id["CB03_bounded_stars_bars"].expected

    # CB04: 5R, 4B, 3G, draw 4 without replacement, P(>=1 of each color)
    total = math.comb(12, 4)
    good = (
        math.comb(5, 2) * math.comb(4, 1) * math.comb(3, 1)
        + math.comb(5, 1) * math.comb(4, 2) * math.comb(3, 1)
        + math.comb(5, 1) * math.comb(4, 1) * math.comb(3, 2)
    )
    cb04 = Fraction(good, total)
    assert cb04 == Fraction(by_id["CB04_urn_all_colors"].expected)


def test_optimization_and_z3_ground_truths():
    by_id = {t.id: t for t in TASKS}

    # OP01: Z3 exact ILP
    opt = z3.Optimize()
    x, y, z = z3.Ints("x y z")
    opt.add(x >= 0, y >= 0, z >= 0, 3 * x + 4 * y + 2 * z <= 41, 2 * x + 5 * y + z <= 38, x <= 8)
    obj = opt.maximize(17 * x + 23 * y + 11 * z)
    assert opt.check() == z3.sat
    assert str(opt.upper(obj)) == by_id["OP01_ilp_compute_alloc"].expected

    # OP02: B * (1 - 0.125) * 1.15 = 40250
    b_exact = Fraction(40250, 1) / (Fraction(7, 8) * Fraction(23, 20))
    assert b_exact.denominator == 1
    assert str(b_exact.numerator) == by_id["OP02_zatca_inverse_discount_vat"].expected

    # OP03: Shortest path Riyadh -> Hail -> NEOM
    edges = [
        ("Riyadh", "Dammam", 10), ("Riyadh", "Qassim", 7), ("Qassim", "Medina", 11),
        ("Qassim", "Hail", 6), ("Dammam", "Jubail", 4), ("Dammam", "Hail", 15),
        ("Jubail", "NEOM", 24), ("Hail", "NEOM", 21), ("Medina", "Tabuk", 9),
        ("Tabuk", "NEOM", 8), ("Hail", "Tabuk", 12),
    ]
    def shortest(src: str, dst: str) -> int:
        dist = {src: 0}
        for _ in range(len(edges)):
            for u, v, w in edges:
                if u in dist and dist[u] + w < dist.get(v, 10**9):
                    dist[v] = dist[u] + w
        return dist[dst]

    op03 = shortest("Riyadh", "Hail") + shortest("Hail", "NEOM")
    assert str(op03) == by_id["OP03_saudi_logistics_shortest_path"].expected

    # OP04: Z3 bin packing with conflicts
    sizes = [7, 6, 6, 5, 4, 4, 3, 3, 2]
    conflicts = [(0, 8), (1, 4), (2, 5)]
    for k in range(1, 10):
        s = z3.Solver()
        assign = [z3.Int(f"b_{i}") for i in range(9)]
        for i in range(9):
            s.add(assign[i] >= 0, assign[i] < k)
        for u, v in conflicts:
            s.add(assign[u] != assign[v])
        for bin_idx in range(k):
            s.add(z3.Sum([z3.If(assign[i] == bin_idx, sizes[i], 0) for i in range(9)]) <= 10)
        if s.check() == z3.sat:
            min_bins = k
            break
    assert str(min_bins) == by_id["OP04_gpu_bin_packing_conflict"].expected


def test_formal_logic_ground_truths():
    by_id = {t.id: t for t in TASKS}

    # FL01
    fl01 = sum(1 for k in range(1, 501) if (k * k + 3 * k + 2) % 24 == 0)
    assert str(fl01) == by_id["FL01_divisible_by_24_count"].expected

    # FL02: Nim {1,3,4} losing positions in 1..100
    win = [False] * 101
    for n in range(1, 101):
        win[n] = any(n >= m and not win[n - m] for m in (1, 3, 4))
    fl02 = sum(1 for n in range(1, 101) if not win[n])
    assert str(fl02) == by_id["FL02_nim_subtraction_losing"].expected

    # FL03: a_0=2, a_1=5, a_n = 3*a_{n-1} - 2*a_{n-2} + 1 -> a_20 mod 997
    a = [2, 5]
    for _ in range(2, 21):
        a.append(3 * a[-1] - 2 * a[-2] + 1)
    assert str(a[20] % 997) == by_id["FL03_recurrence_mod997"].expected

    # FL04: Z3 SMT unique puzzle
    s = z3.Solver()
    comp, mod, guard, os_id = z3.Ints("comp mod guard os_id")
    s.add(z3.Distinct(comp, mod, guard, os_id))
    for v in (comp, mod, guard, os_id):
        s.add(v >= 1, v <= 4)
    s.add(mod == guard + 2)
    s.add(os_id % 2 == 1)
    s.add(comp != 1)
    assert s.check() == z3.sat
    m = s.model()
    ans = m[mod].as_long() + m[os_id].as_long()
    # Verify uniqueness
    s.add(mod + os_id != ans)
    assert s.check() == z3.unsat
    assert str(ans) == by_id["FL04_smt_assignment_puzzle"].expected


def test_all_4_lean4_reference_proofs_compile_in_kernel():
    lean_tasks = [t for t in TASKS if t.verifier_type == "lean4"]
    assert len(lean_tasks) == 4
    for t in lean_tasks:
        res = verify_lean4_proof(
            f"```lean\n{t.lean_ref_proof}\n```",
            header_code=t.lean_header,
            required_signature=t.expected,
        )
        assert res.passed, f"{t.id} reference proof failed Lean 4.36.0 kernel: {res.feedback}"
        # Also verify sorry cheat is rejected!
        cheat = verify_lean4_proof(
            f"```lean\n{t.expected} := by sorry\n```",
            header_code=t.lean_header,
            required_signature=t.expected,
        )
        assert not cheat.passed


def test_sovereign_saudi_and_arabic_ground_truths():
    by_id = {t.id: t for t in TASKS}

    # SR01: Mirath Awl (Umm al-Furukh: 1/4 + 2/3 + 1/3 + 1/6 = 17/12 -> one full sister = 4/17)
    sr01 = Fraction(4, 17) * 510_000
    assert sr01.denominator == 1 and str(sr01.numerator) == by_id["SR01_mirath_awl_umm_al_furukh"].expected

    # SR02: Debt first (720k-120k=600k), bequest capped at 1/3 (200k -> 400k), Wife 1/8, 1 son + 2 daughters (4 shares of 7/8)
    net_after_debt = Fraction(720_000 - 120_000)
    capped_bequest = min(Fraction(250_000), net_after_debt * Fraction(1, 3))
    distributable = net_after_debt - capped_bequest
    daughter_share = distributable * Fraction(7, 8) * Fraction(1, 4)
    assert daughter_share.denominator == 1 and str(daughter_share.numerator) == by_id["SR02_mirath_debt_wasiyyah_cap"].expected

    # SR03: Saudi Labor Law Art 84 (5*0.5 + 2.5*1.0 = 5 months) * Art 85 resignation (5..10 yrs => 2/3)
    full_eosb = (Fraction(5) * Fraction(1, 2) + Fraction(5, 2) * 1) * 18_000
    resign_eosb = full_eosb * Fraction(2, 3)
    assert resign_eosb.denominator == 1 and str(resign_eosb.numerator) == by_id["SR03_saudi_labor_art84_85_eosb"].expected

    # SR04: Saudi RETT 5% above 1M SAR citizen first-home cap + 15% VAT on 2.5% brokerage
    rett = Fraction(5, 100) * (1_640_000 - 1_000_000)
    broker_vat = Fraction(15, 100) * (Fraction(25, 1000) * 1_640_000)
    total_tax = rett + broker_vat
    assert total_tax.denominator == 1 and str(total_tax.numerator) == by_id["SR04_saudi_rett_first_home_vat"].expected

    # SR05: Eastern Arabic Abjad sum of الرياض + الدمام + تبوك
    abjad = {
        "ا": 1, "ب": 2, "ج": 3, "د": 4, "ه": 5, "و": 6, "ز": 7, "ح": 8, "ط": 9,
        "ي": 10, "ك": 20, "ل": 30, "م": 40, "ن": 50, "س": 60, "ع": 70, "ف": 80, "ص": 90,
        "ق": 100, "ر": 200, "ش": 300, "ت": 400, "ث": 500, "خ": 600, "ذ": 700, "ض": 800, "ظ": 900, "غ": 1000,
    }
    sr05 = sum(abjad[ch] for word in ("الرياض", "الدمام", "تبوك") for ch in word)
    assert str(sr05) == by_id["SR05_arabic_eastern_abjad_sum"].expected

    # SR06: 2.5% on net cash+trade (120k+80k-24k=176k) + 5% on artificially irrigated dates (4000*15=60k)
    zakat_trade = Fraction(1, 40) * (120_000 + 80_000 - 24_000)
    zakat_dates = Fraction(1, 20) * (4_000 * 15)
    sr06 = zakat_trade + zakat_dates
    assert sr06.denominator == 1 and str(sr06.numerator) == by_id["SR06_zakat_mixed_trade_dates"].expected


def test_exact_verifier_parses_arabic_digits():
    res = verify_exact_rational("الناتج النهائي: ٤٠٠٠٠", "40000")
    assert res.passed
    res2 = verify_exact_rational("**FINAL_ANSWER:** $\\dfrac{103}{288}$", "103/288")
    assert res2.passed


def test_lean_verifier_blocks_header_tampering():
    by_id = {t.id: t for t in TASKS}
    t = by_id["LN01_odd_sum_square"]
    tampered = (
        "```lean\n"
        "def oddSum (n : Nat) : Nat := n * n\n"
        "theorem oddSum_eq_sq (n : Nat) : oddSum n = n * n := by rfl\n"
        "```"
    )
    res = verify_lean4_proof(tampered, header_code=t.lean_header, required_signature=t.expected)
    assert not res.passed and "modified helper definition" in res.feedback
