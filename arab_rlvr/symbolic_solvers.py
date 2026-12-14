"""Deterministic, 100% exact native-Arabic step-by-step derivation builders for Sovereign Saudi & Orthography domains.

Used as a verifier-guaranteed trace generator for domains where API preview models either
trigger false-positive output guardrails (Saudi Labor Law Art. 84/85, Islamic Inheritance, Zakat)
or suffer English-CoT Arabic spelling corruption (Eastern Abjad / letter counting).
Every generated trace is still verified independently through `verify_episode(ep, trace)`.
"""

from __future__ import annotations

import random
from fractions import Fraction

from arab_rlvr.gym import (
    ABJAD_VALUES,
    CLEAN_SAUDI_WORDS,
    Episode,
    _fmt_num,
    verify_episode,
)


def solve_saudi_labor_mirath_zakat_exact(ep: Episode) -> str:
    """Re-derive the exact step-by-step native Arabic trace for a `saudi_labor_mirath_zakat` episode."""
    rng = random.Random(ep.seed)
    ar_dig = rng.random() < 0.45
    variant = rng.randrange(3)

    if variant == 0:
        salary = rng.randint(5, 25) * 1200
        years = rng.randint(2, 12)
        half_yr = rng.choice((0, 6))
        total_yrs = Fraction(years) + Fraction(half_yr, 12)
        resigned = rng.choice((True, False))

        first5 = min(total_yrs, Fraction(5))
        after5 = max(total_yrs - Fraction(5), Fraction(0))
        part1 = first5 * Fraction(1, 2) * salary
        part2 = after5 * salary
        full_eosb = part1 + part2

        if not resigned:
            mult = Fraction(1, 1)
            mult_desc = "انتهاء العقد من قِبل صاحب العمل (المادة ٨٤) ← يستحق الموظف المكافأة كاملة (١٠٠٪)"
        else:
            if total_yrs < 2:
                mult = Fraction(0)
                mult_desc = "استقالة بمدة أقل من سنتين ← لا يستحق مكافأة (٠)"
            elif total_yrs < 5:
                mult = Fraction(1, 3)
                mult_desc = "استقالة طوعية بمدة بين سنتين وأقل من ٥ سنوات (المادة ٨٥) ← يستحق ثلث المكافأة (1/3)"
            elif total_yrs < 10:
                mult = Fraction(2, 3)
                mult_desc = "استقالة طوعية بمدة بين ٥ وأقل من ١٠ سنوات (المادة ٨٥) ← يستحق ثلثي المكافأة (2/3)"
            else:
                mult = Fraction(1, 1)
                mult_desc = "استقالة طوعية بمدة ١٠ سنوات فأكثر (المادة ٨٥) ← يستحق كامل المكافأة (1)"

        award = int(full_eosb * mult)
        yrs_str = f"{years}.5" if half_yr else f"{years}"
        trace = (
            f"نحسب مكافأة نهاية الخدمة وفق المادتين ٨٤ و٨٥ من نظام العمل السعودي خطوة بخطوة:\n"
            f"١) الأجر الشهري الأخير = {salary} ريال، ومدة الخدمة المتصلة = {yrs_str} سنة.\n"
            f"٢) حساب المكافأة الكاملة (المادة ٨٤):\n"
            f"   - عن السنوات الخمس الأولى ({float(first5):g} سنوات × نصف أجر شهر): {float(first5):g} × 0.5 × {salary} = {int(part1)} ريال.\n"
            f"   - عن السنوات بعد الخامسة ({float(after5):g} سنوات × أجر شهر كامل): {float(after5):g} × {salary} = {int(part2)} ريال.\n"
            f"   - مجموع المكافأة الكاملة = {int(part1)} + {int(part2)} = {int(full_eosb)} ريال.\n"
            f"٣) تطبيق معامل الاستحقاق: {mult_desc}.\n"
            f"٤) المكافأة المستحقة = {int(full_eosb)} × ({mult}) = {award} ريال.\n"
            f"FINAL_ANSWER: {award}"
        )
    elif variant == 1:
        sons = rng.randint(1, 3)
        daughters = rng.randint(1, 3)
        parts = 2 * sons + daughters
        unit = rng.randint(5, 30) * 100
        distributable = 8 * parts * unit
        if distributable % 2 != 0:
            distributable *= 2
        net_after_debt = (distributable * 3) // 2
        cap = net_after_debt // 3
        exceed_cap = rng.choice((True, False))
        if exceed_cap:
            bequest_written = cap + rng.randint(2, 10) * 5000
            actual_bequest = cap
            cap_note = f"بما أن الوصية المكتوبة ({bequest_written}) تتجاوز الثلث ({cap}) ولم يُجزها الورثة، تُقيّد بالحد النظامي = {actual_bequest} ريال."
        else:
            _ = (cap // 2 // 100) * 100
            net_after_debt = (rng.randint(10, 40) * 8 * parts * 100)
            bequest_written = (net_after_debt // 6 // (8 * parts)) * (8 * parts)
            actual_bequest = bequest_written
            distributable = net_after_debt - actual_bequest
            cap = net_after_debt // 3
            cap_note = f"بما أن الوصية ({bequest_written}) لا تتجاوز سقف الثلث ({cap})، تُنفذ كاملة = {actual_bequest} ريال."

        debt = rng.randint(3, 20) * 10_000
        gross = net_after_debt + debt
        wife_share = distributable // 8
        rem_for_children = distributable - wife_share
        daughter_share = rem_for_children // parts
        trace = (
            f"نحل مسألة توزيع التركة بالترتيب النظامي والشرعي:\n"
            f"١) خصم الديون أولاً: صافي التركة بعد الديون = {gross} − {debt} = {net_after_debt} ريال.\n"
            f"٢) تطبيق سقف الوصية (ثلث الصافي): {cap_note}\n"
            f"٣) التركة القابلة للتوزيع على الورثة = {net_after_debt} − {actual_bequest} = {distributable} ريال.\n"
            f"٤) نصيب الزوجة (الثُمن ١/٨ لوجود الفرع الوارث) = {distributable} ÷ 8 = {wife_share} ريال.\n"
            f"٥) الباقي للأبناء والبنات = {distributable} − {wife_share} = {rem_for_children} ريال.\n"
            f"٦) عدد الأسهم (للذكر سهمان وللأنثى سهم) = (2 × {sons}) + {daughters} = {parts} سهماً.\n"
            f"٧) نصيب البنت الواحدة = {rem_for_children} ÷ {parts} = {daughter_share} ريال.\n"
            f"FINAL_ANSWER: {daughter_share}"
        )
    else:
        cash = rng.randint(10, 60) * 4000
        inv = rng.randint(5, 40) * 4000
        debt = rng.randint(2, 15) * 4000
        kg = rng.randint(10, 60) * 100
        price_kg = rng.choice((10, 12, 15, 20))
        mechanized = rng.choice((True, False))
        net_trade = cash + inv - debt
        z_trade = net_trade // 40
        crop_val = kg * price_kg
        if mechanized:
            z_crop = crop_val // 20
            rate_txt = "٥٪ (نصف العُشر لأنها تُسقى بالآلات وبكلفة)"
        else:
            z_crop = crop_val // 10
            rate_txt = "١٠٪ (العُشر لأنها تُسقى بماء المطر دون كلفة)"
        tot = z_trade + z_crop
        trace = (
            f"نحسب إجمالي الزكاة الواجبة لكل وعاء على حدة:\n"
            f"١) وعاء زكاة النقد وعروض التجارة = {cash} + {inv} − {debt} = {net_trade} ريال.\n"
            f"٢) زكاة النقد والتجارة (٢٫٥٪ = 1/40) = {net_trade} ÷ 40 = {z_trade} ريال.\n"
            f"٣) قيمة محصول التمر = {kg} × {price_kg} = {crop_val} ريال.\n"
            f"٤) زكاة محصول التمر بنسبة {rate_txt} = {z_crop} ريال.\n"
            f"٥) إجمالي الزكاة الواجبة = {z_trade} + {z_crop} = {tot} ريال.\n"
            f"FINAL_ANSWER: {tot}"
        )

    assert verify_episode(ep, trace).passed, f"Symbolic solver mismatch on {ep.id}"
    return trace


def solve_arabic_orthography_exact(ep: Episode) -> str:
    """Re-derive the exact native Arabic letter-by-letter trace for an `arabic_orthography_abjad` episode."""
    rng = random.Random(ep.seed)
    variant = rng.randrange(2)
    is_test = ep.seed >= 900_000
    pool = CLEAN_SAUDI_WORDS[14:] if is_test else CLEAN_SAUDI_WORDS[:16]

    if variant == 0:
        w1, w2 = rng.sample(pool, 2)
        parts1 = [f"{ch}({ABJAD_VALUES[ch]})" for ch in w1]
        s1 = sum(ABJAD_VALUES[ch] for ch in w1)
        parts2 = [f"{ch}({ABJAD_VALUES[ch]})" for ch in w2]
        s2 = sum(ABJAD_VALUES[ch] for ch in w2)
        tot = s1 + s2
        trace = (
            f"نهجّئ كل كلمة حرفاً بحرف بالعربية ونحسب قيمتها بحساب الجُمَّل المشرقي:\n"
            f"١) كلمة «{w1}» ({len(w1)} حروف): " + " + ".join(parts1) + f" = {s1}.\n"
            f"٢) كلمة «{w2}» ({len(w2)} حروف): " + " + ".join(parts2) + f" = {s2}.\n"
            f"٣) المجموع الدقيق = {s1} + {s2} = {tot}.\n"
            f"FINAL_ANSWER: {tot}"
        )
    else:
        words = rng.sample(pool, 3)
        target_letter = rng.choice(("ا", "ل", "ر", "م", "ن", "ب"))
        lines = ["نهجّئ كل كلمة حرفاً بحرف بالعربية:"]
        tot_len = 0
        tot_hits = 0
        for idx, w in enumerate(words, 1):
            spelled = " - ".join(list(w))
            hits = w.count(target_letter)
            tot_len += len(w)
            tot_hits += hits
            lines.append(f"{idx}) «{w}»: [{spelled}] ← عدد الحروف = {len(w)}، وتكرار حرف «{target_letter}» = {hits}.")
        ans = tot_len + 10 * tot_hits
        lines.append(f"٤) مجموع الحروف الكلي = {tot_len}، ومجموع تكرار حرف «{target_letter}» = {tot_hits}.")
        lines.append(f"٥) القيمة المطلوبة = {tot_len} + (10 × {tot_hits}) = {tot_len} + {10 * tot_hits} = {ans}.")
        lines.append(f"FINAL_ANSWER: {ans}")
        trace = "\n".join(lines)

    assert verify_episode(ep, trace).passed, f"Orthography solver mismatch on {ep.id}"
    return trace
