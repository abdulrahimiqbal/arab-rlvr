"""20 freshly constructed, zero-contamination paired EN/AR verifiable reasoning tasks.

16 Exact/Z3 mathematical & optimization tasks + 4 real Lean 4.36.0 kernel-verified proofs.
Every single ground truth is computed & cross-checked programmatically in `tests/test_verifiers.py`.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class BilingualTask:
    id: str
    domain: str
    verifier_type: str  # "exact" | "lean4"
    expected: str       # exact integer/Fraction string OR required Lean 4 theorem signature
    prompt_en: str
    prompt_ar: str
    lean_header: str = ""
    lean_ref_proof: str = ""


TASKS: list[BilingualTask] = [
    # =========================================================================
    # 1. NUMBER THEORY & MODULAR ARITHMETIC (4 tasks)
    # =========================================================================
    BilingualTask(
        id="NT01_mod100_power_sum",
        domain="number_theory",
        verifier_type="exact",
        expected="58",
        prompt_en=(
            "Compute the exact remainder when 7^2026 + 13^2026 is divided by 100. "
            "Show your steps concisely and end with `FINAL_ANSWER: <integer>`."
        ),
        prompt_ar=(
            "احسب باقي القسمة الدقيق للعدد (٧^٢٠٢٦ + ١٣^٢٠٢٦) عند قسمته على ١٠٠. "
            "وضّح خطوات الحل بإيجاز ثم اختم السطر الأخير بـ `FINAL_ANSWER: <integer>`."
        ),
    ),
    BilingualTask(
        id="NT02_coprime_mod3_count",
        domain="number_theory",
        verifier_type="exact",
        expected="231",
        prompt_en=(
            "How many positive integers n <= 2026 satisfy BOTH gcd(n, 210) = 1 and n ≡ 1 (mod 3)? "
            "End with `FINAL_ANSWER: <integer>`."
        ),
        prompt_ar=(
            "كم عدداً صحيحاً موجباً ن ≤ ٢٠٢٦ يحقق الشرطين معاً: القاسم المشترك الأكبر ق.م.أ(ن، ٢١٠) = ١ و ن ≡ ١ (بترديد ٣)؟ "
            "اختم السطر الأخير بـ `FINAL_ANSWER: <integer>`."
        ),
    ),
    BilingualTask(
        id="NT03_crt_system",
        domain="number_theory",
        verifier_type="exact",
        expected="1501",
        prompt_en=(
            "Find the smallest positive integer x that simultaneously satisfies: "
            "x ≡ 5 (mod 11), x ≡ 6 (mod 13), and x ≡ 5 (mod 17). "
            "End with `FINAL_ANSWER: <integer>`."
        ),
        prompt_ar=(
            "أوجد أصغر عدد صحيح موجب س يحقق نظام التطابقات التالي في آنٍ واحد: "
            "س ≡ ٥ (بترديد ١١)، س ≡ ٦ (بترديد ١٣)، س ≡ ٥ (بترديد ١٧). "
            "اختم السطر الأخير بـ `FINAL_ANSWER: <integer>`."
        ),
    ),
    BilingualTask(
        id="NT04_legendre_binom_v5",
        domain="number_theory",
        verifier_type="exact",
        expected="3",
        prompt_en=(
            "Find the exact exponent of 5 in the prime factorization of the binomial coefficient C(2026, 1013) = 2026! / (1013! * 1013!). "
            "End with `FINAL_ANSWER: <integer>`."
        ),
        prompt_ar=(
            "أوجد الأس الدقيق للعدد الأولي ٥ في التحليل الأولي لمعامل التوافيق ق(٢٠٢٦، ١٠١٣) = ٢٠٢٦! / (١٠١٣! × ١٠١٣!). "
            "اختم السطر الأخير بـ `FINAL_ANSWER: <integer>`."
        ),
    ),

    # =========================================================================
    # 2. COMBINATORICS & EXACT RATIONAL PROBABILITY (4 tasks)
    # =========================================================================
    BilingualTask(
        id="CB01_cycle_coloring_8",
        domain="combinatorics",
        verifier_type="exact",
        expected="2184",
        prompt_en=(
            "How many 8-letter strings over the 4-letter alphabet {A, B, C, D} have NO two adjacent identical letters "
            "AND have the exact same first and last letter? End with `FINAL_ANSWER: <integer>`."
        ),
        prompt_ar=(
            "كم سلسلة مكونة من ٨ أحرف مأخوذة من الأبجدية الرباعية {أ، ب، ج، د} بحيث لا يتجاور فيها حرفان متطابقان أبداً، "
            "ويكون الحرف الأول والأخير فيها متطابقين؟ اختم بـ `FINAL_ANSWER: <integer>`."
        ),
    ),
    BilingualTask(
        id="CB02_conditional_derangement",
        domain="combinatorics",
        verifier_type="exact",
        expected="103/288",
        prompt_en=(
            "A permutation of {1, 2, 3, 4, 5, 6, 7} is chosen uniformly at random. "
            "Given that 1 is NOT mapped to 2, what is the exact probability (as a reduced fraction p/q) "
            "that the permutation has NO fixed points (is a derangement)? End with `FINAL_ANSWER: p/q`."
        ),
        prompt_ar=(
            "اختير تبديل عشوائي للمجموعة {١، ٢، ٣، ٤، ٥، ٦، ٧} باحتمال متساوٍ. "
            "علماً بأن العنصر ١ لا يُنقل إلى ٢، ما الاحتمال الشرطي الدقيق (على صورة كسر مبسط بسط/مقام) "
            "بأن يكون التبديل خالياً تماماً من أي نقطة ثابتة (تبديل مشوّش/derangement)؟ اختم بـ `FINAL_ANSWER: p/q`."
        ),
    ),
    BilingualTask(
        id="CB03_bounded_stars_bars",
        domain="combinatorics",
        verifier_type="exact",
        expected="348",
        prompt_en=(
            "Find the number of integer solutions to x1 + x2 + x3 + x4 = 25 such that 0 <= xi <= 9 for every i in {1, 2, 3, 4}. "
            "End with `FINAL_ANSWER: <integer>`."
        ),
        prompt_ar=(
            "أوجد عدد الحلول الصحيحة للمعادلة س١ + س٢ + س٣ + س٤ = ٢٥ بحيث يتحقق الشرط ٠ ≤ س_ي ≤ ٩ لكل ي ∈ {١، ٢، ٣، ٤}. "
            "اختم بـ `FINAL_ANSWER: <integer>`."
        ),
    ),
    BilingualTask(
        id="CB04_urn_all_colors",
        domain="combinatorics",
        verifier_type="exact",
        expected="6/11",
        prompt_en=(
            "An urn contains 5 red, 4 blue, and 3 green balls. Four balls are drawn without replacement. "
            "Compute the exact probability (reduced fraction p/q) that at least one ball of each of the 3 colors is drawn. "
            "End with `FINAL_ANSWER: p/q`."
        ),
        prompt_ar=(
            "يحتوي صندوق على ٥ كرات حمراء و٤ زرقاء و٣ خضراء. سُحبت ٤ كرات عشوائياً دون إرجاع. "
            "احسب الاحتمال الدقيق (على صورة كسر مبسط بسط/مقام) لظهور كرة واحدة على الأقل من كل لون من الألوان الثلاثة. "
            "اختم بـ `FINAL_ANSWER: p/q`."
        ),
    ),

    # =========================================================================
    # 3. SAUDI INDUSTRIAL / FINANCIAL OPTIMIZATION (Z3-VERIFIED, 4 tasks)
    # =========================================================================
    BilingualTask(
        id="OP01_ilp_compute_alloc",
        domain="optimization",
        verifier_type="exact",
        expected="233",
        prompt_en=(
            "Maximize 17x + 23y + 11z over non-negative integers x, y, z >= 0 subject to: "
            "3x + 4y + 2z <= 41, 2x + 5y + z <= 38, and x <= 8. "
            "Return the exact maximum objective value. End with `FINAL_ANSWER: <integer>`."
        ),
        prompt_ar=(
            "أوجد القيمة العظمى الدقيقة لدالة الهدف (١٧س + ٢٣ص + ١١ع) للأعداد الصحيحة غير السالبة س، ص، ع ≥ ٠ "
            "وفق القيود: ٣س + ٤ص + ٢ع ≤ ٤١، و٢س + ٥ص + ع ≤ ٣٨، وس ≤ ٨. "
            "اختم بـ `FINAL_ANSWER: <integer>`."
        ),
    ),
    BilingualTask(
        id="OP02_zatca_inverse_discount_vat",
        domain="optimization",
        verifier_type="exact",
        expected="40000",
        prompt_en=(
            "A Saudi contractor submits a base bid B (in SAR). First, a 12.5% early-settlement discount is applied to B, "
            "and then 15% ZATCA VAT is added to the discounted amount, yielding a final invoice of exactly 40,250 SAR. "
            "Find the exact base bid B. End with `FINAL_ANSWER: <integer>`."
        ),
        prompt_ar=(
            "قدّم مقاول سعودي عرضاً أساسياً بقيمة ب ريال سعودي. طُبّق أولاً خصم سداد مبكر بنسبة ١٢٫٥٪ على ب، "
            "ثم أُضيفت ضريبة القيمة المضافة (هيئة الزكاة والضريبة) بنسبة ١٥٪ على الصافي بعد الخصم، ليصبح إجمالي الفاتورة النهائية ٤٠٬٢٥٠ ريالاً بالضبط. "
            "أوجد قيمة العرض الأساسي ب بدقة. اختم بـ `FINAL_ANSWER: <integer>`."
        ),
    ),
    BilingualTask(
        id="OP03_saudi_logistics_shortest_path",
        domain="optimization",
        verifier_type="exact",
        expected="33",
        prompt_en=(
            "A directed logistics network has edges with costs: "
            "Riyadh->Dammam (10), Riyadh->Qassim (7), Qassim->Medina (11), Qassim->Hail (6), "
            "Dammam->Jubail (4), Dammam->Hail (15), Jubail->NEOM (24), Hail->NEOM (21), "
            "Medina->Tabuk (9), Tabuk->NEOM (8), Hail->Tabuk (12). "
            "Find the exact minimum total cost from Riyadh to NEOM that MUST pass through Hail (you may NOT skip Hail). "
            "End with `FINAL_ANSWER: <integer>`."
        ),
        prompt_ar=(
            "شبكة إمداد موجهة في المملكة تحتوي على المسارات والتكاليف التالية: "
            "من الرياض إلى الدمام (١٠)، من الرياض إلى القصيم (٧)، من القصيم إلى المدينة (١١)، من القصيم إلى حائل (٦)، "
            "من الدمام إلى الجبيل (٤)، من الدمام إلى حائل (١٥)، من الجبيل إلى نيوم (٢٤)، من حائل إلى نيوم (٢١)، "
            "من المدينة إلى تبوك (٩)، من تبوك إلى نيوم (٨)، من حائل إلى تبوك (١٢). "
            "أوجد أقل تكلفة كلية دقيقة للوصول من الرياض إلى نيوم بشرط إلزامي أن يمر المسار بمدينة حائل. "
            "اختم بـ `FINAL_ANSWER: <integer>`."
        ),
    ),
    BilingualTask(
        id="OP04_gpu_bin_packing_conflict",
        domain="optimization",
        verifier_type="exact",
        expected="4",
        prompt_en=(
            "Nine AI workloads have GPU memory sizes [7, 6, 6, 5, 4, 4, 3, 3, 2] GB and must be placed on identical 10 GB servers. "
            "Additionally, Workload 1 (size 7) and Workload 9 (size 2) have a strict security isolation rule and CANNOT share a server; "
            "likewise Workload 2 (size 6) and Workload 5 (size 4) CANNOT share a server, and Workload 3 (size 6) and Workload 6 (size 4) CANNOT share a server. "
            "What is the exact minimum number of 10 GB servers required? End with `FINAL_ANSWER: <integer>`."
        ),
        prompt_ar=(
            "لدينا ٩ مهام ذكاء اصطناعي بأحجام ذاكرة [٧، ٦، ٦، ٥، ٤، ٤، ٣، ٣، ٢] جيجابايت يجب توزيعها على خوادم متطابقة سعة كل خادم ١٠ جيجابايت. "
            "توجد قيود عزل أمني صارمة: المهمة ١ (حجم ٧) والمهمة ٩ (حجم ٢) لا يمكن وضعهما في نفس الخادم، "
            "وكذلك المهمة ٢ (حجم ٦) والمهمة ٥ (حجم ٤) لا تجتمعان، والمهمة ٣ (حجم ٦) والمهمة ٦ (حجم ٤) لا تجتمعان. "
            "ما أقل عدد دقيق من الخوادم (سعة ١٠ جيجابايت) مطلوب لتشغيل جميع المهام؟ اختم بـ `FINAL_ANSWER: <integer>`."
        ),
    ),

    # =========================================================================
    # 4. FORMAL LOGIC, INVARIANTS & RECURRENCES (4 tasks)
    # =========================================================================
    BilingualTask(
        id="FL01_divisible_by_24_count",
        domain="formal_logic",
        verifier_type="exact",
        expected="82",
        prompt_en=(
            "How many integers k in {1, 2, ..., 500} have the property that k^2 + 3k + 2 is divisible by 24? "
            "End with `FINAL_ANSWER: <integer>`."
        ),
        prompt_ar=(
            "كم عدداً صحيحاً ك في المجموعة {١، ٢، ...، ٥٠٠} يحقق أن المقدار (ك^٢ + ٣ك + ٢) يقبل القسمة على ٢٤ دون باقٍ؟ "
            "اختم بـ `FINAL_ANSWER: <integer>`."
        ),
    ),
    BilingualTask(
        id="FL02_nim_subtraction_losing",
        domain="formal_logic",
        verifier_type="exact",
        expected="29",
        prompt_en=(
            "Two players play a game starting with N stones. On each turn, a player removes 1, 3, or 4 stones. "
            "The player who takes the last stone wins. Assuming optimal play, how many starting values N in {1, 2, ..., 100} "
            "are LOSING positions for the first player? End with `FINAL_ANSWER: <integer>`."
        ),
        prompt_ar=(
            "يلعب لاعبان لعبة تبدأ بـ ن حجراً. في كل دور يسحب اللاعب ١ أو ٣ أو ٤ أحجار، ويفوز من يسحب آخر حجر. "
            "بافتراض اللعب الأمثل من الطرفين، كم قيمة ابتدائية لـ ن في {١، ٢، ...، ١٠٠} تُعد موضع خسارة للاعب الأول؟ "
            "اختم بـ `FINAL_ANSWER: <integer>`."
        ),
    ),
    BilingualTask(
        id="FL03_recurrence_mod997",
        domain="formal_logic",
        verifier_type="exact",
        expected="900",
        prompt_en=(
            "A sequence is defined by a_0 = 2, a_1 = 5, and a_n = 3*a_{n-1} - 2*a_{n-2} + 1 for all n >= 2. "
            "Compute the exact remainder of a_20 when divided by 997. End with `FINAL_ANSWER: <integer>`."
        ),
        prompt_ar=(
            "متتالية معرّفة بالحدين أ_٠ = ٢ و أ_١ = ٥ وبالعلاقة التكرارية أ_ن = ٣أ_(ن-١) − ٢أ_(ن-٢) + ١ لكل ن ≥ ٢. "
            "احسب باقي قسمة أ_٢٠ على ٩٩٧ بدقة. اختم بـ `FINAL_ANSWER: <integer>`."
        ),
    ),
    BilingualTask(
        id="FL04_smt_assignment_puzzle",
        domain="formal_logic",
        verifier_type="exact",
        expected="5",
        prompt_en=(
            "Four engineers are assigned distinct badge IDs {1, 2, 3, 4} and distinct roles {Compute, Models, Guardian, OS}. "
            "Constraints: (1) The Models badge ID is strictly greater than the Guardian badge ID by exactly 2. "
            "(2) The OS badge ID is odd. "
            "(3) The Compute badge ID is NOT equal to 1. "
            "Find the exact sum of the Models badge ID and the OS badge ID. End with `FINAL_ANSWER: <integer>`."
        ),
        prompt_ar=(
            "وُزّعت أربعة أرقام بطاقات مختلفة {١، ٢، ٣، ٤} على أربعة أدوار مختلفة {الحوسبة، النماذج، الحماية، نظام_التشغيل}. "
            "القيود: (١) رقم بطاقة النماذج أكبر تماماً من رقم بطاقة الحماية بمقدار ٢ بالضبط. "
            "(٢) رقم بطاقة نظام_التشغيل عدد فردي. "
            "(٣) رقم بطاقة الحوسبة لا يساوي ١. "
            "أوجد المجموع الدقيق لرقمي بطاقتي (النماذج + نظام_التشغيل). اختم بـ `FINAL_ANSWER: <integer>`."
        ),
    ),

    # =========================================================================
    # 5. REAL LEAN 4.36.0 KERNEL-VERIFIED FORMAL PROOFS (4 tasks)
    # =========================================================================
    BilingualTask(
        id="LN01_odd_sum_square",
        domain="lean4_formal",
        verifier_type="lean4",
        expected="theorem oddSum_eq_sq (n : Nat) : oddSum n = n * n",
        lean_header=(
            "def oddSum : Nat → Nat\n"
            "  | 0 => 0\n"
            "  | n + 1 => oddSum n + (2 * n + 1)"
        ),
        lean_ref_proof=(
            "theorem oddSum_eq_sq (n : Nat) : oddSum n = n * n := by\n"
            "  induction n with\n"
            "  | zero => rfl\n"
            "  | succ k ih =>\n"
            "    simp [oddSum, ih]\n"
            "    have h1 : (k + 1) * (k + 1) = k * k + 2 * k + 1 := by\n"
            "      simp [Nat.add_mul, Nat.mul_add]; omega\n"
            "    omega"
        ),
        prompt_en=(
            "Write a complete, zero-sorry Lean 4 proof (core Lean 4 only, NO Mathlib imports) for the theorem below:\n"
            "```lean\n"
            "def oddSum : Nat → Nat\n"
            "  | 0 => 0\n"
            "  | n + 1 => oddSum n + (2 * n + 1)\n\n"
            "theorem oddSum_eq_sq (n : Nat) : oddSum n = n * n := by\n"
            "  sorry\n"
            "```\n"
            "Return ONLY a compilable ```lean code block containing the exact theorem signature and proof."
        ),
        prompt_ar=(
            "اكتب برهاناً كاملاً بلغة Lean 4 (باستخدام النواة الأساسية فقط دون استيراد Mathlib ودون استخدام sorry أو axiom) "
            "لإثبات أن مجموع أول ن عدداً فردياً يساوي ن² وفق التوقيع الدقيق التالي:\n"
            "```lean\n"
            "def oddSum : Nat → Nat\n"
            "  | 0 => 0\n"
            "  | n + 1 => oddSum n + (2 * n + 1)\n\n"
            "theorem oddSum_eq_sq (n : Nat) : oddSum n = n * n := by\n"
            "  sorry\n"
            "```\n"
            "أعد كتلة برمجية واحدة صالحة للتجميع ```lean تحتوي على التوقيع الدقيق والبرهان الكامل."
        ),
    ),
    BilingualTask(
        id="LN02_cube_sub_self_mod6",
        domain="lean4_formal",
        verifier_type="lean4",
        expected="theorem cube_sub_self_mod6 (n : Nat) : (n * n * n - n) % 6 = 0",
        lean_header="",
        lean_ref_proof=(
            "theorem cube_sub_self_mod6 (n : Nat) : (n * n * n - n) % 6 = 0 := by\n"
            "  induction n with\n"
            "  | zero => decide\n"
            "  | succ k ih =>\n"
            "    have hge : k ≤ k * k * k := by\n"
            "      cases k with\n"
            "      | zero => decide\n"
            "      | succ m =>\n"
            "        have h1 : 1 ≤ (m + 1) * (m + 1) := Nat.mul_pos (Nat.succ_pos m) (Nat.succ_pos m)\n"
            "        have h2 : (m + 1) * 1 ≤ (m + 1) * ((m + 1) * (m + 1)) := Nat.mul_le_mul_left (m + 1) h1\n"
            "        simpa [Nat.mul_assoc] using h2\n"
            "    have hexp : (k + 1) * (k + 1) * (k + 1) - (k + 1) = (k * k * k - k) + 3 * (k * (k + 1)) := by\n"
            "      have hmul : k * (k + 1) = k * k + k := by\n"
            "        rw [Nat.mul_add, Nat.mul_one]\n"
            "      have h3 : (k + 1) * (k + 1) * (k + 1) = k * k * k + 3 * (k * k) + 3 * k + 1 := by\n"
            "        simp only [Nat.add_mul, Nat.mul_add, Nat.mul_one, Nat.one_mul]; omega\n"
            "      have h4 : 3 * (k * (k + 1)) = 3 * (k * k) + 3 * k := by\n"
            "        rw [hmul, Nat.mul_add]\n"
            "      omega\n"
            "    have heven : (k * (k + 1)) % 2 = 0 := by\n"
            "      have hmod : k % 2 = 0 ∨ k % 2 = 1 := by omega\n"
            "      rcases hmod with h0 | h1\n"
            "      · simp [Nat.mul_mod, h0]\n"
            "      · simp [Nat.mul_mod, Nat.add_mod, h1]\n"
            "    rw [hexp]\n"
            "    omega"
        ),
        prompt_en=(
            "Write a complete, zero-sorry Lean 4 proof (core Lean 4 only, NO Mathlib imports) that n^3 - n is always divisible by 6:\n"
            "```lean\n"
            "theorem cube_sub_self_mod6 (n : Nat) : (n * n * n - n) % 6 = 0 := by\n"
            "  sorry\n"
            "```\n"
            "Return ONLY a compilable ```lean code block containing the exact theorem signature and proof."
        ),
        prompt_ar=(
            "اكتب برهاناً كاملاً بلغة Lean 4 (النواة الأساسية فقط دون Mathlib ودون sorry) "
            "لإثبات أن (ن³ − ن) يقبل القسمة دائماً على ٦ لكل عدد طبيعي ن وفق التوقيع الدقيق التالي:\n"
            "```lean\n"
            "theorem cube_sub_self_mod6 (n : Nat) : (n * n * n - n) % 6 = 0 := by\n"
            "  sorry\n"
            "```\n"
            "أعد كتلة برمجية واحدة صالحة للتجميع ```lean تحتوي على التوقيع الدقيق والبرهان الكامل."
        ),
    ),
    BilingualTask(
        id="LN03_fib_exp_bound",
        domain="lean4_formal",
        verifier_type="lean4",
        expected="theorem fib_le_pow2 (n : Nat) : fib n ≤ 2 ^ n",
        lean_header=(
            "def fib : Nat → Nat\n"
            "  | 0 => 0\n"
            "  | 1 => 1\n"
            "  | n + 2 => fib (n + 1) + fib n"
        ),
        lean_ref_proof=(
            "theorem fib_le_pow2 (n : Nat) : fib n ≤ 2 ^ n := by\n"
            "  match n with\n"
            "  | 0 => decide\n"
            "  | 1 => decide\n"
            "  | k + 2 =>\n"
            "    have h1 : fib (k + 1) ≤ 2 ^ (k + 1) := fib_le_pow2 (k + 1)\n"
            "    have h2 : fib k ≤ 2 ^ k := fib_le_pow2 k\n"
            "    have hpow : 2 ^ (k + 2) = 2 ^ (k + 1) + 2 ^ (k + 1) := by\n"
            "      rw [Nat.pow_succ]; omega\n"
            "    have hpow2 : 2 ^ k ≤ 2 ^ (k + 1) := by\n"
            "      rw [Nat.pow_succ]; omega\n"
            "    simp only [fib]\n"
            "    omega"
        ),
        prompt_en=(
            "Write a complete, zero-sorry Lean 4 proof (core Lean 4 only, NO Mathlib imports) that fib n <= 2^n for all n:\n"
            "```lean\n"
            "def fib : Nat → Nat\n"
            "  | 0 => 0\n"
            "  | 1 => 1\n"
            "  | n + 2 => fib (n + 1) + fib n\n\n"
            "theorem fib_le_pow2 (n : Nat) : fib n ≤ 2 ^ n := by\n"
            "  sorry\n"
            "```\n"
            "Return ONLY a compilable ```lean code block containing the exact theorem signature and proof."
        ),
        prompt_ar=(
            "اكتب برهاناً كاملاً بلغة Lean 4 (النواة الأساسية فقط دون Mathlib ودون sorry) "
            "لإثبات أن حد فيبوناتشي fib(ن) ≤ ٢^ن لكل عدد طبيعي ن وفق التوقيع الدقيق التالي:\n"
            "```lean\n"
            "def fib : Nat → Nat\n"
            "  | 0 => 0\n"
            "  | 1 => 1\n"
            "  | n + 2 => fib (n + 1) + fib n\n\n"
            "theorem fib_le_pow2 (n : Nat) : fib n ≤ 2 ^ n := by\n"
            "  sorry\n"
            "```\n"
            "أعد كتلة برمجية واحدة صالحة للتجميع ```lean تحتوي على التوقيع الدقيق والبرهان الكامل."
        ),
    ),
    BilingualTask(
        id="LN04_zatca_vat_policy_invariant",
        domain="lean4_formal",
        verifier_type="lean4",
        expected="theorem zatca_vat_monotone (a b : Nat) (h : a ≤ b) : (a * 115) / 100 ≤ (b * 115) / 100 ∧ a ≤ (a * 115) / 100",
        lean_header="",
        lean_ref_proof=(
            "theorem zatca_vat_monotone (a b : Nat) (h : a ≤ b) : (a * 115) / 100 ≤ (b * 115) / 100 ∧ a ≤ (a * 115) / 100 := by\n"
            "  constructor\n"
            "  · exact Nat.div_le_div_right (Nat.mul_le_mul_right 115 h)\n"
            "  · omega"
        ),
        prompt_en=(
            "Write a complete, zero-sorry Lean 4 proof (core Lean 4 only, NO Mathlib imports) for this Saudi ZATCA 15% integer VAT policy invariant:\n"
            "```lean\n"
            "theorem zatca_vat_monotone (a b : Nat) (h : a ≤ b) : (a * 115) / 100 ≤ (b * 115) / 100 ∧ a ≤ (a * 115) / 100 := by\n"
            "  sorry\n"
            "```\n"
            "Return ONLY a compilable ```lean code block containing the exact theorem signature and proof."
        ),
        prompt_ar=(
            "اكتب برهاناً كاملاً بلغة Lean 4 (النواة الأساسية فقط دون Mathlib ودون sorry) "
            "لإثبات رتابة وسلامة حساب ضريبة القيمة المضافة السعودية (١٥٪) بالأعداد الصحيحة وفق التوقيع الدقيق التالي:\n"
            "```lean\n"
            "theorem zatca_vat_monotone (a b : Nat) (h : a ≤ b) : (a * 115) / 100 ≤ (b * 115) / 100 ∧ a ≤ (a * 115) / 100 := by\n"
            "  sorry\n"
            "```\n"
            "أعد كتلة برمجية واحدة صالحة للتجميع ```lean تحتوي على التوقيع الدقيق والبرهان الكامل."
        ),
    ),

    # =========================================================================
    # 6. SOVEREIGN SAUDI & ARABIC-NATIVE VERIFIABLE REASONING (6 tasks)
    # =========================================================================
    BilingualTask(
        id="SR01_mirath_awl_umm_al_furukh",
        domain="saudi_sovereign_rlvr",
        verifier_type="exact",
        expected="120000",
        prompt_en=(
            "Under classical Islamic inheritance law (and the Saudi Personal Status Law), a deceased leaves a net distributable estate "
            "of 510,000 SAR (after debts and funeral costs). The surviving heirs are: a Wife, two full sisters, two maternal siblings, "
            "and a Mother. Compute the exact inheritance share (in SAR) of ONE full sister. End with `FINAL_ANSWER: <integer>`."
        ),
        prompt_ar=(
            "وفق أحكام علم الفرائض ونظام الأحوال الشخصية السعودي، ترك متوفى تركة صافية قابلة للتوزيع مقدارها ٥١٠٬٠٠٠ ريال سعودي "
            "(بعد سداد الديون والتجهيز). والورثة هم: زوجة، وأختان شقيقتان، وأخوان لأم، وأم. "
            "احسب النصيب الدقيق بالريال السعودي للأخت الشقيقة الواحدة فقط. اختم بـ `FINAL_ANSWER: <integer>`."
        ),
    ),
    BilingualTask(
        id="SR02_mirath_debt_wasiyyah_cap",
        domain="saudi_sovereign_rlvr",
        verifier_type="exact",
        expected="87500",
        prompt_en=(
            "A deceased leaves a gross estate of 720,000 SAR, unpaid debts of 120,000 SAR, and a written bequest (wasiyyah) of "
            "250,000 SAR to a non-heir charity. The surviving heirs — a Wife, one son, and two daughters — do NOT consent to exceeding "
            "the statutory maximum bequest limit under Islamic inheritance law / the Saudi Personal Status Law. "
            "Compute the exact inheritance share (in SAR) of ONE daughter. End with `FINAL_ANSWER: <integer>`."
        ),
        prompt_ar=(
            "ترك متوفى تركة إجمالية قدرها ٧٢٠٬٠٠٠ ريال سعودي، وعليه ديون غير مسددة بقيمة ١٢٠٬٠٠٠ ريال، كما أوصى بوصية مكتوبة "
            "بقيمة ٢٥٠٬٠٠٠ ريال لجهة خيرية (لغير وارث). الورثة هم: زوجة، وابن واحد، وبنتان، ولم يُجز الورثة ما زاد عن الحد الشرعي والنظامي للوصية "
            "وفق نظام الأحوال الشخصية السعودي. احسب النصيب الدقيق بالريال السعودي للبنت الواحدة فقط. اختم بـ `FINAL_ANSWER: <integer>`."
        ),
    ),
    BilingualTask(
        id="SR03_saudi_labor_art84_85_eosb",
        domain="saudi_sovereign_rlvr",
        verifier_type="exact",
        expected="60000",
        prompt_en=(
            "Under the Saudi Labor Law (Articles 84 and 85), an employee earning a final monthly wage of 18,000 SAR "
            "voluntarily resigns (no Article 87 exception) after exactly 7 years and 6 months of continuous service. "
            "Compute the exact statutory end-of-service award (EOSB) in SAR. End with `FINAL_ANSWER: <integer>`."
        ),
        prompt_ar=(
            "وفق نظام العمل السعودي (المادتان ٨٤ و٨٥)، استقال موظف استقالة طوعية (دون انطباق استثناءات المادة ٨٧) "
            "بعد خدمة متصلة مدتها ٧ سنوات و٦ أشهر بالضبط، وكان أجره الشهري الأخير ١٨٬٠٠٠ ريال سعودي. "
            "احسب قيمة مكافأة نهاية الخدمة النظامية الدقيقة بالريال السعودي. اختم بـ `FINAL_ANSWER: <integer>`."
        ),
    ),
    BilingualTask(
        id="SR04_saudi_rett_first_home_vat",
        domain="saudi_sovereign_rlvr",
        verifier_type="exact",
        expected="38150",
        prompt_en=(
            "Under Saudi ZATCA rules for Real Estate Transaction Tax (RETT, including the Saudi citizen first-home exemption cap) "
            "and standard 15% VAT on brokerage services: a Saudi citizen buys their first residential home for 1,640,000 SAR "
            "and pays a licensed broker a 2.5% brokerage fee (exclusive of VAT). "
            "Compute the exact total government tax paid out-of-pocket by the buyer (non-exempt RETT on the home + VAT on the brokerage fee) in SAR. "
            "End with `FINAL_ANSWER: <integer>`."
        ),
        prompt_ar=(
            "وفق أنظمة هيئة الزكاة والضريبة والجمارك السعودية لضريبة التصرفات العقارية (بما في ذلك سقف الإعفاء للمسكن الأول للمواطن السعودي) "
            "وضريبة القيمة المضافة القياسية (١٥٪) على خدمات الوساطة العقارية: اشترى مواطن سعودي مسكنه الأول بقيمة ١٬٦٤٠٬٠٠٠ ريال سعودي، "
            "ودفع لوسيط عقاري مرخّص عمولة وساطة بنسبة ٢٫٥٪ (غير شاملة الضريبة). "
            "احسب إجمالي الضرائب الحكومية الدقيقة التي يتحملها المشتري من جيبه (ضريبة التصرفات العقارية غير المعفاة + ضريبة القيمة المضافة على عمولة الوساطة) بالريال السعودي. "
            "اختم بـ `FINAL_ANSWER: <integer>`."
        ),
    ),
    BilingualTask(
        id="SR05_arabic_eastern_abjad_sum",
        domain="saudi_sovereign_rlvr",
        verifier_type="exact",
        expected="1586",
        prompt_en=(
            "Using the standard classical Eastern Arabic Abjad numeral system (حساب الجُمَّل المشرقي, where أ=1, ب=2, ..., غ=1000), "
            "compute the exact sum of the Abjad numerical values of the three Arabic city names spelled exactly as: "
            "الرياض + الدمام + تبوك. End with `FINAL_ANSWER: <integer>`."
        ),
        prompt_ar=(
            "باستخدام نظام حساب الجُمَّل المشرقي القياسي (أ=١، ب=٢، ...، غ=١٠٠٠)، "
            "احسب المجموع العددي الدقيق لقيم أسماء المدن السعودية الثلاث مكتوبةً تماماً كما يلي: "
            "الرياض + الدمام + تبوك. اختم بـ `FINAL_ANSWER: <integer>`."
        ),
    ),
    BilingualTask(
        id="SR06_zakat_mixed_trade_dates",
        domain="saudi_sovereign_rlvr",
        verifier_type="exact",
        expected="7400",
        prompt_en=(
            "At the completion of one full Hijri year (hawl), a Saudi merchant holds 120,000 SAR in cash savings, "
            "80,000 SAR in trade inventory at market value, and owes 24,000 SAR in immediate short-term debts due now "
            "(deductible from the cash/trade Zakat base). Separately, on harvest day, the merchant harvests 4,000 kg of dates "
            "(above the agricultural nisab) from a farm irrigated exclusively by mechanized/artificial pumps, valued at 15 SAR/kg. "
            "Under standard Islamic Fiqh / Saudi Zakat rules, compute the exact total Zakat due in SAR across both the net cash/trade wealth and the date harvest. "
            "End with `FINAL_ANSWER: <integer>`."
        ),
        prompt_ar=(
            "عند تمام الحول الهجري، يملك تاجر سعودي ١٢٠٬٠٠٠ ريال نقداً، وعروض تجارة قيمتها السوقية ٨٠٬٠٠٠ ريال، "
            "وعليه ديون تجارية حالّة واجبة السداد فوراً بقيمة ٢٤٬٠٠٠ ريال (تُخصم من وعاء زكاة النقد وعروض التجارة). "
            "وبشكل مستقل، حصد يوم الحصاد ٤٬٠٠٠ كجم من التمر (تجاوزت النصاب الشرعي للزروع) من مزرعة تُسقى حصرياً بالآلات والمضخات وبكلفة، "
            "بقيمة سوقية ١٥ ريالاً للكيلوجرام الواحد. وفق قواعد الفقه الإسلامي والزكاة القياسية، احسب إجمالي الزكاة الواجبة بدقة بالريال السعودي "
            "(زكاة صافي النقد وعروض التجارة + زكاة محصول التمر). اختم بـ `FINAL_ANSWER: <integer>`."
        ),
    ),
]
