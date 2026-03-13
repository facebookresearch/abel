# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# From the article ProofNet: 6shot_formalize (use as examples for context)

FEWSHOT = [
    (
        "theorem distinct_powers_of_infinite_order_element (G : Type*) [group G] (x : G) (hx_inf : ∀ n : ℕ, x ^ n ≠ 1) :  ∀ m n : ℤ, m ≠ n → x ^ m ≠ x ^ n :=",
        "If $x$ is an element of infinite order in $G$, all elements $x^n$, $n \in \mathbb{Z}$ are distinct.",
    ),
    (
        "theorem linear_independent_of_is_Ortho {V K : Type*} [field K]  [add_comm_group V] [module K V] {n : Type*} {B : bilin_form K V}  {v : n → V} (hv₁ : B.is_Ortho v)   (hv₂ : ∀ (i : n), ¬B.is_ortho (v i) (v i)) :  linear_independent K v :=",
        "A set of vectors $\{v_i\}_{i\in I}$ that is orthogonal with respect to some bilinear form $B: V\\times V\\to K$ is linearly independent if for all $i \in I, B(v_i, v_i)\\neq 0$.",
    ),
    (
        "theorem exists_nontrivial_relation_sum_zero_of_dim_succ_lt_card {K V : Type*}  [division_ring K] [add_comm_group V] [module K V] [finite_dimensional K V]   {t : finset V} (h : finite_dimensional.finrank K V + 1 < t.card) :  ∃ (f : V → K), t.sum (λ (e : V), f e • e) = 0 ∧ t.sum (λ (e : V), f e) = 0  ∧ ∃ (x : V) (H : x ∈ t), f x ≠ 0 :=",
        "Suppose that $V$ is an $n$-dimensional vector space and $\{v_i\}_{i=1}^k$ is a set of  $k > n + 1$ vectors in $V$. Then there exists a nontrivial linear combination $\sum_{i=1}^k f_k v_k = 0$ whose coefficients sum to zero, i.e. such that $\sum_{i=1}^k f_i = 0$.",
    ),
    (
        "theorem comm_group_of_cycle_center_quotient {G H : Type*} [group G] [group H]  [is_cyclic H] (f : G →* H) (hf : f.ker ≤ center G) :  comm_group G :=",
        "A group is commutative if it has a cyclic quotient whose kernel is included in its center.",
        # if it is a central extension of a cyclic group
    ),
    (
        "theorem card_quotient_normalizer_modeq_card_quotient {G : Type*} [group G]   [fintype G] {p n : ℕ} [hp : fact (nat.prime p)] {H : subgroup G}   (hH : card H = p ^ n) :  card (H.normalizer ⧸ subgroup.comap H.normalizer.subtype H) ≡  card (G ⧸ H) [MOD p] :=",
        "If $H$ is a $p$-subgroup of $G$, then the index of $H$ inside its normalizer is congruent modulo $p$ to the index of $H$.",
    ),
    (
        "theorem uniform_continuous_of_continuous_injective_uniform_continuous_comp  {X Y Z : Type*} [metric_space X] [metric_space Y] [metric_space Z]  (hY : compact_space Y) (f : X → Y) (g : Y → Z) (hgc : continuous g)  (hgi : function.injective g)  (h : uniform_continuous (g ∘ f)) : uniform_continuous f :=",
        "Suppose $X, Y, Z$ are metric spaces, and $Y$ is compact. If $f: X \\to Y$ and $g: Y \\to Z$ are maps such that $g$ is continuous and injective and $g \circ f: X \\to Z$ is uniformly continuous, then $f$ is uniformly continuous.",
    ),
]