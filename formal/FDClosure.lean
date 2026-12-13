/-
Formal statements and proofs for the theory section of
"Rules or Tables? Where the Depth Limit of Learned Attribute Closure Comes From".

Checked with Lean v4.37.0-rc2 and Mathlib (live.lean-lang.org, 8 December 2026):
no errors, no warnings, no sorry. The #print axioms lines at the end report
only the three standard axioms.

  Report                     Lean name
  (F1), (F2)                 subset_cl, cl_closed
  Lemma 1                    closed_sInter
  Lemma 2 (a), (b)           cl_subset_of_closed, cl_eq_sInter
  Theorem 1                  mem_cl_iff_rows
  Corollary 1                output_eq_one_iff (and mem_cl_iff_no_objecting_row)
  closure = union of rounds  cl_eq_iUnion_rounds
  Lemma 3 (locality)         state_eq_of_agree
  Theorem 2                  depth_limit_exact (and depth_limit)

Theorem 1 is classical (Kautz, Kearns and Selman, AAAI 1993, Theorem 5, in
the language of characteristic models), and Corollary 1 is a variant of
Rudolph's network (ICCS 2007) with the table as input instead of weights.
-/
import Mathlib

set_option autoImplicit false

namespace FDClosure

/-- A functional dependency lhs → rhs. -/
structure FD (α : Type) where
  lhs : Finset α
  rhs : α
deriving DecidableEq

section Table

variable {α : Type}

/-- S is closed under Sig: whenever a left side is inside, so is the right side. -/
def Closed (Sig : Set (FD α)) (S : Set α) : Prop :=
  ∀ fd ∈ Sig, (↑fd.lhs : Set α) ⊆ S → fd.rhs ∈ S

/-- Derivability from X by chaining. -/
inductive Cl (Sig : Set (FD α)) (X : Set α) : α → Prop
  | base {a : α} : a ∈ X → Cl Sig X a
  | step {fd : FD α} : fd ∈ Sig → (∀ b ∈ fd.lhs, Cl Sig X b) → Cl Sig X fd.rhs

/-- The closure of X. -/
def cl (Sig : Set (FD α)) (X : Set α) : Set α := {a | Cl Sig X a}

/-- (F1) X ⊆ cl X. -/
theorem subset_cl (Sig : Set (FD α)) (X : Set α) : X ⊆ cl Sig X :=
  fun _ ha => Cl.base ha

/-- (F2) cl X is closed. -/
theorem cl_closed (Sig : Set (FD α)) (X : Set α) : Closed Sig (cl Sig X) :=
  fun _ hfd hsub => Cl.step hfd (fun _ hb => hsub (Finset.mem_coe.mpr hb))

/-- Lemma 1: an intersection of closed sets is closed. -/
theorem closed_sInter (Sig : Set (FD α)) (F : Set (Set α))
    (hF : ∀ S ∈ F, Closed Sig S) : Closed Sig (⋂₀ F) := by
  intro fd hfd hsub
  rw [Set.mem_sInter]
  intro S hS
  exact hF S hS fd hfd (fun b hb => Set.mem_sInter.mp (hsub hb) S hS)

/-- Lemma 2(a): a closed set containing X contains cl X. -/
theorem cl_subset_of_closed {Sig : Set (FD α)} {X S : Set α}
    (hS : Closed Sig S) (hXS : X ⊆ S) : cl Sig X ⊆ S := by
  intro a (ha : Cl Sig X a)
  induction ha with
  | base h => exact hXS h
  | step hfd _ ih => exact hS _ hfd (fun b hb => ih b (Finset.mem_coe.mp hb))

/-- Lemma 2(b): cl X is the intersection of the closed sets containing X. -/
theorem cl_eq_sInter (Sig : Set (FD α)) (X : Set α) :
    cl Sig X = ⋂₀ {S | Closed Sig S ∧ X ⊆ S} := by
  apply Set.Subset.antisymm
  · intro a ha
    rw [Set.mem_sInter]
    intro S hS
    exact cl_subset_of_closed hS.1 hS.2 ha
  · intro a ha
    exact Set.mem_sInter.mp ha (cl Sig X) ⟨cl_closed Sig X, subset_cl Sig X⟩

/-- A row of the table: a closed set, not everything, that is not the
intersection of the closed sets strictly above it. -/
def MeetIrred (Sig : Set (FD α)) (M : Set α) : Prop :=
  Closed Sig M ∧ M ≠ Set.univ ∧ M ≠ ⋂₀ {S | Closed Sig S ∧ M ⊂ S}

/-- Theorem 1: closure from the table. -/
theorem mem_cl_iff_rows [Finite α] (Sig : Set (FD α)) (X : Set α) (a : α) :
    a ∈ cl Sig X ↔ ∀ M, MeetIrred Sig M → X ⊆ M → a ∈ M := by
  constructor
  · intro ha M hM hXM
    exact cl_subset_of_closed hM.1 hXM ha
  · intro h
    by_contra ha
    let C : Set (Set α) := {S | Closed Sig S ∧ X ⊆ S ∧ a ∉ S}
    have hCne : C.Nonempty := ⟨cl Sig X, cl_closed Sig X, subset_cl Sig X, ha⟩
    obtain ⟨M, hMC, hmax⟩ := (wellFounded_gt (α := Set α)).has_min C hCne
    obtain ⟨hMcl, hXM, haM⟩ := hMC
    apply haM
    apply h M _ hXM
    refine ⟨hMcl, ?_, ?_⟩
    · intro huniv
      apply haM
      rw [huniv]
      exact Set.mem_univ a
    · intro heq
      apply haM
      rw [heq, Set.mem_sInter]
      intro S hS
      by_contra haS
      exact hmax S ⟨hS.1, Set.Subset.trans hXM hS.2.1, haS⟩ hS.2

/-- Corollary 1, as the two "is there any" checks: a is derivable exactly
when no row contains X and lacks a. -/
theorem mem_cl_iff_no_objecting_row [Finite α] (Sig : Set (FD α)) (X : Set α) (a : α) :
    a ∈ cl Sig X ↔ ¬ ∃ M, MeetIrred Sig M ∧ X ⊆ M ∧ a ∉ M := by
  rw [mem_cl_iff_rows]
  simp only [not_exists, not_and, not_not]

end Table

section Rounds

variable {α : Type}

/-- One round of chaining. -/
def T (Sig : Set (FD α)) (S : Set α) : Set α :=
  S ∪ {a | ∃ fd ∈ Sig, (↑fd.lhs : Set α) ⊆ S ∧ fd.rhs = a}

theorem subset_T (Sig : Set (FD α)) (S : Set α) : S ⊆ T Sig S :=
  Set.subset_union_left

theorem iter_mono (Sig : Set (FD α)) (X : Set α) {k m : ℕ} (h : k ≤ m) :
    (T Sig)^[k] X ⊆ (T Sig)^[m] X := by
  induction h with
  | refl => exact Set.Subset.rfl
  | step _ ih =>
    rw [Function.iterate_succ_apply']
    exact Set.Subset.trans ih (subset_T Sig _)

theorem iter_subset_cl (Sig : Set (FD α)) (X : Set α) (k : ℕ) :
    (T Sig)^[k] X ⊆ cl Sig X := by
  induction k with
  | zero => exact subset_cl Sig X
  | succ k ih =>
    rw [Function.iterate_succ_apply']
    intro a ha
    rcases ha with ha | ⟨fd, hfd, hsub, rfl⟩
    · exact ih ha
    · exact cl_closed Sig X fd hfd (Set.Subset.trans hsub ih)

theorem exists_round_of_finset (Sig : Set (FD α)) (X : Set α) (s : Finset α)
    (h : ∀ b ∈ s, ∃ k, b ∈ (T Sig)^[k] X) : ∃ K, (↑s : Set α) ⊆ (T Sig)^[K] X := by
  classical
  revert h
  refine Finset.induction_on s ?_ ?_
  · intro _
    exact ⟨0, by simp⟩
  · intro b s _ ih h
    obtain ⟨k1, hk1⟩ := h b (Finset.mem_insert_self b s)
    obtain ⟨k2, hk2⟩ := ih (fun c hc => h c (Finset.mem_insert_of_mem hc))
    refine ⟨max k1 k2, ?_⟩
    intro c hc
    rcases Finset.mem_insert.mp (Finset.mem_coe.mp hc) with rfl | hc'
    · exact iter_mono Sig X (le_max_left k1 k2) hk1
    · exact iter_mono Sig X (le_max_right k1 k2) (hk2 (Finset.mem_coe.mpr hc'))

/-- The closure is the union of the rounds of chaining. -/
theorem cl_eq_iUnion_rounds (Sig : Set (FD α)) (X : Set α) :
    cl Sig X = ⋃ k, (T Sig)^[k] X := by
  apply Set.Subset.antisymm
  · intro a (ha : Cl Sig X a)
    induction ha with
    | base h => exact Set.mem_iUnion.mpr ⟨0, h⟩
    | @step fd hfd _ ih =>
      obtain ⟨K, hK⟩ := exists_round_of_finset Sig X fd.lhs
        (fun b hb => Set.mem_iUnion.mp (ih b hb))
      refine Set.mem_iUnion.mpr ⟨K + 1, ?_⟩
      rw [Function.iterate_succ_apply']
      exact Or.inr ⟨fd, hfd, hK, rfl⟩
  · intro a ha
    obtain ⟨k, hk⟩ := Set.mem_iUnion.mp ha
    exact iter_subset_cl Sig X k hk

end Rounds

section Rules

variable {α : Type} [DecidableEq α] {σ μ : Type}

/-- The ingredients of a rule reader: arbitrary functions. -/
structure Reader (σ μ : Type) where
  init : Prop → σ
  msg : ℕ → Multiset σ → μ
  upd : ℕ → σ → Multiset μ → σ

/-- The state of attribute a after k rounds. -/
def Reader.state (R : Reader σ μ) (Sig : Finset (FD α)) (X : Set α) : ℕ → α → σ
  | 0, a => R.init (a ∈ X)
  | k + 1, a =>
      R.upd k (R.state Sig X k a)
        ((Sig.filter (fun fd => fd.rhs = a)).val.map
          (fun fd => R.msg k (fd.lhs.val.map (R.state Sig X k))))

/-- Reach Sig k a c: c lies within k dependencies behind a. -/
inductive Reach (Sig : Finset (FD α)) : ℕ → α → α → Prop
  | refl (k : ℕ) (a : α) : Reach Sig k a a
  | step {k : ℕ} {a b c : α} {fd : FD α} :
      fd ∈ Sig → fd.rhs = a → b ∈ fd.lhs → Reach Sig k b c → Reach Sig (k + 1) a c

omit [DecidableEq α] in
theorem Reach.succ {Sig : Finset (FD α)} {k : ℕ} {a c : α}
    (h : Reach Sig k a c) : Reach Sig (k + 1) a c := by
  induction h with
  | refl k a => exact Reach.refl _ _
  | step h1 h2 h3 _ ih => exact Reach.step h1 h2 h3 ih

/-- Locality: the state of a after k rounds depends only on which
attributes within k dependencies behind a are in the starting set. -/
theorem state_eq_of_agree (R : Reader σ μ) (Sig : Finset (FD α)) (X X' : Set α) :
    ∀ (k : ℕ) (a : α), (∀ c, Reach Sig k a c → (c ∈ X ↔ c ∈ X')) →
      R.state Sig X k a = R.state Sig X' k a := by
  intro k
  induction k with
  | zero =>
    intro a h
    simp only [Reader.state]
    rw [propext (h a (Reach.refl 0 a))]
  | succ k ih =>
    intro a h
    have h1 : R.state Sig X k a = R.state Sig X' k a :=
      ih a (fun c hc => h c hc.succ)
    have h2 :
        (Sig.filter (fun fd => fd.rhs = a)).val.map
            (fun fd => R.msg k (fd.lhs.val.map (R.state Sig X k)))
          = (Sig.filter (fun fd => fd.rhs = a)).val.map
            (fun fd => R.msg k (fd.lhs.val.map (R.state Sig X' k))) := by
      apply Multiset.map_congr rfl
      intro fd hfd
      have hfd' := Finset.mem_filter.mp (Finset.mem_val.mp hfd)
      congr 1
      apply Multiset.map_congr rfl
      intro b hb
      exact ih b (fun c hc => h c (Reach.step hfd'.1 hfd'.2 (Finset.mem_val.mp hb) hc))
    simp only [Reader.state]
    rw [h1, h2]

/-- The chain 0 → 1 → ⋯ → K+1. -/
def chain (K : ℕ) : Finset (FD ℕ) :=
  (Finset.range (K + 1)).image (fun j => (⟨{j}, j + 1⟩ : FD ℕ))

theorem reach_chain {K k a c : ℕ} (h : Reach (chain K) k a c) : a ≤ c + k := by
  induction h with
  | refl k a => omega
  | step hfd hrhs hb _ ih =>
    simp only [chain, Finset.mem_image, Finset.mem_range] at hfd
    obtain ⟨j, _, rfl⟩ := hfd
    simp at hrhs hb
    omega

theorem chain_mem_cl (K : ℕ) :
    ∀ j, j ≤ K + 1 → j ∈ cl (↑(chain K) : Set (FD ℕ)) ({0} : Set ℕ) := by
  intro j
  induction j with
  | zero => intro _; exact Cl.base (Set.mem_singleton 0)
  | succ j ih =>
    intro hj
    have hfd : (⟨{j}, j + 1⟩ : FD ℕ) ∈ (↑(chain K) : Set (FD ℕ)) := by
      simp only [chain, Finset.coe_image, Set.mem_image, Finset.mem_coe, Finset.mem_range]
      exact ⟨j, by omega, rfl⟩
    refine Cl.step hfd (fun b hb => ?_)
    have hbj : b = j := by simpa using hb
    subst hbj
    exact ih (by omega)

theorem chain_cl_empty (K : ℕ) (a : ℕ) :
    a ∉ cl (↑(chain K) : Set (FD ℕ)) (∅ : Set ℕ) := by
  intro (ha : Cl _ _ a)
  induction ha with
  | base h => exact h
  | step hfd _ ih =>
    simp only [chain, Finset.coe_image, Set.mem_image, Finset.mem_coe, Finset.mem_range] at hfd
    obtain ⟨j, _, rfl⟩ := hfd
    exact ih j (by simp)

/-- Theorem 2: for every reader and every K, attribute K+1 of the chain is
derivable from {0} and not from ∅, yet its state after K rounds is the
same on both inputs. -/
theorem depth_limit (R : Reader σ μ) (K : ℕ) :
    (K + 1) ∈ cl (↑(chain K) : Set (FD ℕ)) ({0} : Set ℕ)
    ∧ (K + 1) ∉ cl (↑(chain K) : Set (FD ℕ)) (∅ : Set ℕ)
    ∧ R.state (chain K) ({0} : Set ℕ) K (K + 1) = R.state (chain K) (∅ : Set ℕ) K (K + 1) := by
  refine ⟨chain_mem_cl K (K + 1) le_rfl, chain_cl_empty K (K + 1), ?_⟩
  apply state_eq_of_agree
  intro c hc
  have hc' : K + 1 ≤ c + K := reach_chain hc
  have hc0 : c ≠ 0 := by omega
  simp [hc0]

/-- On the chain, an attribute reached within k rounds has index at most k. -/
theorem chain_round_le (K : ℕ) :
    ∀ k j, j ∈ (T (↑(chain K) : Set (FD ℕ)))^[k] ({0} : Set ℕ) → j ≤ k := by
  intro k
  induction k with
  | zero =>
    intro j hj
    have hj0 : j = 0 := hj
    omega
  | succ k ih =>
    intro j hj
    rw [Function.iterate_succ_apply'] at hj
    rcases hj with hj | ⟨fd, hfd, hsub, rfl⟩
    · have := ih j hj
      omega
    · simp only [chain, Finset.coe_image, Set.mem_image, Finset.mem_coe, Finset.mem_range] at hfd
      obtain ⟨i, _, rfl⟩ := hfd
      have hi : i ∈ (T (↑(chain K) : Set (FD ℕ)))^[k] ({0} : Set ℕ) := hsub (by simp)
      have := ih i hi
      show i + 1 ≤ k + 1
      omega

/-- On the chain, attribute k is reached in round k. -/
theorem chain_round_mem (K : ℕ) :
    ∀ k, k ≤ K + 1 → k ∈ (T (↑(chain K) : Set (FD ℕ)))^[k] ({0} : Set ℕ) := by
  intro k
  induction k with
  | zero => intro _; exact Set.mem_singleton 0
  | succ k ih =>
    intro hk
    rw [Function.iterate_succ_apply']
    refine Or.inr ⟨⟨{k}, k + 1⟩, ?_, ?_, rfl⟩
    · simp only [chain, Finset.coe_image, Set.mem_image, Finset.mem_coe, Finset.mem_range]
      exact ⟨k, by omega, rfl⟩
    · intro b hb
      have hbk : b = k := by simpa using hb
      subst hbk
      exact ih (by omega)

/-- Theorem 2 with the depth made explicit: attribute K+1 appears in round
K+1 and not before, is not derivable from ∅, and has the same state after K
rounds on both inputs. -/
theorem depth_limit_exact (R : Reader σ μ) (K : ℕ) :
    (K + 1) ∈ (T (↑(chain K) : Set (FD ℕ)))^[K + 1] ({0} : Set ℕ)
    ∧ (K + 1) ∉ (T (↑(chain K) : Set (FD ℕ)))^[K] ({0} : Set ℕ)
    ∧ (K + 1) ∉ cl (↑(chain K) : Set (FD ℕ)) (∅ : Set ℕ)
    ∧ R.state (chain K) ({0} : Set ℕ) K (K + 1) = R.state (chain K) (∅ : Set ℕ) K (K + 1) := by
  refine ⟨chain_round_mem K (K + 1) le_rfl, ?_, (depth_limit R K).2.1, (depth_limit R K).2.2⟩
  intro h
  have := chain_round_le K K (K + 1) h
  omega

end Rules

section Network

variable {α : Type} [Fintype α] [DecidableEq α]

/-- 1 if b is in S, else 0. -/
def ind (S : Finset α) (b : α) : ℕ := if b ∈ S then 1 else 0

/-- Attributes to rows: 1 exactly when the row contains X. -/
def rowActive (X M : Finset α) : ℕ :=
  1 - Finset.univ.sup (fun b => ind X b * (1 - ind M b))

/-- Rows to attributes: the output of the one-round network. -/
def output (rows : Finset (Finset α)) (X : Finset α) (a : α) : ℕ :=
  1 - rows.sup (fun M => rowActive X M * (1 - ind M a))

theorem sup_zero_one {ι : Type} (s : Finset ι) (f : ι → ℕ) (hf : ∀ i, f i ≤ 1) :
    s.sup f = if ∃ i ∈ s, f i = 1 then 1 else 0 := by
  split_ifs with h
  · obtain ⟨i, hi, hfi⟩ := h
    apply le_antisymm
    · exact Finset.sup_le (fun j _ => hf j)
    · rw [← hfi]
      exact Finset.le_sup hi
  · apply Nat.eq_zero_of_le_zero
    apply Finset.sup_le
    intro j hj
    have h1 := hf j
    have h2 : f j ≠ 1 := fun h' => h ⟨j, hj, h'⟩
    omega

theorem rowActive_eq (X M : Finset α) : rowActive X M = if X ⊆ M then 1 else 0 := by
  unfold rowActive
  rw [sup_zero_one _ _ (fun b => by
    by_cases h1 : b ∈ X <;> by_cases h2 : b ∈ M <;> simp [ind, h1, h2])]
  by_cases h : X ⊆ M
  · have hno : ¬ ∃ b ∈ (Finset.univ : Finset α), ind X b * (1 - ind M b) = 1 := by
      rintro ⟨b, _, hb⟩
      by_cases hbX : b ∈ X
      · by_cases hbM : b ∈ M
        · simp [ind, hbX, hbM] at hb
        · exact hbM (h hbX)
      · simp [ind, hbX] at hb
    simp only [hno, h, ↓reduceIte, Nat.sub_zero]
  · obtain ⟨b, hbX, hbM⟩ := Finset.not_subset.mp h
    have hyes : ∃ b ∈ (Finset.univ : Finset α), ind X b * (1 - ind M b) = 1 :=
      ⟨b, Finset.mem_univ b, by simp [ind, hbX, hbM]⟩
    simp only [hyes, h, ↓reduceIte, Nat.sub_self]

/-- Corollary 1: the one-round network outputs 1 exactly on the closure. -/
theorem output_eq_one_iff (Sig : Set (FD α)) (rows : Finset (Finset α))
    (hrows : ∀ M : Finset α, M ∈ rows ↔ MeetIrred Sig (↑M : Set α))
    (X : Finset α) (a : α) :
    output rows X a = 1 ↔ a ∈ cl Sig (↑X : Set α) := by
  have hbound : ∀ M : Finset α, rowActive X M * (1 - ind M a) ≤ 1 := by
    intro M
    rw [rowActive_eq]
    by_cases h1 : X ⊆ M <;> by_cases h2 : a ∈ M <;> simp [ind, h1, h2]
  have key : (∃ M ∈ rows, rowActive X M * (1 - ind M a) = 1) ↔
      ∃ M : Set α, MeetIrred Sig M ∧ (↑X : Set α) ⊆ M ∧ a ∉ M := by
    constructor
    · rintro ⟨M, hM, hval⟩
      rw [rowActive_eq] at hval
      by_cases h1 : X ⊆ M
      · by_cases h2 : a ∈ M
        · simp [ind, h1, h2] at hval
        · exact ⟨↑M, (hrows M).mp hM, Finset.coe_subset.mpr h1,
            fun h => h2 (Finset.mem_coe.mp h)⟩
      · simp [h1] at hval
    · rintro ⟨M, hM, hXM, haM⟩
      have hfin : M.Finite := Set.toFinite M
      have h1 : X ⊆ hfin.toFinset := by
        intro b hb
        exact (Set.Finite.mem_toFinset hfin).mpr (hXM (Finset.mem_coe.mpr hb))
      have h2 : a ∉ hfin.toFinset := fun h => haM ((Set.Finite.mem_toFinset hfin).mp h)
      refine ⟨hfin.toFinset, (hrows _).mpr (by rwa [Set.Finite.coe_toFinset]), ?_⟩
      rw [rowActive_eq]
      simp [ind, h1, h2]
  unfold output
  rw [sup_zero_one _ _ hbound, mem_cl_iff_no_objecting_row]
  by_cases h : ∃ M ∈ rows, rowActive X M * (1 - ind M a) = 1
  · simp only [h, ↓reduceIte, Nat.sub_self]
    constructor
    · intro h0
      exact absurd h0 (by decide)
    · intro hn
      exact absurd (key.mp h) hn
  · have h' := mt key.mpr h
    simp only [h, ↓reduceIte, Nat.sub_zero]
    exact ⟨fun _ => h', fun _ => by trivial⟩

/-- The output is always 0 or 1. -/
theorem output_le_one (rows : Finset (Finset α)) (X : Finset α) (a : α) :
    output rows X a ≤ 1 := by
  unfold output
  omega

end Network

end FDClosure

#print axioms FDClosure.cl_eq_sInter
#print axioms FDClosure.mem_cl_iff_rows
#print axioms FDClosure.mem_cl_iff_no_objecting_row
#print axioms FDClosure.state_eq_of_agree
#print axioms FDClosure.depth_limit
#print axioms FDClosure.cl_eq_iUnion_rounds
#print axioms FDClosure.depth_limit_exact
#print axioms FDClosure.output_eq_one_iff
