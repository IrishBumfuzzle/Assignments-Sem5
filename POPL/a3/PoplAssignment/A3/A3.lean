import PoplAssignment.A3.ARS
import PoplAssignment.A3.SYST

/-!
# Assignment 3 — Reduction Systems & Simulation

Fill in every `sorry`.  Change nothing before the `:=`.

`ARS.lean` gives the vocabulary of abstract reduction systems (`Rel`,
`ReflTransClo`, `NormalForm`, `Confluent`, Newman's Lemma, …) and a matrix of
worked examples; `SYST.lean` gives systems, runs, behaviours and simulations.
Read the examples there befo2re starting — many proofs below have a close
cousin in those files.
-/


namespace A3
open Reduce


-- =============================================================================
-- Part A: A reduction system on the grid `ℕ × ℕ`                     (15 points)
--
--      (i + 1, j) ⟶ (i, j)          (i, j + 1) ⟶ (i, j)
--
-- Every point may walk one unit left or one unit down.
-- =============================================================================

namespace NatGrid
open scoped Reduce.Reduction.Notation

  inductive Step : Rel (Nat × Nat)
    | left {i j : Nat} : Step (i + 1, j) (i, j)
    | down {i j : Nat} : Step (i, j + 1) (i, j)

  instance : Reduction (Nat × Nat) := ⟨Step⟩

  -- -----------------------------------------------------------------------------------
  -- A1.1 Define `foo` such that every step strictly decreases `foo (i, j)`.   (2 points)
  -- -----------------------------------------------------------------------------------
  def foo : Nat × Nat → Nat := fun p => p.1 + p.2
  -- -----------------------------------------------------------------------------------
  -- A1.2 Prove that every step strictly decreases `foo (i, j)`.   (2 points)
  -- -----------------------------------------------------------------------------------
  theorem step_measure : ∀ {p q : Nat × Nat}, Step p q → foo q < foo p := by
    intro p q h; cases h <;> simp only [foo] <;> omega
  -- ---------------------------------------------------------------------------
  -- A1.3 Hence the grid system is terminating.                         (2 points)
  --     See `Rel.stronglyNormalizing_of_measure`.
  -- ---------------------------------------------------------------------------
  theorem Terminating : Step.Terminating :=
    (Rel.stronglyNormalizing_of_measure foo step_measure).terminating

  -- ---------------------------------------------------------------------------
  -- A2. It is *not* deterministic.                                    (2 points)
  -- ---------------------------------------------------------------------------
  theorem not_deterministic : ¬ Step.Deterministic := fun h =>
    absurd (h (Step.left : Step (1, 1) (0, 1)) (Step.down : Step (1, 1) (1, 0))) (by decide)

  -- ---------------------------------------------------------------------------
  -- A3. The only normal form is the origin.                           (3 points)
  -- ---------------------------------------------------------------------------

  theorem normalForm_iff {p : Nat × Nat} : Step.NormalForm p ↔ p = (0, 0) := by
    obtain ⟨i, j⟩ := p
    constructor
    · intro h
      cases i with
      | succ i => exact absurd ⟨(i, j), Step.left⟩ h
      | zero =>
        cases j with
        | succ j => exact absurd ⟨(0, j), Step.down⟩ h
        | zero => rfl
    · rintro h ⟨q, hq⟩
      cases h
      cases hq

  -- ---------------------------------------------------------------------------
  -- A4. Every point reduces to the origin.                            (2 points)
  --     `ReflTransClo.head` prepends a step.
  -- ---------------------------------------------------------------------------

  theorem toOrigin : ∀ i j : Nat, ((i, j) : Nat × Nat) ⟶∗ (0, 0) := by
    intro i j
    induction i with
    | succ i ih => exact ReflTransClo.head Step.left ih
    | zero =>
      induction j with
      | succ j ih => exact ReflTransClo.head Step.down ih
      | zero => exact .refl

  -- ---------------------------------------------------------------------------
  -- A5. The grid system is confluent.                         (4 points)
  -- ---------------------------------------------------------------------------
  /-- A `left`/`down` fork closes the square at the diagonal corner. -/
  theorem locallyConfluent : Step.LocallyConfluent := by
    intro a b c hb hc
    cases hb <;> cases hc <;>
      first
        | exact Rel.Joinable.refl _
        | exact ⟨_, .single Step.down, .single Step.left⟩
        | exact ⟨_, .single Step.left, .single Step.down⟩

  theorem Confluent : Step.Confluent := Rel.Newman Terminating locallyConfluent

  instance : IsConfluent (Nat × Nat) := ⟨Confluent⟩


end NatGrid


-- =============================================================================
-- Part B: A boolean / `if` language                                  (20 points)
--
-- Small-step semantics for `¬`, `∧` and `if-then-else`, evaluating the
-- left-most / condition position first.
-- =============================================================================

namespace Cond
open scoped Reduce.Reduction.Notation

  inductive Exp
    | tru | fls
    | notE : Exp → Exp
    | andE : Exp → Exp → Exp
    | iteE : Exp → Exp → Exp → Exp
    deriving DecidableEq
  open Exp

  inductive Step : Rel Exp
    | notT             : Step (notE tru) fls
    | notF             : Step (notE fls) tru
    | andT  {y}        : Step (andE tru y) y
    | andF  {y}        : Step (andE fls y) fls
    | iteT  {a b}      : Step (iteE tru a b) a
    | iteF  {a b}      : Step (iteE fls a b) b
    | inNot {e e'}     : Step e e' → Step (notE e) (notE e')
    | inAnd {e e' f}   : Step e e' → Step (andE e f) (andE e' f)
    | inIte {e e' a b} : Step e e' → Step (iteE e a b) (iteE e' a b)

  instance : Reduction Exp := ⟨Step⟩

  def size : Exp → Nat
    | tru | fls    => 1
    | notE e       => size e + 1
    | andE e f     => size e + size f + 1
    | iteE e a b   => size e + size a + size b + 1

  -- ---------------------------------------------------------------------------
  -- B1. Every step strictly shrinks the expression.                   (3 points)
  -- ---------------------------------------------------------------------------
  theorem step_size : ∀ {e e'}, Step e e' → size e' < size e := by
    intro e e' h; induction h <;> simp only [size] <;> omega

  -- **Hint:** Use `Rel.terminating_by_measure`
  theorem terminating : Step.Terminating := Rel.terminating_by_measure size step_size

  instance : IsTerminating Exp := ⟨terminating⟩

  -- ---------------------------------------------------------------------------
  -- B2. The semantics are deterministic.                               (6 points)
  --     Refer to `Stuck` in `ARS.lean`.
  -- ---------------------------------------------------------------------------
  theorem deterministic : Step.Deterministic := by
    intro a b c hb hc
    induction hb generalizing c with
    | notT => cases hc with | notT => rfl | inNot h => cases h
    | notF => cases hc with | notF => rfl | inNot h => cases h
    | andT => cases hc with | andT => rfl | inAnd h => cases h
    | andF => cases hc with | andF => rfl | inAnd h => cases h
    | iteT => cases hc with | iteT => rfl | inIte h => cases h
    | iteF => cases hc with | iteF => rfl | inIte h => cases h
    | inNot he ih =>
      cases hc with
      | notT => cases he
      | notF => cases he
      | inNot h => rw [ih h]
    | inAnd he ih =>
      cases hc with
      | andT => cases he
      | andF => cases he
      | inAnd h => rw [ih h]
    | inIte he ih =>
      cases hc with
      | iteT => cases he
      | iteF => cases he
      | inIte h => rw [ih h]

  instance : IsDeterministic Exp := ⟨deterministic⟩

  -- Determinism ⇒ confluence; with termination, convergence — by search.
  example : IsConvergent Exp := inferInstance

  -- ---------------------------------------------------------------------------
  -- B3. A concrete evaluation.                                        (2 points)
  --     A `calc` chain mixing `⟶` and `⟶∗` works well here.
  -- ---------------------------------------------------------------------------
  example : iteE (notE fls) (andE tru fls) tru ⟶∗ fls :=
    calc iteE (notE fls) (andE tru fls) tru
        ⟶∗ iteE tru (andE tru fls) tru := .single (Step.inIte Step.notF)
      _ ⟶  andE tru fls                 := Step.iteT
      _ ⟶  fls                          := Step.andT

  -- ---------------------------------------------------------------------------
  -- B4. Progress: every expression is a value or can take a step.     (4 points)
  --     Refer to `Arith` in `ARS.lean`.
  -- ---------------------------------------------------------------------------
  theorem value_or_reducible : ∀ e : Exp, e = tru ∨ e = fls ∨ Step.Reducible e := by
    intro e
    induction e with
    | tru => exact .inl rfl
    | fls => exact .inr (.inl rfl)
    | notE e ih =>
      refine .inr (.inr ?_)
      rcases ih with rfl | rfl | ⟨e', h⟩
      · exact ⟨fls, Step.notT⟩
      · exact ⟨tru, Step.notF⟩
      · exact ⟨notE e', Step.inNot h⟩
    | andE e f ih _ =>
      refine .inr (.inr ?_)
      rcases ih with rfl | rfl | ⟨e', h⟩
      · exact ⟨f, Step.andT⟩
      · exact ⟨fls, Step.andF⟩
      · exact ⟨andE e' f, Step.inAnd h⟩
    | iteE c a b ih _ _ =>
      refine .inr (.inr ?_)
      rcases ih with rfl | rfl | ⟨c', h⟩
      · exact ⟨a, Step.iteT⟩
      · exact ⟨b, Step.iteF⟩
      · exact ⟨iteE c' a b, Step.inIte h⟩

  /-- The denotational meaning of an expression. -/
  def eval : Exp → Bool
    | tru        => true
    | fls        => false
    | notE e     => !eval e
    | andE e f   => eval e && eval f
    | iteE c a b => if eval c then eval a else eval b

  -- ---------------------------------------------------------------------------
  -- B5. Preservation: a step does not change the meaning.             (3 points)
  -- ---------------------------------------------------------------------------
  theorem step_eval {e e' : Exp} (h : Step e e') : eval e' = eval e := by
    induction h <;> simp_all [eval]

  theorem star_eval {e e' : Exp} (h : e ⟶∗ e') : eval e' = eval e := by
    induction h with
    | refl => rfl
    | tail _ r ih => rw [step_eval r, ih]
  -- ---------------------------------------------------------------------------
  -- B6. The normal form of `e` is the value `eval e` predicts.        (2 points)
  -- ---------------------------------------------------------------------------
  theorem normalFormOf_eval {e n : Exp} (h : Step.NormalFormOf e n) :
      n = if eval e then tru else fls := by
    obtain ⟨hr, hnf⟩ := h
    have he := star_eval hr
    rcases value_or_reducible n with rfl | rfl | hred
    · rw [← he]; rfl
    · rw [← he]; rfl
    · exact absurd hred hnf


end Cond


-- =============================================================================
-- Part C: A tactic proof system as judgement reduction               (25 points)
--
-- A *proof state* is a list of subgoals `Γ ⊢ P`.  A `Step` picks the head goal
-- and runs one tactic; the completed proof is the empty goal list `[]` (the
-- success normal form).  Other normal forms are *stuck* states — failed proof
-- attempts.
--
-- This models real proof search: it is non-deterministic, it **diverges**, and
-- it **gets stuck**, so every positive ARS property fails.  The payoff is
-- `reaches_nil_sound`: if `s ⟶∗ []` then every sequent in `s` is genuinely
-- `Derivable` in natural deduction.
-- =============================================================================

namespace ProofSystem
open scoped Reduce.Reduction.Notation

  /-- Propositional formulas: atoms, `⊤`, implication `=>`, conjunction `∧`. -/
  inductive Formula
    | atom : Nat → Formula
    | top  : Formula
    | impl : Formula → Formula → Formula
    | conj : Formula → Formula → Formula
    deriving DecidableEq
  open Formula

  /-- A sequent `Γ ⊢ P`. -/
  abbrev Sequent := List Formula × Formula

  /-- One tactic step on the head goal of the proof state. -/
  inductive Step : Rel (List Sequent)
    /-- `exact h` / `assumption`: the goal is a hypothesis. -/
    | assumption {Γ P rest} : P ∈ Γ → Step ((Γ, P) :: rest) rest
    /-- `trivial`: close a `⊤` goal. -/
    | trivial {Γ rest}      : Step ((Γ, top) :: rest) rest
    /-- `intro`: move the antecedent of an implication into the context. -/
    | introImp {Γ A B rest} : Step ((Γ, impl A B) :: rest) ((A :: Γ, B) :: rest)
    /-- `constructor` on `∧`: split into two goals. -/
    | splitAnd {Γ A B rest} : Step ((Γ, conj A B) :: rest) ((Γ, A) :: (Γ, B) :: rest)
    /-- `apply h` for `h : A => B` in context: reduce goal `B` to goal `A`. -/
    | applyImp {Γ A B rest}  : impl A B ∈ Γ → Step ((Γ, B) :: rest) ((Γ, A) :: rest)
    /-- `cases h` for `h : A ∧ B` in context: add `A`, `B` as hypotheses. -/
    | elimAnd {Γ A B P rest} : conj A B ∈ Γ → Step ((Γ, P) :: rest) ((A :: B :: Γ, P) :: rest)

  instance : Reduction (List Sequent) := ⟨Step⟩

  /-- The finished proof `[]` admits no tactic — it is the success normal form. -/
  theorem nil_nf : Step.NormalForm ([] : List Sequent) := by rintro ⟨c, h⟩; cases h

  /-- Worked example — `⊢ p => q => p` : `intro`, `intro`, `exact`.
      Membership side conditions are closed `by decide`. -/
  theorem proof_k : ([([], impl (atom 0) (impl (atom 1) (atom 0)))] : List Sequent) ⟶∗ [] :=
    calc ([([], impl (atom 0) (impl (atom 1) (atom 0)))] : List Sequent)
        ⟶∗ [([atom 0], impl (atom 1) (atom 0))]       := .single Step.introImp
      _ ⟶  [([atom 1, atom 0], atom 0)]               := Step.introImp
      _ ⟶  ([] : List Sequent)                        := Step.assumption (by decide)

  -- ---------------------------------------------------------------------------
  -- C1. `⊢ (p ∧ q) => (q ∧ p)` as a reduction.                         (4 points)
  --     `intro`, `cases`, `constructor`, `exact`, `exact`.
  -- ---------------------------------------------------------------------------
  theorem proof_andComm :
      ([([], impl (conj (atom 0) (atom 1)) (conj (atom 1) (atom 0)))] : List Sequent) ⟶∗ [] :=
    calc ([([], impl (conj (atom 0) (atom 1)) (conj (atom 1) (atom 0)))] : List Sequent)
        ⟶∗ [([conj (atom 0) (atom 1)], conj (atom 1) (atom 0))]   := .single Step.introImp
      _ ⟶  [([atom 0, atom 1, conj (atom 0) (atom 1)], conj (atom 1) (atom 0))]
                                                          := Step.elimAnd (by decide)
      _ ⟶  [([atom 0, atom 1, conj (atom 0) (atom 1)], atom 1),
            ([atom 0, atom 1, conj (atom 0) (atom 1)], atom 0)] := Step.splitAnd
      _ ⟶  [([atom 0, atom 1, conj (atom 0) (atom 1)], atom 0)] := Step.assumption (by decide)
      _ ⟶  ([] : List Sequent)                                := Step.assumption (by decide)
  -- ---------------------------------------------------------------------------
  -- C2. `⊢ p => (p => q) => q` (modus ponens) as a reduction.            (3 points)
  -- ---------------------------------------------------------------------------
  theorem proof_modusPonens :
      ([([], impl (atom 0) (impl (impl (atom 0) (atom 1)) (atom 1)))] : List Sequent) ⟶∗ [] :=
    calc ([([], impl (atom 0) (impl (impl (atom 0) (atom 1)) (atom 1)))] : List Sequent)
        ⟶∗ [([atom 0], impl (impl (atom 0) (atom 1)) (atom 1))] := .single Step.introImp
      _ ⟶  [([impl (atom 0) (atom 1), atom 0], atom 1)]         := Step.introImp
      _ ⟶  [([impl (atom 0) (atom 1), atom 0], atom 0)]         := Step.applyImp (by decide)
      _ ⟶  ([] : List Sequent)                                := Step.assumption (by decide)

  /-- From `p = p ⊢ p`, the only tactic is `apply`, which loops back. -/
  theorem loop :
      Step [([impl (atom 0) (atom 0)], atom 0)] [([impl (atom 0) (atom 0)], atom 0)] :=
    Step.applyImp (by decide)

  -- ---------------------------------------------------------------------------
  -- C3. Proof search can diverge.                                     (3 points)
  --     Compare `WeakNotStrong.not_terminating` in `ARS.lean`.
  -- ---------------------------------------------------------------------------
  theorem not_terminating : ¬ Step.Terminating := fun hterm =>
    hterm ⟨fun _ => [([impl (atom 0) (atom 0)], atom 0)], fun _ => loop⟩

  /-- The goal `q, q => p ⊢ q`: `exact` closes it, but `apply` strands you on `⊢ p`. -/
  abbrev forked : List Sequent := [([atom 1, impl (atom 0) (atom 1)], atom 1)]
  abbrev stuck  : List Sequent := [([atom 1, impl (atom 0) (atom 1)], atom 0)]

  theorem forked_close : forked ⟶∗ [] := .single (Step.assumption (by decide))
  theorem forked_stuck : Step forked stuck := Step.applyImp (by decide)

  -- ---------------------------------------------------------------------------
  -- C4. `q, q => p ⊢ p` is genuinely stuck — no tactic applies.        (3 points)
  -- ---------------------------------------------------------------------------
  theorem stuck_nf : Step.NormalForm stuck := by
    rintro ⟨c, h⟩
    cases h with
    | assumption hm => simp at hm
    | applyImp hm => simp at hm
    | elimAnd hm => simp at hm

  -- ---------------------------------------------------------------------------
  -- C5. So the tactic system is neither locally confluent nor confluent. (4 points)
  --     `Rel.NormalForm.rtc_eq` says a normal form only reduces to itself.
  -- ---------------------------------------------------------------------------
  theorem not_locallyConfluent : ¬ Step.LocallyConfluent := by
    intro h
    obtain ⟨d, h₁, h₂⟩ := h (Step.assumption (by decide) : Step forked []) forked_stuck
    exact absurd ((nil_nf.rtc_eq h₁).trans (stuck_nf.rtc_eq h₂).symm) (by decide)

  theorem not_confluent : ¬ Step.Confluent := fun h =>
    not_locallyConfluent fun _ _ _ hb hc => h (.single hb) (.single hc)

  /-- Natural-deduction derivability, the declarative counterpart of the tactics. -/
  inductive Derivable : List Formula → Formula → Prop
    | assumption {Γ P} : P ∈ Γ → Derivable Γ P
    | trivial {Γ}      : Derivable Γ top
    | impI {Γ A B}     : Derivable (A :: Γ) B → Derivable Γ (impl A B)
    | andI {Γ A B}     : Derivable Γ A → Derivable Γ B → Derivable Γ (conj A B)
    | impE {Γ A B}     : Derivable Γ (impl A B) → Derivable Γ A → Derivable Γ B
    | andE {Γ A B P}   : conj A B ∈ Γ → Derivable (A :: B :: Γ) P → Derivable Γ P

  /-- Every sequent of the state is derivable. -/
  def DerivableState (s : List Sequent) : Prop := ∀ sq ∈ s, Derivable sq.1 sq.2

  -- ---------------------------------------------------------------------------
  -- C6. Each tactic step is *backward sound*: derivability of the result gives
  --     derivability of the state it came from.                       (6 points)
  -- ---------------------------------------------------------------------------
  theorem DerivableState.cons {Γ P rest} (h : Derivable Γ P) (hr : DerivableState rest) :
      DerivableState ((Γ, P) :: rest) := by
    intro sq hsq
    rcases List.mem_cons.mp hsq with rfl | hsq
    · exact h
    · exact hr sq hsq

  theorem DerivableState.head {Γ P rest} (h : DerivableState ((Γ, P) :: rest)) :
      Derivable Γ P :=
    h (Γ, P) (List.mem_cons.mpr (.inl rfl))

  theorem DerivableState.tail {sq rest} (h : DerivableState (sq :: rest)) :
      DerivableState rest :=
    fun x hx => h x (List.mem_cons.mpr (.inr hx))

  theorem step_sound {s t} (r : Step s t) (ht : DerivableState t) : DerivableState s := by
    cases r with
    | assumption hm => exact .cons (.assumption hm) ht
    | trivial       => exact .cons .trivial ht
    | introImp      => exact .cons (.impI ht.head) ht.tail
    | splitAnd      => exact .cons (.andI ht.head ht.tail.head) ht.tail.tail
    | applyImp hm   => exact .cons (.impE (.assumption hm) ht.head) ht.tail
    | elimAnd hm    => exact .cons (.andE hm ht.head) ht.tail

  -- ---------------------------------------------------------------------------
  -- C7. …and so is every multi-step reduction.                        (1 point)
  -- ---------------------------------------------------------------------------
  theorem star_sound {s t} (h : ReflTransClo Step s t) :
      DerivableState t → DerivableState s := by
    induction h with
    | refl => exact id
    | tail _ r ih => exact fun hc => ih (step_sound r hc)

  -- ---------------------------------------------------------------------------
  -- C8. Soundness: a state that reduces to `[]` is derivable.          (1 point)
  -- ---------------------------------------------------------------------------
  theorem reaches_nil_sound {s} (h : ReflTransClo Step s []) : DerivableState s :=
    star_sound h (by intro sq hsq; simp at hsq)

  /-- …so the reduction proof of `p => q => p` really is a derivation of it. -/
  example : Derivable [] (impl (atom 0) (impl (atom 1) (atom 0))) :=
    reaches_nil_sound proof_k ([], impl (atom 0) (impl (atom 1) (atom 0))) (by simp)

  /-- …and likewise `(p ∧ q) => (q ∧ p)`. -/
  example : Derivable [] (impl (conj (atom 0) (atom 1)) (conj (atom 1) (atom 0))) :=
    reaches_nil_sound proof_andComm
      ([], impl (conj (atom 0) (atom 1)) (conj (atom 1) (atom 0))) (by simp)

end ProofSystem


-- =============================================================================
-- Part D: Two systems that simulate each other                       (15 points)
--
-- A counter on `ℕ` and a toggle on `Bool` both emit `0, 1, 0, 1, …`.  The same
-- relation — "the counter's parity is the toggle's bit" — is a simulation in
-- both directions, so the two systems are observationally equal.
-- =============================================================================

namespace SysSim
open SYST
open scoped SYST.Notation

  /-- Count up from `0` forever, emitting the parity of the count. -/
  def Counter : SYST Unit Nat Nat where
    isstartState n := n = 0
    Transition n _ m := m = n + 1
    OutputMap n := n % 2

  /-- Flip a bit forever, starting from `false`, emitting the bit as `0`/`1`. -/
  def Toggle : SYST Unit Bool Nat where
    isstartState b := b = false
    Transition b _ b' := b' = !b
    OutputMap b := b.toNat

  /-- The counter's parity is the toggle's bit. -/
  def Parity (n : Nat) (b : Bool) : Prop := n % 2 = b.toNat

  /-- One tick of each system preserves `Parity`. -/
  theorem Parity.succ {n : Nat} {b : Bool} (h : Parity n b) : Parity (n + 1) (!b) := by
    unfold Parity at *
    cases b <;> simp only [Bool.not_false, Bool.not_true, Bool.toNat_false, Bool.toNat_true] at * <;>
      omega

  -- ---------------------------------------------------------------------------
  -- D1. The toggle simulates the counter.                             (5 points)
  --     `simp only [Counter] at h` unfolds a field of `Counter` in `h`.
  -- ---------------------------------------------------------------------------
  theorem counter_sim_toggle : Simulation Counter Toggle Parity where
    start := by
      intro n hn
      simp only [Counter] at hn
      subst hn
      exact ⟨false, rfl, rfl⟩
    output := fun _ _ h => h
    step := by
      intro n b h _ m hm
      simp only [Counter] at hm
      subst hm
      exact ⟨(), !b, rfl, h.succ⟩


  -- ---------------------------------------------------------------------------
  -- D2. The counter simulates the toggle, with the *same* relation.   (5 points)
  -- ---------------------------------------------------------------------------
  theorem toggle_sim_counter : Simulation Toggle Counter (fun b n => Parity n b) where
    start := by
      intro b hb
      simp only [Toggle] at hb
      subst hb
      exact ⟨0, rfl, rfl⟩
    output := fun _ _ h => h.symm
    step := by
      intro b n h _ b' hb
      simp only [Toggle] at hb
      subst hb
      exact ⟨(), n + 1, rfl, h.succ⟩

  -- ---------------------------------------------------------------------------
  -- D3. So they have exactly the same observable behaviour.            (2 points)
  -- ---------------------------------------------------------------------------
  theorem counter_B_omega_eq_toggle : Counter.B_omega = Toggle.B_omega :=
    BehavioralInclusion.antisymm counter_sim_toggle.behavioralInclusion
      toggle_sim_counter.behavioralInclusion
  /-- A bit that may do anything — in particular, stay put. -/
  def Stutter : SYST Unit Bool Nat where
    isstartState b := b = false
    Transition _ _ _ := True
    OutputMap b := b.toNat

  /-- The run of `Stutter` that never leaves `false`. -/
  def stay : Stutter.InfiniteInternalBehaviourInit false :=
    ⟨fun _ => ((), false), trivial, fun _ => trivial⟩

  -- ---------------------------------------------------------------------------
  -- D4. `Stutter` is *not* included in `Toggle`.                       (3 points)
  --     `stay` emits `0, 0, …`; any run of `Toggle` emits `1` at time 1.
  --     `r.step n` and `congrFun` will be useful.
  -- ---------------------------------------------------------------------------
  theorem stutter_not_le_toggle : ¬ Stutter ≼ Toggle := by
    intro h
    have hmem : Toggle.B_omega (Stutter.externalOutputTrace stay) := h ⟨false, rfl, stay, rfl⟩
    obtain ⟨x₀, hx₀, r, hy⟩ := hmem
    have hx : x₀ = false := hx₀
    subst hx
    -- `stay` emits `0` at time 1, but `Toggle` must have flipped to `true` by then.
    have h1 : (0 : Nat) = (r.state 1).toNat := congrFun hy 1
    have hs : r.state 1 = !false := r.step 0
    rw [hs] at h1
    exact absurd h1 (by decide)

end SysSim

end A3
