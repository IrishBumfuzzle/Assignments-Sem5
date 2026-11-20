import PoplAssignment.A1.A1Solution

namespace A2
open A1


-- =============================================================================
-- Part A: Termination is part of your program                       (17 points)
--
-- A `partial def` is an *opaque constant*.  Lean will run it, but has no proof
-- obligation.  A total definition has to have a proof of termination for all domain.
-- =============================================================================

namespace Term

  example (a b c : Nat) : a * (b * c) = a * (c * b) := by
    conv =>
      lhs
      congr
      · rfl
      · rw [Nat.mul_comm]

  -- ---------------------------------------------------------------------------
  -- A1. Provide a termination proof for the following function.
  -- ---------------------------------------------------------------------------
  def myRange (s e : Int) : List Int :=
    if s < e then s :: myRange (s + 1) e
    else if s > e then s :: myRange (s - 1) e
    else [s]
  termination_by (s-e).natAbs

  -- ---------------------------------------------------------------------------
  -- A2.  Merge sort. provided theorems are optional to prove if not used,
  -- but might help in proofs of other functions.
  -- ---------------------------------------------------------------------------

  /-- Deal a list alternately into two piles. -/
  def halve {α : Type} : List α → List α × List α
    | []      => ([], [])
    | x :: xs => ((halve xs).2, x :: (halve xs).1)

  /-- Dealing loses nothing: the two piles account for every element. -/
  theorem halve_length {α : Type} (l : List α) :
      myLength (halve l).1 + myLength (halve l).2 = myLength l := by
    induction l with
    | nil => rfl
    | cons x xs ih =>
      show myLength (halve xs).2 + (1 + myLength (halve xs).1) = 1 + myLength xs
      omega

  /-- A non-empty list always puts something in the second pile. -/
  theorem halve_snd_pos {α : Type} (x : α) (xs : List α) :
      1 ≤ myLength (halve (x :: xs)).2 := by
    show 1 ≤ 1 + myLength (halve xs).1
    omega

  /-- Two elements are enough to put something in the first pile too. -/
  theorem halve_fst_pos {α : Type} (x y : α) (xs : List α) :
      1 ≤ myLength (halve (x :: y :: xs)).1 := by
    show 1 ≤ myLength (halve (y :: xs)).2
    exact halve_snd_pos y xs

  /-- The measure `msort` recurses on, first pile. -/
  theorem halve_fst_lt {α : Type} (x y : α) (xs : List α) :
      myLength (halve (x :: y :: xs)).1 < myLength (x :: y :: xs) := by
    have hsum := halve_length (x :: y :: xs)
    have hpos := halve_snd_pos x (y :: xs)
    omega

  /-- The measure `msort` recurses on, second pile. -/
  theorem halve_snd_lt {α : Type} (x y : α) (xs : List α) :
      myLength (halve (x :: y :: xs)).2 < myLength (x :: y :: xs) := by
    have hsum := halve_length (x :: y :: xs)
    have hpos := halve_fst_pos x y xs
    omega

  /-- Merge two lists -/
  def merge : List Nat → List Nat → List Nat
    | [],      ys      => ys
    | xs,      []      => xs
    | x :: xs, y :: ys =>
      if x ≤ y then x :: merge xs (y :: ys) else y :: merge (x :: xs) ys
  termination_by xs ys => myLength xs + myLength ys
  decreasing_by
    all_goals
    simp [myLength]

  def msort : List Nat → List Nat
    | []      => []
    | [x]     => [x]
    | x :: y :: xs =>
      merge (msort (halve (x :: y :: xs)).1) (msort (halve (x :: y :: xs)).2)
  termination_by l => myLength l
  decreasing_by
    · simp [halve_fst_lt]
    · simp [halve_snd_lt]


  -- ---------------------------------------------------------------------------
  -- A3.  Sometimes no measure exists.  Nobody knows whether the Collatz
  --      iteration reaches 1 (for all), so nobody can write its `termination_by`.
  --      Have a fuel instead and let the *specification* carry the uncertainty:
  --      the result is an `Option`, and `none` means "ran out of fuel".
  -- ---------------------------------------------------------------------------

  partial def collatz' (n : Nat) : Nat :=
    if n ≤ 1 then 1     -- stop at 1.
    else if n % 2 == 0 then collatz' (n / 2)
    else collatz' (3 * n + 1)

  def collatz (fuel : Nat) (n : Nat) : Option Nat :=
    match fuel with
    | 0 => none
    | f + 1 =>
      if n ≤ 1 then some 1     -- stop at 1.
      else if n % 2 == 0 then collatz f (n / 2)
      else collatz f (3 * n + 1)


end Term


-- =============================================================================
-- Part B: Structural Induction on Lists                              (25 points)
--
-- Lists in Lean are inductive data structures defined by `nil` (`[]`) and
-- `cons` (`x :: xs`). Proving properties of recursive list operations relies
-- on structural induction via the `induction` tactic.
-- =============================================================================

namespace ListInduction


  -- ---------------------------------------------------------------------------
  -- B1. Length of appended lists is the sum of their lengths.         (8 points)
  -- ---------------------------------------------------------------------------
  theorem myLength_append {α : Type} (xs ys : List α) :
      myLength (xs ++ ys) = myLength xs + myLength ys := by
      induction xs with
      | nil => simp [myLength]
      | cons x xs ih =>
        simp [myLength]
        -- simp [ih]
        omega

  -- ---------------------------------------------------------------------------
  -- B2. Doubling list elements doubles the total length.              (9 points)
  -- ---------------------------------------------------------------------------
  theorem myLength_dupli {α : Type} (l : List α) :
      myLength (dupli l) = 2 * myLength l := by
      induction l with
      | nil =>
        simp [dupli]
        simp [myLength]
      | cons x xs ih =>
        simp [dupli]
        simp [myLength]
        -- simp [ih]
        omega

  -- ---------------------------------------------------------------------------
  -- B3. Reversing an appended list reverses the parts in opposite order. (8 points)
  -- ---------------------------------------------------------------------------
  theorem myReverse_append {α : Type} (xs ys : List α) :
      myReverse (xs ++ ys) = myReverse ys ++ myReverse xs := by
      induction xs with
      | nil => simp [myReverse]
      | cons x xs ih =>
        simp [myReverse]
        simp [ih]


end ListInduction


-- =============================================================================
-- Part C: `Prop` and `Type` are two different worlds                (18 points)
--
-- Lean has two kinds of "type of types", know as `Sort`.  `Type` is where data
-- exists: its inhabitants are values you can compute with, print, and equal checks.
-- `Prop` is where elements are evidences/proofs, and in Lean inhabitants of `Prop`s
-- are indistinguishable from one another, i.e they are definitional equal.
-- =============================================================================

namespace PropType


  -- ---------------------------------------------------------------------------
  -- C1.  A proof of existence is not a construction.
  --
  -- `Σ n, P n` is a *tuple*: it carries a witness you can project out and use.
  -- `∃ n, P n` is a *proof*: it says a witness exists and hands you nothing.
  -- ---------------------------------------------------------------------------

  /-- Projecting the witness/value out of a `Sigma` Type. -/
  def witness (p : Σ n : Nat, PLift (3 < n)) : Nat := by
    obtain ⟨ w, _ ⟩ := p
    exact w

  def someBigNumber : Σ n : Nat, PLift (3 < n) := ⟨7, PLift.up (by omega)⟩

  #eval witness someBigNumber = 7

  /-- data can be ignored to extract evidence. -/
  theorem sigmaToExists (p : Σ n : Nat, PLift (3 < n)) : ∃ n : Nat, 3 < n := by
    obtain ⟨ w, hw ⟩ := p
    exact ⟨ w, hw.down ⟩

  /-- The other direction needs the axiom of choice, and what it produces is
      `noncomputable`: try removing `noncomputable` or `#eval witnessClassical ⟨7, by omega⟩`
      and read the error.
      Here the witness/proof is *present*, but *no program*. -/
  noncomputable def witnessClassical (h : ∃ n : Nat, 3 < n) : Nat := h.choose

  /-- is 'noncomputable' -/
  #guard_msgs(substring:=true) in
  #eval witnessClassical ⟨7, by omega⟩

  theorem witnessClassical_spec (h : ∃ n : Nat, 3 < n) : 3 < witnessClassical h :=
    Classical.choose_spec h

  /-- depends on axioms: [Classical.choice]-/
  #guard_msgs(substring:=true) in
  #print axioms witnessClassical_spec



  -- ---------------------------------------------------------------------------
  -- C2.  Proof irrelevance.  Any two proofs of the same proposition are equal
  --      *by definition*.
  -- ---------------------------------------------------------------------------

  theorem proofIrrelevance (p : Prop) (h₁ h₂ : p) : h₁ = h₂ :=
    rfl

  /-- Two proofs that `2 ≤ 4`, built completely differently, are considered as the same proof. -/
  theorem twoProofsAgree (h₁ h₂ : 2 ≤ 4) : h₁ = h₂ :=
    rfl

  /-- The `Type`-level analogue is plainly false, and here is the witness. -/
  theorem dataIsRelevant : ∃ a b : Bool, a ≠ b :=
    ⟨ true, false, Bool.noConfusion ⟩


  -- ---------------------------------------------------------------------------
  -- C3.  `Or` is not `Sum`.
  --      you may take a `Sum` apart to build *data*
  --      but an `Or` is *collections of 2 proof*.
  -- ---------------------------------------------------------------------------

  def sumSwap {α β : Type} : α ⊕ β → β ⊕ α
    := by
    intro h
    cases h with
    | inl a => exact Sum.inr a
    | inr b => exact Sum.inl b

  theorem orSwap {a b : Prop} (h : a ∨ b) : b ∨ a := by
    cases h with
    | inl ah => exact Or.inr ah
    | inr bh => exact Or.inl bh

  -- AI GENERATED
  theorem orElimToProp {a b p : Prop} (h : a ∨ b) (ha : a → p) (hb : b → p) : p := by
    cases h with
    | inl ha' => exact ha ha'
    | inr hb' => exact hb hb'
  -- AI GENERATED


  -- ---------------------------------------------------------------------------
  -- C4.  The dependent `if`.  Writing `if h : c then _ else _` puts the
  --      *proof of the condition* in scope inside the branch.
  -- ---------------------------------------------------------------------------

  /-- Indexing with the bound as an argument.. -/
  def safeGet {α : Type} : (l : List α) → (i : Nat) → i < myLength l → α
    | [],      _,     h => absurd h (Nat.not_lt_zero _)
    | x :: _,  0,     _ => x
    | _ :: xs, i + 1, h => safeGet xs i (by
        have h' : i + 1 < 1 + myLength xs := by
          simp [myLength] at h
          exact h
        omega
        )

  /-- A worked instance: indexing really does reach the element. -/
  theorem safeGet_example : safeGet [10, 20, 30] 1 (by decide) = 20 := by
    rfl

  /-- look up will return some α or none based on i < length l -/
  def lookup {α : Type} (l : List α) (i : Nat) : Option α :=
    if h : i < myLength l then
      some (safeGet l i h)
    else
      none

  theorem lookup_of_lt {α : Type} (l : List α) (i : Nat) (h : i < myLength l) :
      lookup l i = some (safeGet l i h) := by
        simp [lookup]
        omega

end PropType


-- =============================================================================
-- Part D — Refinement types                                          (15 points)
--
-- A refinement type `{x // p x}` is a value paired with a proof about it.
-- By C2 the proof is irrelevant to equality and erased at runtime.
-- =============================================================================

namespace Refined
open Term ListInduction PropType


  -- ---------------------------------------------------------------------------
  -- D1.  A1's `myLast` returned `Option` because the empty list has no last
  --      element.  proof of non-empty can be part of the type
  --      and the caller discharges the obligation instead.
  -- ---------------------------------------------------------------------------

  abbrev NEList (α : Type) := {l : List α // l ≠ []}

  /-- check out `List.cons_ne_nil` -/
  def lastOf {α : Type} : (l : List α) → l ≠ [] → α
    | [],           h => absurd rfl h
    | [x],          _ => x
    | _ :: y :: ys, _ => lastOf (y :: ys) (List.cons_ne_nil y ys)

  def nehead {α : Type} (l : NEList α) : α :=
    match l with
    | ⟨ x, _ ⟩ =>
      match x with
      | x :: _ => x

  def nelast {α : Type} (l : NEList α) : α :=
    match l with
    | ⟨ x, hx ⟩ => lastOf x hx

  /-- Appending on the right cannot destroy non-emptiness -/
  def neappend {α : Type} (l : NEList α) (m : List α) : NEList α :=
    match l with
    | ⟨ x, hx ⟩ => ⟨ x ++ m, (by
      cases x
      · contradiction
      · intro h
        contradiction
    )⟩

  theorem nehead_cons {α : Type} (x : α) (xs : List α) (h : x :: xs ≠ []) :
      nehead ⟨x :: xs, h⟩ = x := rfl

end Refined

end A2
