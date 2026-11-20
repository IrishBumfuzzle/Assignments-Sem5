-- === Mapcode library (given) ===
set_option linter.checkUnivs false
universe u v w

/-- A mapcode `(X, ρ, F, π)` for inputs `I` and answers `A`. -/
structure MapCodeUnverified where
  {I : Type u}
  {A : Type v}
  {X : Type w}
  ρ : I → X
  F : X → X
  π : X → A
  EQX : X → X → Prop := (· = ·)
  EQX_equiv : Equivalence EQX := by exact ⟨Eq.refl, Eq.symm, Eq.trans⟩

namespace MapCodeUnverified
variable (m : MapCodeUnverified) [DecidableRel m.EQX]

/-- Iterates `F` until a fixpoint; it need not terminate. -/
partial def runTillFix (x : m.X) : m.X :=
  let x' := m.F x
  if m.EQX x' x then x else runTillFix x'

/-- Runs the mapcode without a proof: `π (F^∞ (ρ i))`. -/
def run : m.I → m.A := m.π ∘ m.runTillFix ∘ m.ρ

end MapCodeUnverified

/-- A mapcode verified against the specification `f` by the bound function `β` and the
invariant `θ`. -/
structure Mapcode extends MapCodeUnverified where
  f : I → A
  β : X → Nat
  θ : X → A
  EQA : A → A → Prop := (· = ·)
  EQA_equiv : Equivalence EQA := by exact ⟨Eq.refl, Eq.symm, Eq.trans⟩
  β_decreases : ∀ x, ¬ EQX (F x) x → β (F x) < β x  -- `β` decreases at every step that is not a fixpoint
  θ_init : ∀ i, EQA (θ (ρ i)) (f i)                 -- `θ` equals `f i` initially
  θ_preserved : ∀ x, EQA (θ (F x)) (θ x)            -- `F` preserves `θ`
  θ_final : ∀ x, EQX (F x) x → EQA (θ x) (π x)      -- at a fixpoint, `θ` equals the answer

namespace Mapcode
variable (m : Mapcode) [DecidableRel m.EQX]

instance : Trans m.EQA m.EQA m.EQA := ⟨m.EQA_equiv.trans⟩

/-- Iterates `F` from `x` to a fixpoint `xf`, and proves `θ xf = θ x`. -/
def runTillFix (x : m.X) : {xf : m.X // m.EQX (m.F xf) xf ∧ m.EQA (m.θ xf) (m.θ x)} :=
  if hx : m.EQX (m.F x) x then
    ⟨x, hx, m.EQA_equiv.refl _⟩
  else
    let ⟨xf, hfix, hθ⟩ := runTillFix (m.F x)
    ⟨xf, hfix, calc
      m.EQA (m.θ xf) (m.θ (m.F x)) := hθ
      m.EQA _        (m.θ x)       := m.θ_preserved x⟩
  termination_by m.β x
  decreasing_by exact m.β_decreases x hx

/-- Runs the mapcode, and proves that the answer is `f i`. -/
def runWithProof (i : m.I) : {a : m.A // m.EQA a (m.f i)} :=
  let ⟨xf, hfix, hθ⟩ := m.runTillFix (m.ρ i)
  ⟨m.π xf, calc
    m.EQA (m.π xf) (m.θ xf)      := m.EQA_equiv.symm (m.θ_final xf hfix)
    m.EQA _        (m.θ (m.ρ i)) := hθ
    m.EQA _        (m.f i)       := m.θ_init i⟩

end Mapcode
-- === End of Mapcode library ===

/-!
# Q1: Insert Interval (LeetCode 57)

Given the problem `(I, A, f)` below, construct a mapcode for it and verify it.

Rules
* Do not change anything in the *Given* section.
* Each step of `F` inspects only the next unscanned interval; neither `F` nor `π`
  may call `f`.
* `X` is a subtype `{s // P s}` on which `π` always returns a non-overlapping list,
  as `A = Intervals` requires.
* You may add your own helper definitions and theorems anywhere above their use.
* No `sorry`, `admit`, `native_decide`. When done, uncomment the tests.
-/

namespace Q1

/-! ## Given: the problem `(I, A, f)` -/

/-- An interval `[lo, hi]` (LeetCode's `[start, end]`), with `lo ≤ hi`. -/
structure Interval where
  lo : Nat
  hi : Nat
  valid : lo ≤ hi
deriving DecidableEq, Repr

/-- Every earlier interval ends strictly before every later one starts, so the
list is sorted by start and no two intervals overlap (touching counts as overlap). -/
def NonOverlapping (l : List Interval) : Prop :=
  l.Pairwise (fun w v => w.hi < v.lo)

/-- A list of intervals *together with* a proof that it is non-overlapping. -/
abbrev Intervals := {l : List Interval // NonOverlapping l}

/-- An input consists of the new interval and the list of old ones. -/
abbrev I := Interval × Intervals
abbrev A := Intervals

/-! ### What a list covers

Points are counted in halves: `p` denotes the point `p / 2`, which makes gaps visible:
`⟨[1, 2], [3, 5]⟩` misses `2.5` (`p = 5`), while `⟨[1, 5]⟩` covers it. -/

/-- The interval `w` contains the point `p / 2`. -/
def Interval.CoversHalfPoint (w : Interval) (p : Nat) : Prop := 2 * w.lo ≤ p ∧ p ≤ 2 * w.hi

/-- The list `l` contains the point `p / 2`, that is, `p / 2 ∈ ⟦l⟧`. By definition,
`CoversHalfPoint (w :: l) p` is `w.CoversHalfPoint p ∨ CoversHalfPoint l p`. -/
def CoversHalfPoint : List Interval → Nat → Prop
  | [], _ => False
  | w :: l, p => w.CoversHalfPoint p ∨ CoversHalfPoint l p

/-- `res` answers the input `(newIv, old)`: it covers exactly the intervals of `old` plus `newIv`,
that is, `⟦res⟧ = ⟦old⟧ ∪ ⟦⟨newIv⟩⟧`. -/
def IsInsertResult (input : I) (res : A) : Prop :=
  ∀ p, CoversHalfPoint res.1 p ↔ CoversHalfPoint (input.1 :: input.2.1) p

/-- The smallest interval containing both. -/
def Interval.hull (c w : Interval) : Interval :=
  ⟨min c.lo w.lo, max c.hi w.hi, by have := c.valid; omega⟩

/-- Two intervals that overlap or touch cover exactly the points of their hull. -/
theorem Interval.coversHalfPoint_hull {c w : Interval} (h₁ : ¬ w.hi < c.lo) (h₂ : ¬ c.hi < w.lo)
    (p : Nat) : (c.hull w).CoversHalfPoint p ↔ c.CoversHalfPoint p ∨ w.CoversHalfPoint p := by
  simp only [Interval.CoversHalfPoint, Interval.hull]
  have := c.valid; have := w.valid
  constructor <;> intro <;> omega

/-! ### The specification `f` -/

/-- Each input has exactly one answer. This makes `f` well defined; your work does not need it. -/
theorem isInsertResult_exists_unique (input : I) : (∃ res, IsInsertResult input res) ∧
    ∀ res res', IsInsertResult input res → IsInsertResult input res' → res = res' := by
  -- A list covers every point covered by one of its intervals.
  have mem : ∀ {v : Interval} {l : List Interval} {p : Nat},
      v ∈ l → v.CoversHalfPoint p → CoversHalfPoint l p := by
    intro v l p hv hp
    induction l with
    | nil => nomatch hv
    | cons w l ih =>
      rcases List.mem_cons.1 hv with rfl | hv
      · exact Or.inl hp
      · exact Or.inr (ih hv)
  -- In a non-overlapping list, every point of the tail lies beyond the head and its gap.
  have tail : ∀ {w : Interval} {t : List Interval} {p : Nat},
      NonOverlapping (w :: t) → CoversHalfPoint t p → 2 * w.hi + 2 ≤ p := by
    intro w t p h hp
    induction t with
    | nil => exact hp.elim
    | cons v t ih =>
      rcases hp with ⟨_, _⟩ | hp
      · have : w.hi < v.lo := List.rel_of_pairwise_cons h (by simp)
        omega
      · exact ih (List.Pairwise.cons (fun u hu => List.rel_of_pairwise_cons h (by simp [hu]))
          (List.Pairwise.of_cons (List.Pairwise.of_cons h))) hp
  -- Existence: scan `old`, keeping, merging or placing `newIv` at each interval.
  have exist : ∀ old, NonOverlapping old → ∀ newIv : Interval, ∃ res, NonOverlapping res ∧
      ∀ p, CoversHalfPoint res p ↔ CoversHalfPoint (newIv :: old) p := by
    intro old hold
    induction old with
    | nil => exact fun newIv => ⟨[newIv], List.pairwise_singleton _ _, fun _ => Iff.rfl⟩
    | cons w t ih =>
      intro newIv
      have ht : NonOverlapping t := List.Pairwise.of_cons hold
      have := w.valid; have := newIv.valid
      by_cases hbefore : w.hi < newIv.lo
      · -- `w` lies before `newIv`: keep it in front of the answer for `t`.
        obtain ⟨res, hres, hcov⟩ := ih ht newIv
        refine ⟨w :: res, List.Pairwise.cons (fun v hv => ?_) hres, fun p => ?_⟩
        · have := v.valid
          rcases (hcov (2 * v.lo)).1 (mem hv ⟨by omega, by omega⟩) with ⟨_, _⟩ | hp
          · omega
          · have := tail hold hp; omega
        · calc CoversHalfPoint (w :: res) p
              ↔ w.CoversHalfPoint p ∨ (newIv.CoversHalfPoint p ∨ CoversHalfPoint t p) :=
                or_congr_right (hcov p)
            _ ↔ CoversHalfPoint (newIv :: w :: t) p := or_left_comm
      · by_cases hafter : newIv.hi < w.lo
        · -- `newIv` lies before `w`, hence before all of `w :: t`: put it in front.
          refine ⟨newIv :: w :: t, List.Pairwise.cons (fun v hv => ?_) hold, fun _ => Iff.rfl⟩
          rcases List.mem_cons.1 hv with rfl | hv
          · exact hafter
          · have : w.hi < v.lo := List.rel_of_pairwise_cons hold hv
            omega
        · -- `newIv` and `w` overlap or touch: replace both by their hull.
          obtain ⟨res, hres, hcov⟩ := ih ht (newIv.hull w)
          refine ⟨res, hres, fun p => ?_⟩
          calc CoversHalfPoint res p
              ↔ (newIv.hull w).CoversHalfPoint p ∨ CoversHalfPoint t p := hcov p
            _ ↔ (newIv.CoversHalfPoint p ∨ w.CoversHalfPoint p) ∨ CoversHalfPoint t p :=
                or_congr_left (Interval.coversHalfPoint_hull hbefore hafter p)
            _ ↔ CoversHalfPoint (newIv :: w :: t) p := or_assoc
  -- Uniqueness: a non-overlapping list is determined by the points it covers. Its head
  -- starts at the first covered point and ends before the first gap; its tail covers the rest.
  have uniq : ∀ xs, NonOverlapping xs → ∀ ys, NonOverlapping ys →
      (∀ p, CoversHalfPoint xs p ↔ CoversHalfPoint ys p) → xs = ys := by
    -- A non-overlapping list covers its head, then leaves a gap of one half-point.
    have span : ∀ {a : Interval} {l : List Interval} {p : Nat}, NonOverlapping (a :: l) →
        CoversHalfPoint (a :: l) p → 2 * a.lo ≤ p ∧ (p ≤ 2 * a.hi ∨ 2 * a.hi + 2 ≤ p) := by
      intro a l p hno hp
      have := a.valid
      rcases hp with ⟨_, _⟩ | hp
      · omega
      · have := tail hno hp; omega
    -- Every interval covers its own left end.
    have lo : ∀ {a : Interval} {l : List Interval}, CoversHalfPoint (a :: l) (2 * a.lo) :=
      fun {a} => Or.inl (⟨Nat.le_refl _, by have := a.valid; omega⟩ : a.CoversHalfPoint _)
    intro xs hxs
    induction xs with
    | nil =>
      intro ys _ h
      cases ys with
      | nil => rfl
      | cons v _ => exact False.elim ((h _).2 lo)
    | cons w t ih =>
      intro ys hys h
      cases ys with
      | nil => exact False.elim ((h _).1 lo)
      | cons v u =>
        have := w.valid; have := v.valid
        have hlo : w.lo = v.lo := by
          have := span hxs ((h _).2 lo); have := span hys ((h _).1 lo); omega
        have hhi : w.hi = v.hi := by
          apply Nat.le_antisymm <;> apply Nat.le_of_not_lt <;> intro
          · have := span hys ((h (2 * v.hi + 1)).1
              (Or.inl (⟨by omega, by omega⟩ : w.CoversHalfPoint _)))
            omega
          · have := span hxs ((h (2 * w.hi + 1)).2
              (Or.inl (⟨by omega, by omega⟩ : v.CoversHalfPoint _)))
            omega
        have hwv : w = v := by
          cases w; cases v; simp only at hlo hhi; subst hlo hhi; rfl
        subst hwv
        -- The tails cover the same points: those beyond the common head and its gap.
        have beyond : ∀ {l : List Interval}, NonOverlapping (w :: l) → ∀ p,
            CoversHalfPoint l p ↔ CoversHalfPoint (w :: l) p ∧ 2 * w.hi + 2 ≤ p :=
          fun hno _ => ⟨fun hp => ⟨Or.inr hp, tail hno hp⟩,
            fun ⟨hp, _⟩ => Or.resolve_left hp fun ⟨_, _⟩ => by omega⟩
        rw [ih (List.Pairwise.of_cons hxs) u (List.Pairwise.of_cons hys) fun p =>
          calc CoversHalfPoint t p
              ↔ CoversHalfPoint (w :: t) p ∧ 2 * w.hi + 2 ≤ p := beyond hxs p
            _ ↔ CoversHalfPoint (w :: u) p ∧ 2 * w.hi + 2 ≤ p := and_congr_left' (h p)
            _ ↔ CoversHalfPoint u p := (beyond hys p).symm]
  obtain ⟨res, hres, hcov⟩ := exist input.2.1 input.2.2 input.1
  exact ⟨⟨⟨res, hres⟩, hcov⟩, fun res res' h h' =>
    Subtype.ext (uniq _ res.2 _ res'.2 fun p => (h p).trans (h' p).symm)⟩

/-- The specification `f : I → A`: the unique `res` with `IsInsertResult input res`, chosen by
`Classical.choose`. It is not executable. -/
noncomputable def f (input : I) : A := Classical.choose (isInsertResult_exists_unique input).1

/-- Any result meeting the specification equals `f input`. -/
theorem eq_f_of_isInsertResult {input : I} {res : A} (h : IsInsertResult input res) :
    res = f input :=
  (isInsertResult_exists_unique input).2 _ _ h
    (Classical.choose_spec (isInsertResult_exists_unique input).1)

/-! ## Your work: replace every `sorry` -/

/-! ### The program -/

/-- A raw state `(acc, cur, rest)`: `acc` is the finished prefix of the answer, `cur` is the
interval still to be placed (`newIv`, possibly grown by merging), and `rest` is the unscanned
suffix of `old`. -/
abbrev S := List Interval × Option Interval × List Interval

/-- `acc ++ rest` is non-overlapping, and `cur` starts after every interval of `acc`. -/
def Inv (s : S) : Prop :=
  NonOverlapping (s.1 ++ s.2.2) ∧ ∀ c, s.2.1 = some c → ∀ a ∈ s.1, a.hi < c.lo

abbrev X : Type := {s : S // Inv s}

instance : DecidableEq X := by unfold X; infer_instance

/-- One step: inspect only the next unscanned interval `w`. -/
def step : S → S
  | (acc, some c, w :: t) =>
    if w.hi < c.lo then (acc ++ [w], some c, t)          -- before: `w` lies before `cur`
    else if c.hi < w.lo then (acc ++ [c, w], none, t)    -- after: `cur` lies before `w`
    else (acc, some (c.hull w), t)                       -- merge: they overlap or touch
  | (acc, none, w :: t) => (acc ++ [w], none, t)         -- copy: `cur` already placed
  | (acc, some c, []) => (acc ++ [c], none, [])          -- flush: place `cur` at the end
  | (acc, none, []) => (acc, none, [])                   -- done: fixpoint

theorem Inv.acc {s : S} (h : Inv s) : NonOverlapping s.1 :=
  (List.pairwise_append.1 h.1).1

theorem Inv.rest {s : S} (h : Inv s) : NonOverlapping s.2.2 :=
  (List.pairwise_append.1 h.1).2.1

theorem step_inv : ∀ s, Inv s → Inv (step s)
  | (acc, some c, w :: t), ⟨hno, hc⟩ => by
    have hc' : ∀ a ∈ acc, a.hi < c.lo := hc c rfl
    have hw := w.valid; have hcv := c.valid
    simp only [NonOverlapping, List.pairwise_append, List.pairwise_cons, List.mem_cons] at hno
    obtain ⟨hacc, ⟨hwt, ht⟩, hat⟩ := hno
    simp only [step]
    split
    · next h1 =>
      refine ⟨?_, ?_⟩
      · simp only [NonOverlapping, List.append_assoc, List.singleton_append,
          List.pairwise_append, List.pairwise_cons, List.mem_cons]
        exact ⟨hacc, ⟨hwt, ht⟩, hat⟩
      · intro c' hc'' a ha
        cases hc''
        simp only [List.mem_append, List.mem_singleton] at ha
        rcases ha with ha | rfl
        · exact hc' a ha
        · exact h1
    · split
      · next h1 h2 =>
        refine ⟨?_, by intro _ h; cases h⟩
        simp only [NonOverlapping, List.append_assoc, List.cons_append, List.nil_append,
          List.pairwise_append, List.pairwise_cons, List.mem_cons]
        refine ⟨hacc, ⟨fun v hv => ?_, hwt, ht⟩, fun a ha b hb => ?_⟩
        · rcases hv with rfl | hv
          · exact h2
          · have := hwt v hv; omega
        · rcases hb with rfl | rfl | hb
          · exact hc' a ha
          · exact hat a ha _ (Or.inl rfl)
          · exact hat a ha b (Or.inr hb)
      · refine ⟨?_, ?_⟩
        · simp only [NonOverlapping, List.pairwise_append]
          exact ⟨hacc, ht, fun a ha b hb => hat a ha b (Or.inr hb)⟩
        · intro c' hc'' a ha
          cases hc''
          have := hc' a ha; have := hat a ha w (Or.inl rfl)
          simp only [Interval.hull]; omega
  | (acc, none, w :: t), ⟨hno, _⟩ => by
    refine ⟨?_, by intro _ h; cases h⟩
    simpa [step, List.append_assoc] using hno
  | (acc, some c, []), ⟨hno, hc⟩ => by
    refine ⟨?_, by intro _ h; cases h⟩
    simp only [step, List.append_nil] at hno ⊢
    simp only [NonOverlapping, List.pairwise_append, List.pairwise_singleton,
      List.mem_singleton, true_and]
    exact ⟨hno, fun a ha b hb => hb ▸ hc c rfl a ha⟩
  | (acc, none, []), h => h

def ρ : I → X := fun i => ⟨([], some i.1, i.2.1), by
  refine ⟨by simpa using i.2.2, ?_⟩
  intro _ _ a ha; cases ha⟩

def F : X → X := fun x => ⟨step x.1, step_inv x.1 x.2⟩

def π : X → A := fun x => ⟨x.1.1, x.2.acc⟩

/-- The program, which the tests below execute. -/
@[reducible]
def insertIntervalProg : MapCodeUnverified where
  I := I
  A := A
  X := X
  ρ := ρ
  F := F
  π := π

/-! ### The verification -/

/-- Unscanned intervals, plus one if `cur` is still to be placed. -/
def β : X → Nat := fun x => x.1.2.2.length + (if x.1.2.1.isSome then 1 else 0)

/-- What the answer will be: `acc`, followed by `cur` inserted into `rest`. -/
noncomputable def tailAns (cur : Option Interval) (rest : Intervals) : List Interval :=
  match cur with
  | none => rest.1
  | some c => (f (c, rest)).1

/-- Turn a list into an answer (its proof is not needed by the computation). -/
noncomputable def mk (l : List Interval) : A :=
  open Classical in if h : NonOverlapping l then ⟨l, h⟩ else ⟨[], List.Pairwise.nil⟩

theorem mk_eq {l : List Interval} (h : NonOverlapping l) : mk l = ⟨l, h⟩ := by
  simp only [mk, dif_pos h]

noncomputable def θ : X → A := fun x => mk (x.1.1 ++ tailAns x.1.2.1 ⟨x.1.2.2, x.2.rest⟩)

/-! #### Lemmas about the specification -/

theorem f_spec (input : I) : IsInsertResult input (f input) :=
  Classical.choose_spec (isInsertResult_exists_unique input).1

theorem covers_of_mem {v : Interval} {l : List Interval} {p : Nat} (hv : v ∈ l)
    (hp : v.CoversHalfPoint p) : CoversHalfPoint l p := by
  induction l with
  | nil => nomatch hv
  | cons w l ih =>
    rcases List.mem_cons.1 hv with rfl | hv
    · exact Or.inl hp
    · exact Or.inr (ih hv)

theorem covers_tail {w : Interval} {t : List Interval} {p : Nat}
    (h : NonOverlapping (w :: t)) (hp : CoversHalfPoint t p) : 2 * w.hi + 2 ≤ p := by
  induction t with
  | nil => exact hp.elim
  | cons v t ih =>
    rcases hp with ⟨_, _⟩ | hp
    · have : w.hi < v.lo := List.rel_of_pairwise_cons h (by simp)
      omega
    · exact ih (List.Pairwise.cons (fun u hu => List.rel_of_pairwise_cons h (by simp [hu]))
        (List.Pairwise.of_cons (List.Pairwise.of_cons h))) hp

theorem f_nil (c : Interval) (h : NonOverlapping []) : (f (c, ⟨[], h⟩)).1 = [c] := by
  have := eq_f_of_isInsertResult (input := (c, ⟨[], h⟩))
    (res := ⟨[c], List.pairwise_singleton _ _⟩) (fun _ => Iff.rfl)
  rw [← this]

theorem f_before {c w : Interval} {t : List Interval} (h : NonOverlapping (w :: t))
    (h1 : w.hi < c.lo) : (f (c, ⟨w :: t, h⟩)).1 = w :: (f (c, ⟨t, List.Pairwise.of_cons h⟩)).1 := by
  let r := f (c, ⟨t, List.Pairwise.of_cons h⟩)
  have hr := f_spec (c, ⟨t, List.Pairwise.of_cons h⟩)
  have hno : NonOverlapping (w :: r.1) := by
    refine List.Pairwise.cons (fun v hv => ?_) r.2
    have := v.valid
    rcases (hr (2 * v.lo)).1 (covers_of_mem hv ⟨by omega, by omega⟩) with ⟨h3, _⟩ | hp
    · dsimp only at h3; omega
    · have := covers_tail h hp; omega
  have := eq_f_of_isInsertResult (input := (c, ⟨w :: t, h⟩)) (res := ⟨w :: r.1, hno⟩)
    (fun p => (or_congr_right (hr p)).trans or_left_comm)
  rw [← this]

theorem f_after {c w : Interval} {t : List Interval} (h : NonOverlapping (w :: t))
    (h2 : c.hi < w.lo) : (f (c, ⟨w :: t, h⟩)).1 = c :: w :: t := by
  have hno : NonOverlapping (c :: w :: t) := by
    refine List.Pairwise.cons (fun v hv => ?_) h
    rcases List.mem_cons.1 hv with rfl | hv
    · exact h2
    · have := List.rel_of_pairwise_cons h hv; have := w.valid; omega
  have := eq_f_of_isInsertResult (input := (c, ⟨w :: t, h⟩)) (res := ⟨c :: w :: t, hno⟩)
    (fun _ => Iff.rfl)
  rw [← this]

theorem f_merge {c w : Interval} {t : List Interval} (h : NonOverlapping (w :: t))
    (h1 : ¬ w.hi < c.lo) (h2 : ¬ c.hi < w.lo) :
    (f (c, ⟨w :: t, h⟩)).1 = (f (c.hull w, ⟨t, List.Pairwise.of_cons h⟩)).1 := by
  have hr := f_spec (c.hull w, ⟨t, List.Pairwise.of_cons h⟩)
  have := eq_f_of_isInsertResult (input := (c, ⟨w :: t, h⟩))
    (res := f (c.hull w, ⟨t, List.Pairwise.of_cons h⟩)) (fun p =>
      calc CoversHalfPoint _ p
          ↔ (c.hull w).CoversHalfPoint p ∨ CoversHalfPoint t p := hr p
        _ ↔ (c.CoversHalfPoint p ∨ w.CoversHalfPoint p) ∨ CoversHalfPoint t p :=
            or_congr_left (Interval.coversHalfPoint_hull h1 h2 p)
        _ ↔ CoversHalfPoint (c :: w :: t) p := or_assoc)
  rw [this]

/-- `F` preserves the answer-to-be `acc ++ tailAns cur rest`. -/
theorem tail_preserved (x : X) :
    (F x).1.1 ++ tailAns (F x).1.2.1 ⟨(F x).1.2.2, (F x).2.rest⟩ =
      x.1.1 ++ tailAns x.1.2.1 ⟨x.1.2.2, x.2.rest⟩ := by
  obtain ⟨⟨acc, cur, rest⟩, hinv⟩ := x
  cases cur with
  | none =>
    cases rest with
    | nil => rfl
    | cons w t => simp [F, step, tailAns]
  | some c =>
    cases rest with
    | nil => simp [F, step, tailAns, f_nil]
    | cons w t =>
      by_cases h1 : w.hi < c.lo
      · simp [F, step, h1, tailAns, f_before hinv.rest h1]
      · by_cases h2 : c.hi < w.lo
        · simp [F, step, h1, h2, tailAns, f_after hinv.rest h2]
        · simp [F, step, h1, h2, tailAns, f_merge hinv.rest h1 h2]

/-- The fixpoints of `F` are exactly the states with nothing left to place. -/
theorem fix_done (x : X) (hfix : F x = x) : x.1.2.1 = none ∧ x.1.2.2 = [] := by
  obtain ⟨⟨acc, cur, rest⟩, hinv⟩ := x
  have h := congrArg Subtype.val hfix
  simp only [F] at h
  cases cur with
  | none =>
    cases rest with
    | nil => exact ⟨rfl, rfl⟩
    | cons w t =>
      simp only [step] at h
      have := congrArg (fun s => s.2.2.length) h; simp at this
  | some c =>
    cases rest with
    | nil => simp [step] at h
    | cons w t =>
      simp only [step] at h
      split at h
      · have := congrArg (fun s => s.2.2.length) h; simp at this
      · split at h
        · simp at h
        · have := congrArg (fun s => s.2.2.length) h; simp at this

/-- The verification; `noncomputable`, as the specification `f` is. -/
@[reducible]
noncomputable def insertIntervalMC : Mapcode where
  toMapCodeUnverified := insertIntervalProg
  f := f
  β := β
  θ := θ
  β_decreases := by
    rintro ⟨⟨acc, cur, rest⟩, hinv⟩ hne
    show β (F _) < β _
    cases cur with
    | none =>
      cases rest with
      | nil => exact absurd rfl hne
      | cons w t => simp [β, F, step]
    | some c =>
      cases rest with
      | nil => simp [β, F, step]
      | cons w t =>
        by_cases h1 : w.hi < c.lo
        · simp [β, F, step, h1]
        · by_cases h2 : c.hi < w.lo
          · simp [β, F, step, h1, h2]; omega
          · simp [β, F, step, h1, h2]
  θ_init := by
    intro i
    show mk ([] ++ (f (i.1, ⟨i.2.1, _⟩)).1) = f i
    rw [List.nil_append, mk_eq (f i).2]
  θ_preserved := by
    intro x
    show mk _ = mk _
    rw [tail_preserved x]
  θ_final := by
    rintro ⟨⟨acc, cur, rest⟩, hinv⟩ hfix
    obtain ⟨h1, h2⟩ := fix_done _ hfix
    simp only at h1 h2
    subst h1 h2
    show mk (acc ++ []) = ⟨acc, _⟩
    rw [List.append_nil, mk_eq]

/-- Correctness: the verified run returns `f input`. -/
theorem insertIntervalMC_correct (input : I) : (insertIntervalMC.runWithProof input).1 = f input :=
  (insertIntervalMC.runWithProof input).2

/-! ## Tests -/

instance : DecidablePred NonOverlapping := fun l => inferInstanceAs (Decidable (List.Pairwise _ l))

/-- Run the program on `newIv` and `old`, given as pairs, and return the answer as pairs. -/
def runOnPairs (newIv : Nat × Nat) (old : List (Nat × Nat))
    (hnew : newIv.1 ≤ newIv.2 := by decide)
    (hold : ∀ w ∈ old, w.1 ≤ w.2 := by decide)
    (hno : NonOverlapping (old.attach.map fun ⟨w, hw⟩ => ⟨w.1, w.2, hold w hw⟩) := by decide) :
    List (Nat × Nat) :=
  let res := insertIntervalProg.run (⟨newIv.1, newIv.2, hnew⟩, ⟨_, hno⟩)
  res.1.map fun w => (w.lo, w.hi)

#guard runOnPairs (2, 5) [(1, 3), (6, 9)] = [(1, 5), (6, 9)]
#guard runOnPairs (4, 8) [(1, 2), (3, 5), (9, 10), (12, 14)] = [(1, 2), (3, 8), (9, 10), (12, 14)]
#guard runOnPairs (5, 6) [(1, 2), (3, 5), (6, 7)] = [(1, 2), (3, 7)]
#guard runOnPairs (0, 1) [] = [(0, 1)]
#guard runOnPairs (20, 30) [(1, 2)] = [(1, 2), (20, 30)]
#guard runOnPairs (3, 3) [(1, 2), (3, 5)] = [(1, 2), (3, 5)]
#guard runOnPairs (2, 3) [(0, 0), (4, 4)] = [(0, 0), (2, 3), (4, 4)]

end Q1
