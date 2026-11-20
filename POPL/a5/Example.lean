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

/-- Iterates `F` until a fixed point; it need not terminate. -/
partial def runTillFix (x : m.X) : m.X :=
  let x' := m.F x
  if m.EQX x' x then x else runTillFix x'

/-- Runs the mapcode without a proof: `π (F^∞ (ρ i))`. -/
def run : m.I → m.A := m.π ∘ m.runTillFix ∘ m.ρ

/-- The states visited from `x`, up to and including the fixed point; it need not terminate.
Use it to watch a run, e.g. `#eval facProg.trace (facProg.ρ 3)`. -/
partial def trace (x : m.X) : List m.X :=
  let x' := m.F x
  if m.EQX x' x then [x] else x :: trace x'

end MapCodeUnverified

/-- A mapcode verified against the specification `f` by the bound function `β` and the
invariant `θ`. -/
structure Mapcode extends MapCodeUnverified where
  f : I → A
  β : X → Nat
  θ : X → A
  EQA : A → A → Prop := (· = ·)
  EQA_equiv : Equivalence EQA := by exact ⟨Eq.refl, Eq.symm, Eq.trans⟩
  β_decreases : ∀ x, ¬ EQX (F x) x → β (F x) < β x  -- `β` decreases at every step that is not a fixed point
  θ_init : ∀ i, EQA (θ (ρ i)) (f i)                 -- `θ` equals `f i` initially
  θ_preserved : ∀ x, EQA (θ (F x)) (θ x)            -- `F` preserves `θ`
  θ_final : ∀ x, EQX (F x) x → EQA (θ x) (π x)      -- at a fixed point, `θ` equals the answer

namespace Mapcode
variable (m : Mapcode) [DecidableRel m.EQX]

instance : Trans m.EQA m.EQA m.EQA := ⟨m.EQA_equiv.trans⟩

/-- Iterates `F` from `x` to a fixed point `xf`, and proves `θ xf = θ x`. -/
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

-- === MapcodeWithCPO library (given) ===

/-- A table of size `n`: entries `0, …, n`, each `none` (⊥, not yet known) or `some v`. -/
abbrev Table (V : Type) (n : Nat) := Vector (Option V) (n + 1)

/-- Entry `k` of a table, or `none` if it is unknown or out of range. -/
def Table.get {V : Type} {n : Nat} (t : Table V n) (k : Nat) : Option V :=
  if h : k < n + 1 then t[k] else none

/-- The information order `x ⊑ y`: `y` agrees with `x` wherever `x` is known. Tables form an
ω-CPO under `⊑`, with bottom the empty table `⊥^(n+1)`. -/
def Table.le {V : Type} {n : Nat} (x y : Table V n) : Prop :=
  ∀ k v, x.get k = some v → y.get k = some v

infix:50 " ⊑ " => Table.le

/-- A mapcode whose states for input `i` are the tables of size `size i`, ordered by `⊑`.
`ρ i` is the empty table, the bottom of the order. `F` is given entrywise by `F'`:
entry `k` of `F x` is `F' k x`. -/
structure MapcodeWithCPO where
  {I : Type}
  {A : Type}
  {V : Type}
  size : I → Nat
  F' : {i : I} → Nat → Table V (size i) → Option V
  π : {i : I} → Table V (size i) → A

namespace MapcodeWithCPO
variable (m : MapcodeWithCPO)

/-- The initial state: the empty table `⊥^(size i + 1)`. -/
def ρ (i : m.I) : Table m.V (m.size i) := Vector.replicate _ none

/-- The step: `(F x)_k = F'_k(x)` for every entry `k` of the table. -/
def F {i : m.I} (x : Table m.V (m.size i)) : Table m.V (m.size i) :=
  Vector.ofFn fun k => m.F' k.1 x

variable [DecidableEq m.V]

/-- Iterates `F` until a fixpoint. For a monotone `F` the iterates from `ρ i` ascend, so they
stop at the least fixpoint after at most `size i + 1` steps. -/
partial def runTillFix {i : m.I} (x : Table m.V (m.size i)) : Table m.V (m.size i) :=
  let x' := m.F x
  if x' = x then x else runTillFix x'

/-- Runs the mapcode: `π (F^∞ (ρ i))`. -/
def run (i : m.I) : m.A := m.π (m.runTillFix (m.ρ i))

/-- The tables visited from `x`, up to and including the fixpoint, as lists. -/
partial def trace {i : m.I} (x : Table m.V (m.size i)) : List (List (Option m.V)) :=
  let x' := m.F x
  if x' = x then [x.toList] else x.toList :: trace x'

end MapcodeWithCPO
-- === End of MapcodeWithCPO library ===

/-!
# Example: factorial (complete; read it, nothing to submit)

The factorial twice, in the two styles of the questions:
1. an iterative mapcode, verified as a `Mapcode` with a bound function `β` and an invariant `θ`
   (as in Q1 and Q2);
2. a `MapcodeWithCPO`, by successive approximation on a table, with `F` given entrywise by `F'`
   (as in Q4).
-/

namespace Example

/-! # 1. A verified mapcode (`Mapcode`) -/

/-! ## Given -/

abbrev I := Nat
abbrev A := Nat

/-- The specification. -/
def fac : Nat → Nat
  | 0 => 1
  | n + 1 => (n + 1) * fac n

/-! ## Work -/

/-- A state `(remaining, product)`: the factors `remaining, …, 1` not yet multiplied in, and the
product of the factors already multiplied in. -/
abbrev X := Nat × Nat

def ρ (n : I) : X := (n, 1)

def F : X → X
  | (0, product) => (0, product)
  | (remaining + 1, product) => (remaining, product * (remaining + 1))

def π (x : X) : A := x.2

/-- The factors not yet multiplied in. -/
def β (x : X) : Nat := x.1

/-- The invariant: `product * remaining! = n!`. -/
def θ (x : X) : A := x.2 * fac x.1

@[reducible]
def facProg : MapCodeUnverified where
  I := I
  A := A
  X := X
  ρ := ρ
  F := F
  π := π

@[reducible]
def facMC : Mapcode where
  toMapCodeUnverified := facProg
  f := fac
  β := β
  θ := θ
  β_decreases := by
    rintro ⟨remaining, product⟩ hne
    cases remaining with
    | zero => exact absurd rfl hne
    | succ r => show r < r + 1; omega
  θ_init := by
    intro n
    show 1 * fac n = fac n
    simp
  θ_preserved := by
    rintro ⟨remaining, product⟩
    cases remaining with
    | zero => rfl
    | succ r =>
      show product * (r + 1) * fac r = product * fac (r + 1)
      simp only [fac, Nat.mul_assoc]
  θ_final := by
    rintro ⟨remaining, product⟩ hfix
    cases remaining with
    | zero => show product * fac 0 = product; simp [fac]
    | succ r =>
      have : r = r + 1 := congrArg Prod.fst hfix
      omega

/-- The verified run: `facV n` is `fac n`, with a proof. -/
def facV (n : Nat) : {a : Nat // a = fac n} := facMC.runWithProof n

/-! ## Tests -/

#guard (List.range 6).map facProg.run = [1, 1, 2, 6, 24, 120]
#guard (facV 10).1 = 3628800

-- The states of the run on 3: (3, 1), (2, 3), (1, 6), (0, 6).
#guard facProg.trace (facProg.ρ 3) = [(3, 1), (2, 3), (1, 6), (0, 6)]
#eval facProg.trace (facProg.ρ 3)

/-! # 2. Successive approximation (`MapcodeWithCPO`)

For input `n` the state is a table `[x₀, …, xₙ]` of `fac 0, …, fac n`, each entry known or `⊥`
(`none`); `ρ n = ⊥^(n+1)` is built in. `F` is given entrywise, `(F x)_k = F'_k(x)`:
* `F'_0(x) = 1`,
* `F'_k(x) = k * x_(k-1)` if `x_(k-1)` is known, and `⊥` otherwise.
Each step fills at least one more entry, so the run stops after at most `n + 1` steps, at the
full table; the answer is its last entry. -/

/-- Entry `k` of `F x`. -/
def F' {n : Nat} (k : Nat) (x : Table Nat n) : Option Nat :=
  match k with
  | 0 => some 1
  | k + 1 => do
    let p ← x.get k
    pure ((k + 1) * p)

/-- The answer: the last entry, `fac n` (or `0` if it is still unknown). -/
def πT {n : Nat} (x : Table Nat n) : A := (x.get n).getD 0

@[reducible]
def facCPO : MapcodeWithCPO where
  I := I
  A := A
  V := Nat
  size n := n
  F' := F'
  π := πT

#guard (List.range 6).map facCPO.run = [1, 1, 2, 6, 24, 120]
#guard facCPO.run 10 = 3628800

-- The tables of the run on 3: one more entry is known after each step.
#guard facCPO.trace (facCPO.ρ 3) =
  [[none, none, none, none], [some 1, none, none, none], [some 1, some 1, none, none],
   [some 1, some 1, some 2, none], [some 1, some 1, some 2, some 6]]
#eval facCPO.trace (facCPO.ρ 3)

-- Both mapcodes agree with the specification on the first inputs.
#guard (List.range 12).all fun n => facCPO.run n == fac n && facProg.run n == fac n

end Example
