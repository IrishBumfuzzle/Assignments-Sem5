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
# Q4: Tribonacci (LeetCode 1137)

Construct a `MapcodeWithCPO` for the problem `(I, A, f)` below, by successive approximation.
For input `n`, a state is a table of `trib 0, …, trib n`, each initially unknown (`ρ` is given).
You write only `F'` and `π`; no proofs are required.

Rules
* Do not change the *Given* sections, or the definition of `tribMC`.
* `F' k x` is entry `k` of `F x`. Every known entry of `F x` must be a known entry of `x`, a base
  case of `trib`, or the sum of three known entries of `x`. Neither `F'` nor `π` may call `trib`.
* You may add your own helper definitions above their use.
* No `sorry`, `admit`, `native_decide`. When done, uncomment the tests.
-/

namespace Q4

/-! ## Given: the problem `(I, A, f)` -/

def trib : Nat → Nat
  | 0 => 0
  | 1 => 1
  | 2 => 1
  | n + 3 => trib (n + 2) + trib (n + 1) + trib n

abbrev I := Nat
abbrev A := Nat
def f : I → A := trib

/-! ## Your work: replace every `sorry` -/

/-- Entry `k` of `F x`, for a table `x` of size `n`. -/
def F' {n : Nat} (k : Nat) (x : Table Nat n) : Option Nat :=
  match k with
  | 0 => some 0
  | 1 => some 1
  | 2 => some 1
  | k + 3 => do
    let a ← x.get (k + 2)
    let b ← x.get (k + 1)
    let c ← x.get k
    pure (a + b + c)

/-- The answer, read off a table of size `n`. -/
def π {n : Nat} (x : Table Nat n) : A := (x.get n).getD 0

/-! ## Given: the mapcode -/

/-- The mapcode, which the tests below execute. For input `n` the table has size `n`. -/
@[reducible]
def tribMC : MapcodeWithCPO where
  I := I
  A := A
  V := Nat
  size n := n
  F' := F'
  π := π

/-! ## Tests -/
#guard (List.range 10).map tribMC.run = [0, 1, 1, 2, 4, 7, 13, 24, 44, 81]
#guard tribMC.run 25 = 1389537

end Q4
