import PoplAssignment.A1.A1Solution

namespace A2Examples


section ListInduction

/-- A simple list induction proof showing that `myLength` of a list is non-negative. -/
theorem list_length_ge_zero {α : Type} (l : List α) : A1.myLength l ≥ 0 := by
  induction l with
  | nil => omega
  | cons x xs ih =>
    show 1 + A1.myLength xs ≥ 0
    omega

/-- List induction showing that `List.replicate n x` has `myLength` equal to `n`. -/
theorem length_replicate {α : Type} (n : Nat) (x : α) : A1.myLength (List.replicate n x) = n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    show 1 + A1.myLength (List.replicate n x) = n + 1
    rw [ih]
    omega

end ListInduction


section Termination

inductive Tree where
  | leaf : Tree
  | node : Tree → Nat → Tree → Tree


def total : Tree → Nat
  | .leaf       => 0
  | .node l v r => total l + v + total r


def gcd' : Nat → Nat → Nat
  | 0,     n => n
  | m + 1, n => gcd' (n % (m + 1)) (m + 1)
termination_by m => m
decreasing_by
  · exact Nat.mod_lt n (Nat.succ_pos m)

#eval gcd' 12 18   -- 6
example : total (.node (.node .leaf 1 .leaf) 2 .leaf) = 3 := rfl

end Termination




section PropVsType

def pick (α : Type) [Inhabited α] : α := default

theorem inhabited_nonempty (α : Type) [Inhabited α] : Nonempty α :=
  ⟨default⟩

theorem nonempty_of_nonempty (α : Type) (h : Nonempty α) : Nonempty (α × α) := by
  cases h with
  | intro a => exact ⟨(a, a)⟩

theorem any_two_nonempty_proofs (α : Type) (h₁ h₂ : Nonempty α) : h₁ = h₂ := rfl

end PropVsType





section Subtypes

abbrev Even := {n : Nat // n % 2 = 0}

def double (n : Nat) : Even := ⟨2 * n, by omega⟩

def addEven (a b : Even) : Even :=
  ⟨a.val + b.val, by
    have ha := a.property
    have hb := b.property
    omega⟩

theorem addEven_val (a b : Even) : (addEven a b).val = a.val + b.val := rfl

theorem even_ext (a b : Even) (h : a.val = b.val) : a = b := Subtype.ext h

def halveIfEven (n : Nat) : Option Even :=
  if h : n % 2 = 0 then some ⟨n, h⟩ else none

end Subtypes

-- =============================================================================
-- 4.  A structure with an invariant field                (assignment: queue)
--
-- A fraction whose denominator is never zero.  Every operation that builds one
-- must re-establish that, and there is no way to forget.
-- =============================================================================
section Invariants

structure Fraction where
  num   : Int
  den   : Int
  den_ne : den ≠ 0

def Fraction.value (f : Fraction) : Int := f.num / f.den

/-- Multiplication preserves "denominator non-zero" — and the proof is part of
    the definition, not a comment next to it. -/
def Fraction.mul (a b : Fraction) : Fraction :=
  ⟨a.num * b.num, a.den * b.den, by
    intro h
    cases Int.mul_eq_zero.mp h with
    | inl ha => exact a.den_ne ha
    | inr hb => exact b.den_ne hb⟩

theorem Fraction.mul_num (a b : Fraction) :
    (Fraction.mul a b).num = a.num * b.num := rfl

end Invariants




section TypesThatCompute

def Tuple : List Type → Type
  | []      => Unit
  | t :: ts => t × Tuple ts

def anExample : Tuple [Nat, Bool, String] := (3, true, "hi", ())

theorem tuple_cons (t : Type) (ts : List Type) :
    Tuple (t :: ts) = (t × Tuple ts) := rfl

def tupleAppend : (ts us : List Type) → Tuple ts → Tuple us → Tuple (ts ++ us)
  | [],      _,  _, q => q
  | _ :: ts, us, p, q => (p.1, tupleAppend ts us p.2 q)

end TypesThatCompute

end A2Examples
