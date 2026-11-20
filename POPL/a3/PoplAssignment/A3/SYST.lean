/-

## What is here

* **Steps and reachability** — `Step`, `Reaches` (an inductive closure with
  `single` / `head` / `trans` / `casesHead` and a `Trans` instance for `calc`),
  `Reachable`, `Deterministic`, `Total`, `Deadlock`.
* **Behaviours** — `FiniteBehaviourInit`, `IsInfiniteInternalBehaviourInit` and
  its subtype `InfiniteInternalBehaviourInit`, with the *state view* `r.state`
  and the uniform step lemma `r.step` that removes the `cases n` split repeated
  three times in `System.lean`.
* **Observations** — `externalOutputTrace`, `B_omega_state`, `B_omega`,
  `BehavioralInclusion` (a preorder).
* **Simulation** — `Simulation`, a `structure … : Prop` replacing the
  three-fold conjunction `SIMULATION_RELATION`, closed under `refl` and `comp`,
  and `Simulation.behavioralInclusion`, the port of
  `simulation_implies_behavioral_inclusion`.
* **Composition** — the synchronous product under an interaction predicate,
  with the projections `Composition.fst` / `Composition.snd` on runs.

-/

/-- A **system**: a state type with a start predicate, an input-labelled
transition relation, and an output map (a Moore machine, with the transition
relation left nondeterministic and partial). -/
structure SYST (Inputs States Outputs : Type _) where
  /-- Which states the system is allowed to start in. -/
  isstartState : States → Prop
  /-- `Transition x a x'` : `x` may step to `x'` while consuming input `a`. -/
  Transition : States → Inputs → States → Prop
  /-- The observable output of a state. -/
  OutputMap : States → Outputs

namespace SYST

variable {α α₁ α₂ β β₁ β₂ γ γ₁ γ₂ : Type _}

/-! ## Steps and reachability -/

section Steps
variable (S : SYST α β γ)

/-- `S.Step x y` : *some* input takes `x` to `y`.  The transition relation with
the label forgotten. -/
def Step (x y : β) : Prop := ∃ a, S.Transition x a y

/-- At most one successor, whatever the input. -/
def Deterministic : Prop := ∀ ⦃x a y z⦄, S.Transition x a y → S.Transition x a z → y = z

/-- No transition leaves `x`. -/
def Deadlock (x : β) : Prop := ¬ ∃ a y, S.Transition x a y

/-- Every state has an outgoing transition — the system never blocks. -/
def Total : Prop := ∀ x, ∃ a y, S.Transition x a y

end Steps

/-- Multi-step reachability: the reflexive–transitive closure of `Step`,
grown on the right. -/
inductive Reaches (S : SYST α β γ) (x : β) : β → Prop
  | refl : S.Reaches x x
  | tail {y z} : S.Reaches x y → S.Step y z → S.Reaches x z

namespace Reaches
variable {S : SYST α β γ} {x y z : β}

/-- A single labelled transition reaches. -/
theorem single' {a : α} (h : S.Transition x a y) : S.Reaches x y := .tail .refl ⟨a, h⟩

/-- A single step reaches. -/
theorem single (h : S.Step x y) : S.Reaches x y := .tail .refl h

theorem trans (h₁ : S.Reaches x y) (h₂ : S.Reaches y z) : S.Reaches x z := by
  induction h₂ with
  | refl        => exact h₁
  | tail _ s ih => exact ih.tail s

/-- Prepend a step (head form). -/
theorem head (s : S.Step x y) (h : S.Reaches y z) : S.Reaches x z := trans (single s) h

/-- A reachability is empty, or it starts with a step. -/
theorem casesHead (h : S.Reaches x y) : x = y ∨ ∃ m, S.Step x m ∧ S.Reaches m y := by
  induction h with
  | refl => exact Or.inl rfl
  | @tail u v _ s ih =>
    rcases ih with rfl | ⟨m, hm, hmu⟩
    · exact Or.inr ⟨v, s, .refl⟩
    · exact Or.inr ⟨m, hm, hmu.tail s⟩

end Reaches

/-- `calc` support for reachability chains. -/
instance (S : SYST α β γ) : Trans S.Reaches S.Reaches S.Reaches := ⟨Reaches.trans⟩

/-- `x` is reachable from some start state. -/
def Reachable (S : SYST α β γ) (x : β) : Prop := ∃ x₀, S.isstartState x₀ ∧ S.Reaches x₀ x

/-! ## Finite behaviours

A *finite behaviour from `x`* is a list of `(input, state)` pairs that spells out
a run.-/

/-- `S.FiniteBehaviourInit x path` : `path` is a finite run of `S` starting at `x`,
recorded as the sequence of inputs consumed and states entered. -/
inductive FiniteBehaviourInit {α β γ} (S : SYST α β γ) : β → List (α × β) → Prop where
  | nil {x₀ : β} : S.FiniteBehaviourInit x₀ []
  | step {x : β} {a : α} {x' : β} {path : List (α × β)} :
      S.Transition x a x' → S.FiniteBehaviourInit x' path →
        S.FiniteBehaviourInit x ((a, x') :: path)

namespace FiniteBehaviourInit
variable {S : SYST α β γ} {x x' : β} {a : α} {path : List (α × β)}

/-- The first step of a nonempty finite behaviour. -/
theorem head (h : S.FiniteBehaviourInit x ((a, x') :: path)) : S.Transition x a x' := by
  cases h with | step ht _ => exact ht

/-- What follows the first step is again a finite behaviour. -/
theorem tail (h : S.FiniteBehaviourInit x ((a, x') :: path)) :
    S.FiniteBehaviourInit x' path := by
  cases h with | step _ hp => exact hp

/-- Every state visited by a finite behaviour is reachable from its start. -/
theorem reaches_of_mem (h : S.FiniteBehaviourInit x path) :
    ∀ p ∈ path, S.Reaches x p.2 := by
  induction h with
  | nil => intro p hp; cases hp
  | @step x a x' path ht _ ih =>
    intro p hp
    rcases List.mem_cons.mp hp with rfl | hp
    · exact Reaches.single' ht
    · exact Reaches.head ⟨a, ht⟩ (ih p hp)

end FiniteBehaviourInit

/-! ## Infinite behaviours

An infinite run from `x₀` is a stream `f : Nat → Inputs × States` whose steps chain up.
-/

/-- `f` chains up into an infinite run of `S` out of `x₀`. -/
def IsInfiniteInternalBehaviourInit (S : SYST α β γ) (x₀ : β) (f : Nat → α × β) : Prop :=
  S.Transition x₀ (f 0).1 (f 0).2 ∧ ∀ n, S.Transition (f n).2 (f (n + 1)).1 (f (n + 1)).2

/-- The type of infinite runs of `S` out of `x₀`. -/
def InfiniteInternalBehaviourInit (S : SYST α β γ) (x₀ : β) : Type _ :=
  {f : Nat → α × β // S.IsInfiniteInternalBehaviourInit x₀ f}

namespace InfiniteInternalBehaviourInit
variable {S : SYST α β γ} {x₀ : β} (r : S.InfiniteInternalBehaviourInit x₀)

/-- The state the run occupies at time `n`; `x₀` at time `0`. -/
def state : Nat → β
  | 0 => x₀
  | n + 1 => (r.val n).2

/-- The input the run consumes at time `n`. -/
def input (n : Nat) : α := (r.val n).1

@[simp] theorem state_zero : r.state 0 = x₀ := rfl

@[simp] theorem state_succ (n : Nat) : r.state (n + 1) = (r.val n).2 := rfl

/--
**Every time step is a transition** — uniformly in `n`.
-/
theorem step (n : Nat) : S.Transition (r.state n) (r.input n) (r.state (n + 1)) := by
  cases n with
  | zero   => exact r.property.1
  | succ k => exact r.property.2 k

/-- Consecutive states are related by `Step`. -/
theorem step' (n : Nat) : S.Step (r.state n) (r.state (n + 1)) := ⟨r.input n, r.step n⟩

/-- Every state a run visits is reachable from where it started. -/
theorem reaches (n : Nat) : S.Reaches x₀ (r.state n) := by
  induction n with
  | zero      => exact .refl
  | succ k ih => exact ih.tail (r.step' k)

def shift : S.InfiniteInternalBehaviourInit (r.state 1) :=
  ⟨fun n => r.val (n + 1), r.property.2 0, fun n => r.property.2 (n + 1)⟩

@[simp] theorem shift_val (n : Nat) : r.shift.val n = r.val (n + 1) := rfl

/-- The first `n` steps of a run, as a finite behaviour. -/
def take {S : SYST α β γ} {x₀ : β} (r : S.InfiniteInternalBehaviourInit x₀) :
    Nat → List (α × β)
  | 0 => []
  | n + 1 => r.val 0 :: take r.shift n

/-- Every prefix of an infinite run is a finite behaviour — the bridge between
`FiniteBehaviourInit` and `InfiniteInternalBehaviourInit`. -/
theorem finiteBehaviourInit {S : SYST α β γ} (n : Nat) :
    ∀ {x₀ : β} (r : S.InfiniteInternalBehaviourInit x₀), S.FiniteBehaviourInit x₀ (r.take n) := by
  induction n with
  | zero      => exact fun _ => .nil
  | succ k ih => exact fun r => .step r.property.1 (ih r.shift)

end InfiniteInternalBehaviourInit

/-- A total system never blocks: every state starts an infinite run. -/
theorem nonempty_infiniteInternalBehaviourInit {S : SYST α β γ} (hT : S.Total) (x₀ : β) :
    Nonempty (S.InfiniteInternalBehaviourInit x₀) := by
  classical
  let nextIn : β → α := fun x => Classical.choose (hT x)
  let nextSt : β → β := fun x => Classical.choose (Classical.choose_spec (hT x))
  have hstep : ∀ x, S.Transition x (nextIn x) (nextSt x) := fun x =>
    Classical.choose_spec (Classical.choose_spec (hT x))
  let st : Nat → β := fun n => Nat.rec (motive := fun _ => β) x₀ (fun _ x => nextSt x) n
  exact ⟨⟨fun n => (nextIn (st n), st (n + 1)), hstep x₀, fun n => hstep (st (n + 1))⟩⟩

/-! ## Observable behaviour -/

/-- The infinite output sequence `y₀, y₁, y₂, …` a run is observed to produce.
-/
def externalOutputTrace (S : SYST α β γ) {x₀ : β} (r : S.InfiniteInternalBehaviourInit x₀) :
    Nat → γ := fun n => S.OutputMap (r.state n)

@[simp] theorem externalOutputTrace_apply (S : SYST α β γ) {x₀ : β}
    (r : S.InfiniteInternalBehaviourInit x₀) (n : Nat) :
    S.externalOutputTrace r n = S.OutputMap (r.state n) := rfl

/-- `B^ω(x₀)` — the external behaviours generated from the state `x₀`.
-/
def B_omega_state (S : SYST α β γ) (x₀ : β) (y : Nat → γ) : Prop :=
  ∃ r : S.InfiniteInternalBehaviourInit x₀, y = S.externalOutputTrace r

/-- `B^ω(S)` — all infinite external behaviours of `S`, from all of its start
states. -/
def B_omega (S : SYST α β γ) (y : Nat → γ) : Prop :=
  ∃ x₀, S.isstartState x₀ ∧ S.B_omega_state x₀ y

/-- `B^ω` spelled out, for reading off what a membership proof contains. -/
theorem B_omega_def {S : SYST α β γ} (y : Nat → γ) :
    S.B_omega y ↔
      ∃ x₀, S.isstartState x₀ ∧ ∃ r : S.InfiniteInternalBehaviourInit x₀,
        y = S.externalOutputTrace r := Iff.rfl

/-- `S₁` does nothing `S₂` cannot be observed to do. -/
def BehavioralInclusion (S₁ : SYST α₁ β₁ γ) (S₂ : SYST α₂ β₂ γ) : Prop :=
  ∀ ⦃y⦄, S₁.B_omega y → S₂.B_omega y

namespace BehavioralInclusion
variable {S₁ : SYST α₁ β₁ γ} {S₂ : SYST α₂ β₂ γ}

theorem refl (S : SYST α β γ) : S.BehavioralInclusion S := fun _ h => h

theorem trans {S₃ : SYST α β γ} (h₁ : S₁.BehavioralInclusion S₂)
    (h₂ : S₂.BehavioralInclusion S₃) : S₁.BehavioralInclusion S₃ := fun _ h => h₂ (h₁ h)

/-- Inclusion both ways is equality of observable behaviour. -/
theorem antisymm (h₁ : S₁.BehavioralInclusion S₂) (h₂ : S₂.BehavioralInclusion S₁) :
    S₁.B_omega = S₂.B_omega :=
  funext fun _ => propext ⟨fun h => h₁ h, fun h => h₂ h⟩

end BehavioralInclusion

/-! ## Simulation

`SIMULATION_RELATION` is a three-fold conjunction guarded by a well-formedness
hypothesis, reached as `h.right.right`.  As a `structure … : Prop` the
conjuncts get names, the guard is unnecessary, and the fields are `⦃ ⦄`-bound so
they apply without `@`. -/

/-- `Simulation S₁ S₂ R` : `R` is a simulation of `S₁` **by** `S₂` — every move
of `S₁` is matched by `S₂`, and related states are indistinguishable.
 -/
structure Simulation (S₁ : SYST α₁ β₁ γ) (S₂ : SYST α₂ β₂ γ) (R : β₁ → β₂ → Prop) : Prop where
  /-- Every start state of `S₁` is matched by a start state of `S₂`. -/
  start : ∀ ⦃x₁⦄, S₁.isstartState x₁ → ∃ x₂, S₂.isstartState x₂ ∧ R x₁ x₂
  /-- Related states are observationally equal. -/
  output : ∀ ⦃x₁ x₂⦄, R x₁ x₂ → S₁.OutputMap x₁ = S₂.OutputMap x₂
  /-- Every step of `S₁` is matched by a step of `S₂` into a related state. -/
  step : ∀ ⦃x₁ x₂⦄, R x₁ x₂ → ∀ ⦃a₁ x₁'⦄, S₁.Transition x₁ a₁ x₁' →
    ∃ a₂ x₂', S₂.Transition x₂ a₂ x₂' ∧ R x₁' x₂'

namespace Simulation

/-- Equality is a simulation of a system by itself. -/
theorem refl (S : SYST α β γ) : Simulation S S Eq where
  start := fun _ hx => ⟨_, hx, rfl⟩
  output := fun _ _ h => congrArg S.OutputMap h
  step := fun _ _ h _ _ ht => ⟨_, _, h ▸ ht, rfl⟩

/-- Simulations compose. -/
theorem comp {S₁ : SYST α₁ β₁ γ} {S₂ : SYST α₂ β₂ γ} {S₃ : SYST α β γ}
    {R : β₁ → β₂ → Prop} {Q : β₂ → β → Prop}
    (h₁ : Simulation S₁ S₂ R) (h₂ : Simulation S₂ S₃ Q) :
    Simulation S₁ S₃ (fun x z => ∃ y, R x y ∧ Q y z) where
  start := by
    intro x hx
    obtain ⟨y, hy, hRy⟩ := h₁.start hx
    obtain ⟨z, hz, hQz⟩ := h₂.start hy
    exact ⟨z, hz, y, hRy, hQz⟩
  output := by rintro x z ⟨y, hR, hQ⟩; exact (h₁.output hR).trans (h₂.output hQ)
  step := by
    rintro x z ⟨y, hR, hQ⟩ a x' ht
    obtain ⟨b, y', hy', hR'⟩ := h₁.step hR ht
    obtain ⟨c, z', hz', hQ'⟩ := h₂.step hQ hy'
    exact ⟨c, z', hz', y', hR', hQ'⟩

section Follow

variable {S₁ : SYST α₁ β₁ γ} {S₂ : SYST α₂ β₂ γ} {R : β₁ → β₂ → Prop}

/-- One choice step of the simulating run: from a state of `S₂` related to
`r.state n`, pick an input and a successor matching `r`'s `n`-th step. -/
noncomputable def next (h : Simulation S₁ S₂ R) {x₁₀ : β₁}
    (r : S₁.InfiniteInternalBehaviourInit x₁₀) (n : Nat)
    (p : {x₂ : β₂ // R (r.state n) x₂}) : α₂ × {x₂ : β₂ // R (r.state (n + 1)) x₂} :=
  ⟨Classical.choose (h.step p.2 (r.step n)),
   Classical.choose (Classical.choose_spec (h.step p.2 (r.step n))),
   (Classical.choose_spec (Classical.choose_spec (h.step p.2 (r.step n)))).2⟩

theorem next_transition (h : Simulation S₁ S₂ R) {x₁₀ : β₁}
    (r : S₁.InfiniteInternalBehaviourInit x₁₀) (n : Nat)
    (p : {x₂ : β₂ // R (r.state n) x₂}) :
    S₂.Transition p.1 (h.next r n p).1 (h.next r n p).2.1 :=
  (Classical.choose_spec (Classical.choose_spec (h.step p.2 (r.step n)))).1

/-- The state `S₂` occupies at time `n` while shadowing `r`, carrying its
relatedness proof.  Iterating `next` is the whole of the classical choice the
argument needs -/
noncomputable def follow (h : Simulation S₁ S₂ R) {x₁₀ : β₁}
    (r : S₁.InfiniteInternalBehaviourInit x₁₀) {x₂₀ : β₂} (hR₀ : R x₁₀ x₂₀) :
    (n : Nat) → {x₂ : β₂ // R (r.state n) x₂}
  | 0 => ⟨x₂₀, hR₀⟩
  | n + 1 => (h.next r n (follow h r hR₀ n)).2

/-- The run of `S₂` that shadows `r` step for step. -/
noncomputable def followRun (h : Simulation S₁ S₂ R) {x₁₀ : β₁}
    (r : S₁.InfiniteInternalBehaviourInit x₁₀) {x₂₀ : β₂} (hR₀ : R x₁₀ x₂₀) :
    S₂.InfiniteInternalBehaviourInit x₂₀ :=
  ⟨fun n => ((h.next r n (h.follow r hR₀ n)).1, (h.follow r hR₀ (n + 1)).1),
   h.next_transition r 0 (h.follow r hR₀ 0),
   fun n => h.next_transition r (n + 1) (h.follow r hR₀ (n + 1))⟩

@[simp] theorem followRun_state (h : Simulation S₁ S₂ R) {x₁₀ : β₁}
    (r : S₁.InfiniteInternalBehaviourInit x₁₀) {x₂₀ : β₂} (hR₀ : R x₁₀ x₂₀) (n : Nat) :
    (h.followRun r hR₀).state n = (h.follow r hR₀ n).1 := by
  cases n <;> rfl

/-- The shadowing run is observationally identical to the one it shadows. -/
theorem externalOutputTrace_followRun (h : Simulation S₁ S₂ R) {x₁₀ : β₁}
    (r : S₁.InfiniteInternalBehaviourInit x₁₀) {x₂₀ : β₂} (hR₀ : R x₁₀ x₂₀) :
    S₁.externalOutputTrace r = S₂.externalOutputTrace (h.followRun r hR₀) := by
  funext n
  simpa using h.output (h.follow r hR₀ n).2

/-- **If `S₂` simulates `S₁` then `S₁`'s behaviour is included in `S₂`'s.**
-/
theorem behavioralInclusion (h : Simulation S₁ S₂ R) : S₁.BehavioralInclusion S₂ := by
  rintro y ⟨x₁₀, hstart₁, r, rfl⟩
  obtain ⟨x₂₀, hstart₂, hR₀⟩ := h.start hstart₁
  exact ⟨x₂₀, hstart₂, h.followRun r hR₀, h.externalOutputTrace_followRun r hR₀⟩

end Follow

end Simulation

/-! ## Composition

 -/

def Interacting (I : β₁ → β₂ → α₁ → α₂ → Prop) : Type _ :=
  {p : β₁ × β₂ // ∃ a₁ a₂, I p.1 p.2 a₁ a₂}

/-- The synchronous product of two systems, constrained by an interaction
predicate `I` on (states, inputs). -/
def Composition (S₁ : SYST α₁ β₁ γ₁) (S₂ : SYST α₂ β₂ γ₂) (I : β₁ → β₂ → α₁ → α₂ → Prop) :
    SYST (α₁ × α₂) (Interacting I) (γ₁ × γ₂) where
  isstartState x := S₁.isstartState x.1.1 ∧ S₂.isstartState x.1.2
  Transition x a y :=
    S₁.Transition x.1.1 a.1 y.1.1 ∧ S₂.Transition x.1.2 a.2 y.1.2 ∧ I x.1.1 x.1.2 a.1 a.2
  OutputMap x := (S₁.OutputMap x.1.1, S₂.OutputMap x.1.2)

namespace Composition
variable {S₁ : SYST α₁ β₁ γ₁} {S₂ : SYST α₂ β₂ γ₂} {I : β₁ → β₂ → α₁ → α₂ → Prop}
  {x : Interacting I} (r : (S₁.Composition S₂ I).InfiniteInternalBehaviourInit x)

/-- A run of the composition projects to a run of the left factor. -/
def fst : S₁.InfiniteInternalBehaviourInit x.1.1 :=
  ⟨fun n => ((r.val n).1.1, (r.val n).2.1.1), r.property.1.1, fun n => (r.property.2 n).1⟩

/-- A run of the composition projects to a run of the right factor. -/
def snd : S₂.InfiniteInternalBehaviourInit x.1.2 :=
  ⟨fun n => ((r.val n).1.2, (r.val n).2.1.2), r.property.1.2.1, fun n => (r.property.2 n).2.1⟩

/-- The composition observes exactly the pair of what its factors observe. -/
theorem externalOutputTrace_eq (n : Nat) :
    (S₁.Composition S₂ I).externalOutputTrace r n =
      (S₁.externalOutputTrace (fst r) n, S₂.externalOutputTrace (snd r) n) := by
  cases n <;> rfl

end Composition

/-! ## Notation -/

namespace Notation

/-- `S ⊢ x ⟶[a] y` : `S` may step from `x` to `y` consuming `a`. -/
scoped notation:50 S:51 " ⊢ " x:51 " ⟶[" a "] " y:51 => SYST.Transition S x a y
/-- `S ⊢ x ⟶ y` : `S` may step from `x` to `y` on some input. -/
scoped notation:50 S:51 " ⊢ " x:51 " ⟶ " y:51 => SYST.Step S x y
/-- `S ⊢ x ⟶∗ y` : `y` is reachable from `x` in `S`. -/
scoped notation:50 S:51 " ⊢ " x:51 " ⟶∗ " y:51 => SYST.Reaches S x y
@[inherit_doc SYST.BehavioralInclusion]
scoped infix:50 " ≼ " => SYST.BehavioralInclusion

end Notation

end SYST

/-! ## Aside: a sum of `n` types
 -/

/-- A sum of `n` types presented as a vector of types. -/
def NSum {n : Nat} (types : Fin n → Type _) : Type _ := Σ i : Fin n, types i

/-! ## Worked examples

| system  | states | shape                | `B^ω`            |
| ------- | ------ | -------------------- | ---------------- |
| `One₁`  | `a`    | `a ⟳`                | `{1^ω}`          |
| `One₂`  | `a, b` | `a ⇄ b`              | `{1^ω}`          |
| `Two`   | `a`    | `a ⟳`, output `2`    | `{2^ω}`          |

`One₁` and `One₂` are the `OneStream₁` / `OneStream₂` of `System.lean` with
`String` states replaced by two-element inductive types, so the side goals about
`"a" ≠ "b"` become `decide`.  `Two` is there to check that
`BehavioralInclusion` is not vacuous. -/

namespace Examples
namespace OneStream

open SYST
open scoped SYST.Notation

/-- The one input letter. -/
inductive I | i
  deriving DecidableEq

/-- The one-state carrier. -/
inductive A | a
  deriving DecidableEq

/-- The two-state carrier. -/
inductive B | a | b
  deriving DecidableEq

/-- `1*` — one state with a self-loop, emitting `1` forever.  (`OneStream₁`.) -/
def One₁ : SYST I A Nat where
  isstartState _ := True
  Transition _ _ _ := True
  OutputMap _ := 1

/-- `a → b → a → ⋯` — two states alternating, both emitting `1`.
(`OneStream₂`; on a two-element type "go to the other state" is `x ≠ y`.) -/
def One₂ : SYST I B Nat where
  isstartState x := x = .a
  Transition x _ y := x ≠ y
  OutputMap _ := 1

/-- Same shape as `One₁`, but emitting `2`. -/
def Two : SYST I A Nat where
  isstartState _ := True
  Transition _ _ _ := True
  OutputMap _ := 2

/-- The self-loop run of `One₁`. -/
def loop₁ : One₁.InfiniteInternalBehaviourInit .a := ⟨fun _ => (.i, .a), trivial, fun _ => trivial⟩

/-- The self-loop run of `Two`. -/
def loop₂ : Two.InfiniteInternalBehaviourInit .a := ⟨fun _ => (.i, .a), trivial, fun _ => trivial⟩

/-- Everything is related to everything: the faithful port of `System.lean`'s
`myrel`, which on two-element carriers is total. -/
def myrel {X Y : Type} : X → Y → Prop := fun _ _ => True

/-- `One₂` simulates `One₁`: whatever `One₁` does, `One₂` matches by flipping. -/
theorem sim₁₂ : Simulation One₁ One₂ myrel where
  start := fun _ _ => ⟨.a, rfl, trivial⟩
  output := fun _ _ _ => rfl
  step := by
    rintro _ x₂ - _ _ -
    cases x₂
    · exact ⟨.i, .b, show B.a ≠ B.b by decide, trivial⟩
    · exact ⟨.i, .a, show B.b ≠ B.a by decide, trivial⟩

/-- `One₁` simulates `One₂`: the self-loop matches every flip.
(`SIMULATION_RELATION OneStream₂ OneStream₁ myrel`.) -/
theorem sim₂₁ : Simulation One₂ One₁ myrel where
  start := fun _ _ => ⟨.a, trivial, trivial⟩
  output := fun _ _ _ => rfl
  step := by rintro _ _ - _ _ -; exact ⟨.i, .a, trivial, trivial⟩

/-- The statement left `sorry` in `System.lean`, now a corollary of the
simulation theorem. -/
theorem one₁_le_one₂ : One₁ ≼ One₂ := sim₁₂.behavioralInclusion

theorem one₂_le_one₁ : One₂ ≼ One₁ := sim₂₁.behavioralInclusion

/-- …and so the two systems are observationally the same. -/
theorem one_B_omega_eq : One₁.B_omega = One₂.B_omega :=
  BehavioralInclusion.antisymm one₁_le_one₂ one₂_le_one₁

/-- Both of them observe exactly the constant stream `1^ω`. -/
theorem one₁_B_omega (y : Nat → Nat) : One₁.B_omega y ↔ y = fun _ => 1 := by
  constructor
  · rintro ⟨x₀, -, r, rfl⟩
    exact funext fun _ => rfl
  · rintro rfl
    exact ⟨.a, trivial, loop₁, rfl⟩

theorem two_B_omega (y : Nat → Nat) : Two.B_omega y ↔ y = fun _ => 2 := by
  constructor
  · rintro ⟨x₀, -, r, rfl⟩
    exact funext fun _ => rfl
  · rintro rfl
    exact ⟨.a, trivial, loop₂, rfl⟩

/-- Inclusion has content: a system that says `2` is not a system that says `1`. -/
theorem two_not_le_one₁ : ¬ Two ≼ One₁ := by
  intro h
  have hmem : One₁.B_omega (fun _ => 2) := h ⟨.a, trivial, loop₂, rfl⟩
  exact absurd (congrFun ((one₁_B_omega _).mp hmem) 0) (by decide)

example : One₁.Total := fun _ => ⟨.i, .a, trivial⟩

example : One₁.Deterministic := by intro _ _ y z _ _; cases y; cases z; rfl

example : One₂.Reachable B.b := ⟨.a, rfl, Reaches.single' (a := .i) (show B.a ≠ B.b by decide)⟩

/-- Fixing the system turns reachability into a binary relation, so the `Trans`
instance powers `calc`. -/
local notation:50 x:51 " ⟶∗₂ " y:51 => SYST.Reaches One₂ x y

example : B.a ⟶∗₂ B.a :=
  calc B.a ⟶∗₂ B.b := Reaches.single' (a := .i) (show B.a ≠ B.b by decide)
    _ ⟶∗₂ B.a := Reaches.single' (a := .i) (show B.b ≠ B.a by decide)

end OneStream
end Examples
