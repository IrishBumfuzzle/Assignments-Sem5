/- # Abstract Reduction Systems -/

namespace Reduce

/-! ## Relations and their Closures -/

/-- A binary relation on `A`. -/
@[reducible]
def Rel (A : Type _) := A → A → Prop


/-! ### Structural property classes -/
section
-- if any definitions in this section mention these
-- will add them as arguments in this defs, classes, theorems, etc.
variable {A : Type _} (R : Rel A)
/-- `R` is reflexive. -/
class IsRefl : Prop where
  refl : ∀ a, R a a

/-- `R` is transitive. -/
class IsTrans : Prop where
  trans : ∀ {a b c}, R a b → R b c → R a c

/-- `R` is symmetric. -/
class IsSymm : Prop where
  symm : ∀ {a b}, R a b → R b a

/-- Reflexive + transitive. -/
class IsPreorder : Prop extends IsRefl R, IsTrans R

/-- A symmetric preorder. -/
class IsEquiv : Prop extends IsPreorder R, IsSymm R

/-- Point-free reflexivity. -/
theorem rel_refl (R : Rel A) [IsRefl R] (a : A) : R a a := IsRefl.refl a

/-- Point-free transitivity. -/
theorem rel_trans {R : Rel A} [IsTrans R] {a b c : A} (h₁ : R a b) (h₂ : R b c) : R a c :=
  IsTrans.trans h₁ h₂

/-- Point-free symmetry. -/
theorem rel_symm {R : Rel A} [IsSymm R] {a b : A} (h : R a b) : R b a := IsSymm.symm h

end

/-! ### Closures
Each closure is the least relation of its kind containing `R`. -/

section defs
variable {A : Type _} (R : Rel A)

/-- Reflexive closure `R⁼`. -/
inductive ReflClo : Rel A
  | lift {a b} : R a b → ReflClo a b
  | refl {a}   : ReflClo a a

/-- Transitive closure `R⁺` (grown on the right). -/
inductive TransClo : Rel A
  | lift {a b}   : R a b → TransClo a b
  | tail {a b c} : TransClo a b → R b c → TransClo a c

/-- Symmetric closure `R⇔ = R ∪ R⁻¹`. -/
inductive SymClo : Rel A
  | fwd {a b} : R a b → SymClo a b
  | bwd {a b} : R a b → SymClo b a

/-- Reflexive–transitive closure `R∗` — "many-step reduction". -/
inductive ReflTransClo : Rel A
  | refl {a}     : ReflTransClo a a
  | tail {a b c} : ReflTransClo a b → R b c → ReflTransClo a c

/-- Reflexive–transitive–symmetric closure `R⇔∗` — "conversion". -/
abbrev EquivClo : Rel A := ReflTransClo (SymClo R)

/-- `n`-fold composition of `R`; `n = 0` is equality. -/
def iterate : Nat → Rel A
  | 0     => fun a b => a = b
  | n + 1 => fun a c => ∃ b, R a b ∧ iterate n b c

end defs

/-! ### Embedding `R`, and the instances of each closure -/

section
variable {A : Type _} {R S : Rel A} {a b c : A}

theorem ReflClo.single (h : R a b) : ReflClo R a b := .lift h
theorem TransClo.single (h : R a b) : TransClo R a b := .lift h
theorem SymClo.single (h : R a b) : SymClo R a b := .fwd h
theorem ReflTransClo.single (h : R a b) : ReflTransClo R a b := .tail .refl h
theorem EquivClo.single (h : R a b) : EquivClo R a b := .tail .refl (.fwd h)

theorem TransClo.trans (h₁ : TransClo R a b) (h₂ : TransClo R b c) : TransClo R a c := by
  induction h₂ with
  | lift r      => exact h₁.tail r
  | tail _ r ih => exact (ih h₁).tail r

theorem SymClo.symm (h : SymClo R a b) : SymClo R b a := by
  cases h with
  | fwd r => exact .bwd r
  | bwd r => exact .fwd r

theorem TransClo.casesHead (h : TransClo R a b) : ∃ m, R a m ∧ ReflTransClo R m b := by
  induction h with
  | lift r      => exact ⟨_, r, .refl⟩
  | tail _ r ih => obtain ⟨m, hm, hmb⟩ := ih; exact ⟨m, hm, hmb.tail r⟩

theorem ReflTransClo.trans (h₁ : ReflTransClo R a b) (h₂ : ReflTransClo R b c) :
    ReflTransClo R a c := by
  induction h₂ with
  | refl        => exact h₁
  | tail _ r ih => exact (ih h₁).tail r

/-- Prepend a step (head form). -/
theorem ReflTransClo.head (r : R a b) (h : ReflTransClo R b c) : ReflTransClo R a c :=
  ReflTransClo.trans (.single r) h

/-- A reduction is empty, or it starts with a step. -/
theorem ReflTransClo.casesHead (h : ReflTransClo R a b) :
    a = b ∨ ∃ m, R a m ∧ ReflTransClo R m b := by
  induction h with
  | refl => exact Or.inl rfl
  | @tail a x b _ r ih =>
    rcases ih with rfl | ⟨m, hm, hmx⟩
    · exact Or.inr ⟨b, r, .refl⟩
    · exact Or.inr ⟨m, hm, hmx.tail r⟩

/-- Monotonicity in the relation. -/
theorem ReflTransClo.mono (h : ∀ {x y}, R x y → S x y) (hab : ReflTransClo R a b) :
    ReflTransClo S a b := by
  induction hab with
  | refl        => exact .refl
  | tail _ r ih => exact ih.tail (h r)

theorem TransClo.mono (h : ∀ {x y}, R x y → S x y) (hab : TransClo R a b) :
    TransClo S a b := by
  induction hab with
  | lift r      => exact .lift (h r)
  | tail _ r ih => exact ih.tail (h r)

/-- The closure of a symmetric relation is symmetric. -/
theorem ReflTransClo.symm [IsSymm S] (h : ReflTransClo S a b) : ReflTransClo S b a := by
  induction h with
  | refl        => exact .refl
  | tail _ r ih => exact ReflTransClo.trans (.single (rel_symm r)) ih

/-- Every reduction lifts to a conversion. -/
theorem ReflTransClo.toEquiv (h : ReflTransClo R a b) : EquivClo R a b :=
  h.mono (fun r => SymClo.fwd r)

/-- Lift a reduction through an `R`-homomorphism context `f`. -/
theorem ReflTransClo.congr (f : A → A) (hf : ∀ {x y}, R x y → R (f x) (f y))
    {a b : A} (h : ReflTransClo R a b) : ReflTransClo R (f a) (f b) := by
  induction h with
  | refl        => exact .refl
  | tail _ r ih => exact ih.tail (hf r)

instance (R : Rel A) : IsRefl (ReflClo R) := ⟨fun _ => .refl⟩
instance (R : Rel A) : IsTrans (TransClo R) := ⟨TransClo.trans⟩
instance (R : Rel A) : IsSymm (SymClo R) := ⟨SymClo.symm⟩

instance (R : Rel A) : IsPreorder (ReflTransClo R) where
  refl _ := .refl
  trans := ReflTransClo.trans

instance (S : Rel A) [IsSymm S] : IsEquiv (ReflTransClo S) where
  refl _ := .refl
  trans := ReflTransClo.trans
  symm := ReflTransClo.symm

example (R : Rel A) : IsEquiv (EquivClo R) := inferInstance

/-- `calc` support for the closures and mixed step / multi-step chains. -/
instance (R : Rel A) : Trans (ReflTransClo R) (ReflTransClo R) (ReflTransClo R) :=
  ⟨ReflTransClo.trans⟩
instance (R : Rel A) : Trans (TransClo R) (TransClo R) (TransClo R) := ⟨TransClo.trans⟩
instance (R : Rel A) : Trans R (ReflTransClo R) (ReflTransClo R) := ⟨ReflTransClo.head⟩
instance (R : Rel A) : Trans (ReflTransClo R) R (ReflTransClo R) := ⟨fun h r => h.tail r⟩

end

/-! ### Universal properties

To send a closure of `R` into `S` it suffices to send `R` into `S`, *provided*
`S` already carries the matching instance. -/

section
variable {A : Type _} {R S : Rel A} {a b : A}

theorem ReflClo.rec_le [IsRefl S] (h : ∀ {x y}, R x y → S x y)
    (hab : ReflClo R a b) : S a b := by
  cases hab with
  | lift r => exact h r
  | refl   => exact rel_refl S _

theorem TransClo.rec_le [IsTrans S] (h : ∀ {x y}, R x y → S x y)
    (hab : TransClo R a b) : S a b := by
  induction hab with
  | lift r      => exact h r
  | tail _ r ih => exact rel_trans ih (h r)

theorem SymClo.rec_le [IsSymm S] (h : ∀ {x y}, R x y → S x y)
    (hab : SymClo R a b) : S a b := by
  cases hab with
  | fwd r => exact h r
  | bwd r => exact rel_symm (h r)

theorem ReflTransClo.rec_le [IsPreorder S] (h : ∀ {x y}, R x y → S x y)
    (hab : ReflTransClo R a b) : S a b := by
  induction hab with
  | refl        => exact rel_refl S _
  | tail _ r ih => exact rel_trans ih (h r)

theorem EquivClo.rec_le [IsEquiv S] (h : ∀ {x y}, R x y → S x y)
    (hab : EquivClo R a b) : S a b :=
  ReflTransClo.rec_le (S := S) (fun hs => SymClo.rec_le (S := S) h hs) hab

end

/-! ### ARS properties, in `namespace Rel` for dot notation -/

namespace Rel
variable {A : Type _} (R : Rel A)

/-- Some step applies to `b`. -/
def Reducible (b : A) : Prop := ∃ c, R b c

/-- No step applies to `b`. -/
def NormalForm (b : A) : Prop := ¬ Reducible R b

/-- `n` is a normal form *of* `a`: reachable from `a` and irreducible. -/
def NormalFormOf (a n : A) : Prop := ReflTransClo R a n ∧ NormalForm R n

/-- `b` and `c` have a common reduct (`b ↓ c`). -/
def Joinable (b c : A) : Prop := ∃ d, ReflTransClo R b d ∧ ReflTransClo R c d

/-- Every fork of reductions can be joined. -/
def Confluent : Prop :=
  ∀ ⦃a b c⦄, ReflTransClo R a b → ReflTransClo R a c → Joinable R b c

/-- One branch of the fork is a single step. -/
def SemiConfluent : Prop :=
  ∀ ⦃a b c⦄, R a b → ReflTransClo R a c → Joinable R b c

/-- Forks of *single* steps can be joined ("local" / "weak" confluence). -/
def LocallyConfluent : Prop :=
  ∀ ⦃a b c⦄, R a b → R a c → Joinable R b c

/-- Forks of single steps join *by single steps* (the "diamond"). -/
def Diamond : Prop := ∀ ⦃a b c⦄, R a b → R a c → ∃ d, R b d ∧ R c d

/-- Convertible terms are joinable. -/
def ChurchRosser : Prop := ∀ ⦃a b⦄, EquivClo R a b → Joinable R a b

/-- At most one step from each term. -/
def Deterministic : Prop := ∀ ⦃a b c⦄, R a b → R a c → b = c

/-- `a` has *some* normal form. -/
def Normalizing (a : A) : Prop := ∃ n, NormalFormOf R a n

/-- Strong normalization at `a`: accessibility of the flipped relation. -/
def SN (a : A) : Prop := Acc (fun x y => R y x) a

/-- Every term is `SN`. -/
def StronglyNormalizing : Prop := ∀ a, SN R a

/-- No infinite forward reduction sequence `f 0 ⟶ f 1 ⟶ ⋯`.
¬ ∃ f : Nat → A, ∀ n, R (f n) (f (n + 1))
-/
def Terminating : Prop := ¬ ∃ f : Nat → A, ∀ n, R (f n) (f (n + 1))
-- def Terminating' : Prop := ∀ f : Nat → A, ∀ n, R (f n) (f (n + 1)) → False

/-- Well-founded induction over one-step reducts. -/
def WFInduction : Prop :=
  ∀ P : A → Prop, (∀ a, (∀ b, R a b → P b) → P a) → ∀ a, P a

/-- Well-founded induction with the hypothesis over `⟶⁺` reducts. -/
def WFInductionStrong : Prop :=
  ∀ P : A → Prop, (∀ a, (∀ b, TransClo R a b → P b) → P a) → ∀ a, P a

/-- Every term has a normal form. -/
def WeaklyNormalizing : Prop := ∀ a, Normalizing R a

/-- Normal forms, when they exist, are unique. -/
def UniqueNormalForms : Prop :=
  ∀ ⦃a n₁ n₂⦄, NormalFormOf R a n₁ → NormalFormOf R a n₂ → n₁ = n₂

/-- Terminating *and* confluent — the systems that compute a canonical value. -/
structure Convergent : Prop where
  terminating : Terminating R
  confluent   : Confluent R

end Rel

/-! ## Layer 1 theorems — the classical results, dot-chainable -/

namespace Rel
variable {A : Type _} {R : Rel A}

theorem Joinable.refl (a : A) : Joinable R a a := ⟨a, .refl, .refl⟩
theorem Joinable.symm {b c : A} : Joinable R b c → Joinable R c b
  | ⟨d, h₁, h₂⟩ => ⟨d, h₂, h₁⟩

/-- A normal form reduces to nothing but itself. -/
theorem NormalForm.rtc_eq {n b : A} (hn : NormalForm R n) (h : ReflTransClo R n b) :
    n = b := by
  rcases h.casesHead with rfl | ⟨m, hstep, _⟩
  · rfl
  · exact absurd ⟨m, hstep⟩ hn

/-! ### Confluence = semi-confluence = Church–Rosser -/

theorem Confluent.semi (hc : Confluent R) : SemiConfluent R :=
  fun _ _ _ hab hac => hc (.single hab) hac

theorem SemiConfluent.confluent (hs : SemiConfluent R) : Confluent R := by
  intro a b c hab
  induction hab with
  | refl => exact fun hac => ⟨c, hac, .refl⟩
  | @tail a b' b _ r ih =>
    intro hac
    obtain ⟨d, hb'd, hcd⟩ := ih hac
    obtain ⟨e, hbe, hde⟩ := hs r hb'd
    exact ⟨e, hbe, hcd.trans hde⟩

theorem Confluent.churchRosser (hc : Confluent R) : ChurchRosser R := by
  intro a b h
  induction h with
  | refl => exact Joinable.refl _
  | @tail a x b _ s ih =>
    obtain ⟨d, had, hxd⟩ := ih
    cases s with
    | fwd r => obtain ⟨e, hbe, hde⟩ := hc.semi r hxd; exact ⟨e, had.trans hde, hbe⟩
    | bwd r => exact ⟨d, had, ReflTransClo.head r hxd⟩

theorem ChurchRosser.confluent (hcr : ChurchRosser R) : Confluent R :=
  fun _ _ _ hab hac => hcr ((ReflTransClo.symm hab.toEquiv).trans hac.toEquiv)

theorem confluent_iff_churchRosser : Confluent R ↔ ChurchRosser R :=
  ⟨Confluent.churchRosser, ChurchRosser.confluent⟩

theorem confluent_iff_semiConfluent : Confluent R ↔ SemiConfluent R :=
  ⟨Confluent.semi, SemiConfluent.confluent⟩

/-! ### Confluence ⇒ unique normal forms -/

theorem Confluent.uniqueNormalForms (hc : Confluent R) : UniqueNormalForms R := by
  rintro a n₁ n₂ ⟨h₁, hn₁⟩ ⟨h₂, hn₂⟩
  obtain ⟨d, hd₁, hd₂⟩ := hc h₁ h₂
  exact (hn₁.rtc_eq hd₁).trans (hn₂.rtc_eq hd₂).symm

/-! ### Determinism ⇒ confluence -/

theorem Deterministic.semiConfluent (hd : Deterministic R) : SemiConfluent R := by
  intro a b c hab hac
  rcases hac.casesHead with rfl | ⟨m, hRm, hmc⟩
  · exact ⟨b, .refl, .single hab⟩
  · cases hd hab hRm; exact ⟨c, hmc, .refl⟩

theorem Deterministic.confluent (hd : Deterministic R) : Confluent R :=
  hd.semiConfluent.confluent

/-! ### The diamond property ⇒ confluence -/

theorem Diamond.strip (h : Diamond R) {a c : A} (hac : ReflTransClo R a c) :
    ∀ {b}, R a b → ∃ d, ReflTransClo R b d ∧ R c d := by
  induction hac with
  | refl               => exact fun hab => ⟨_, .refl, hab⟩
  | @tail a c' c _ r ih =>
    intro b hab
    obtain ⟨d', hbd', hc'd'⟩ := ih hab
    obtain ⟨e, hce, hd'e⟩ := h r hc'd'
    exact ⟨e, hbd'.tail hd'e, hce⟩

theorem Diamond.confluent (h : Diamond R) : Confluent R := by
  intro a b c hab
  induction hab with
  | refl               => exact fun hac => ⟨c, hac, .refl⟩
  | @tail a b' b _ r ih =>
    intro hac
    obtain ⟨d, hb'd, hcd⟩ := ih hac
    obtain ⟨e, hbe, hde⟩ := h.strip hb'd r
    exact ⟨e, hbe, hcd.tail hde⟩

/-! ### Termination = strong normalization = well-founded induction -/

theorem StronglyNormalizing.induction (hsn : StronglyNormalizing R) {P : A → Prop}
    (step : ∀ a, (∀ b, R a b → P b) → P a) (a : A) : P a := by
  have h := hsn a
  induction h with
  | intro x _ ih => exact step x ih

theorem StronglyNormalizing.wfInduction (hsn : StronglyNormalizing R) : WFInduction R :=
  fun _ step a => hsn.induction step a

theorem WFInduction.strong (h : WFInduction R) : WFInductionStrong R := by
  intro P hstep
  have hQ : ∀ a, ∀ b, ReflTransClo R a b → P b :=
    h (fun a => ∀ b, ReflTransClo R a b → P b) fun a ih b hab => by
      rcases hab.casesHead with rfl | ⟨m, hm, hmb⟩
      · exact hstep a fun c hc =>
          match hc.casesHead with | ⟨k, hk, hkc⟩ => ih k hk c hkc
      · exact ih m hm b hmb
  exact fun a => hQ a a .refl

theorem WFInductionStrong.weak (h : WFInductionStrong R) : WFInduction R :=
  fun P step => h P fun a ih => step a fun b hb => ih b (.lift hb)

theorem StronglyNormalizing.of_wfInduction (h : WFInduction R) : StronglyNormalizing R :=
  h (SN R) fun a ih => Acc.intro a fun b hb => ih b hb

theorem StronglyNormalizing.terminating (hsn : StronglyNormalizing R) : Terminating R := by
  rintro ⟨f, hf⟩
  suffices h : ∀ a, ∀ n, f n ≠ a from h (f 0) 0 rfl
  intro a
  induction a using hsn.induction with
  | _ a ih =>
    intro n hn
    exact ih (f (n + 1)) (by rw [← hn]; exact hf n) (n + 1) rfl

theorem StronglyNormalizing.of_terminating (h : Terminating R) : StronglyNormalizing R := by
  intro a
  refine Classical.byContradiction fun ha => ?_
  have hstep : ∀ x, ¬ Acc (fun x y => R y x) x →
      ∃ y, R x y ∧ ¬ Acc (fun x y => R y x) y := fun x hx =>
    Classical.byContradiction fun hcon =>
      hx (Acc.intro x fun y hy =>
        Classical.byContradiction fun hy' => hcon ⟨y, hy, hy'⟩)
  let c : Nat → {x : A // ¬ Acc (fun x y => R y x) x} := fun n =>
    Nat.rec (motive := fun _ => {x : A // ¬ Acc (fun x y => R y x) x}) ⟨a, ha⟩
      (fun _ p => ⟨Classical.choose (hstep p.1 p.2),
                   (Classical.choose_spec (hstep p.1 p.2)).2⟩) n
  refine absurd ⟨fun n => (c n).1, fun n => ?_⟩ h
  show R (c n).1 (Classical.choose (hstep (c n).1 (c n).2))
  exact (Classical.choose_spec (hstep (c n).1 (c n).2)).1

theorem stronglyNormalizing_iff_terminating : StronglyNormalizing R ↔ Terminating R :=
  ⟨StronglyNormalizing.terminating, StronglyNormalizing.of_terminating⟩

theorem stronglyNormalizing_iff_wfInduction : StronglyNormalizing R ↔ WFInduction R :=
  ⟨StronglyNormalizing.wfInduction, StronglyNormalizing.of_wfInduction⟩

theorem stronglyNormalizing_iff_wfInductionStrong :
    StronglyNormalizing R ↔ WFInductionStrong R :=
  ⟨fun h => h.wfInduction.strong, fun h => .of_wfInduction h.weak⟩

/-! ### Termination = well-foundedness, straight from `Acc`

The same equivalence as `stronglyNormalizing_iff_terminating`, but proved
directly against core Lean's `WellFounded`/`Acc`, without going through
`StronglyNormalizing`/`SN`. -/

theorem terminating_of_wellFounded (hwf : WellFounded (fun x y => R y x)) :
    Terminating R := by
  rintro ⟨f, hf⟩
  suffices h : ∀ a, ∀ n, f n ≠ a from h (f 0) 0 rfl
  intro a
  induction (hwf.apply a) with
  | intro x _ ih =>
    intro n hn
    exact ih (f (n + 1)) (by rw [← hn]; exact hf n) (n + 1) rfl

theorem wellFounded_of_terminating (h : Terminating R) :
    WellFounded (fun x y => R y x) :=
  ⟨fun a => by
    refine Classical.byContradiction fun ha => ?_
    have hstep : ∀ x, ¬ Acc (fun x y => R y x) x →
        ∃ y, R x y ∧ ¬ Acc (fun x y => R y x) y := fun x hx =>
      Classical.byContradiction fun hcon =>
        hx (Acc.intro x fun y hy =>
          Classical.byContradiction fun hy' => hcon ⟨y, hy, hy'⟩)
    let c : Nat → {x : A // ¬ Acc (fun x y => R y x) x} := fun n =>
      Nat.rec (motive := fun _ => {x : A // ¬ Acc (fun x y => R y x) x}) ⟨a, ha⟩
        (fun _ p => ⟨Classical.choose (hstep p.1 p.2),
                     (Classical.choose_spec (hstep p.1 p.2)).2⟩) n
    refine absurd ⟨fun n => (c n).1, fun n => ?_⟩ h
    show R (c n).1 (Classical.choose (hstep (c n).1 (c n).2))
    exact (Classical.choose_spec (hstep (c n).1 (c n).2)).1⟩

theorem terminating_iff_wellFounded :
    Terminating R ↔ WellFounded (fun x y => R y x) :=
  ⟨wellFounded_of_terminating, terminating_of_wellFounded⟩

/-- No infinite strictly-decreasing sequence of naturals: an instance of
`terminating_of_wellFounded` at `Nat.lt_wfRel.wf`, since a `<`-descending
sequence is exactly a `Terminating`-violating chain for `fun a b => b < a`. -/
theorem Nat.not_infinite_descent (sequence : Nat → Nat)
    (strictly_decreasing : ∀ n, sequence (n + 1) < sequence n) : False :=
  terminating_of_wellFounded (R := fun a b => b < a) Nat.lt_wfRel.wf
    ⟨sequence, strictly_decreasing⟩

/-- A strictly decreasing measure `μ : α → ℕ` forces termination: an infinite
chain would push `μ` into an infinite descent, which `ℕ` cannot support. -/
theorem terminating_by_measure (μ : A → Nat)
    (h_measure : ∀ {a b}, R a b → μ b < μ a) : Terminating R := by
  rintro ⟨chain, is_chain⟩
  exact Nat.not_infinite_descent (fun n => μ (chain n)) (fun n => h_measure (is_chain n))


theorem stronglyNormalizing_of_measure (μ : A → Nat)
    (hμ : ∀ {a b}, R a b → μ b < μ a) : StronglyNormalizing R := by
  have key : ∀ n a, μ a < n → SN R a := by
    intro n
    induction n with
    | zero      => intro a ha; omega
    | succ n ih => exact fun a ha => ⟨a, fun b hb => ih b (by have := hμ hb; omega)⟩
  exact fun a => key (μ a + 1) a (by omega)

theorem SN.normalizing {a : A} (h : SN R a) : Normalizing R a := by
  induction h with
  | intro a _ ih =>
    by_cases hr : Reducible R a
    · obtain ⟨a', ha'⟩ := hr
      obtain ⟨n, hn, hnf⟩ := ih a' ha'
      exact ⟨n, (ReflTransClo.single ha').trans hn, hnf⟩
    · exact ⟨a, .refl, hr⟩

theorem StronglyNormalizing.weaklyNormalizing (hsn : StronglyNormalizing R) :
    WeaklyNormalizing R := fun a => (hsn a).normalizing

/-- Well-founded induction from `Terminating`, choice turns
a `P`-failure at `a` into an infinite `R`-sequence of failures, contradicting
`Terminating`. -/
theorem Terminating.induction (hterm : Terminating R) {P : A → Prop}
    (step : ∀ a, (∀ b, R a b → P b) → P a) (a : A) : P a := by
  refine Classical.byContradiction fun ha => ?_
  have hstep : ∀ x, ¬ P x → ∃ y, R x y ∧ ¬ P y := fun x hx =>
    Classical.byContradiction fun hcon =>
      hx (step x fun y hy => Classical.byContradiction fun hy' => hcon ⟨y, hy, hy'⟩)
  let c : Nat → {x : A // ¬ P x} := fun n =>
    Nat.rec (motive := fun _ => {x : A // ¬ P x}) ⟨a, ha⟩
      (fun _ p => ⟨Classical.choose (hstep p.1 p.2),
                   (Classical.choose_spec (hstep p.1 p.2)).2⟩) n
  exact absurd ⟨fun n => (c n).1, fun n =>
    (Classical.choose_spec (hstep (c n).1 (c n).2)).1⟩ hterm

theorem Terminating.weaklyNormalizing (hterm : Terminating R) : WeaklyNormalizing R := by
  intro a
  induction a using hterm.induction with
  | _ a ih =>
    by_cases hr : Reducible R a
    · obtain ⟨a', ha'⟩ := hr
      obtain ⟨n, hn, hnf⟩ := ih a' ha'
      exact ⟨n, (ReflTransClo.single ha').trans hn, hnf⟩
    · exact ⟨a, .refl, hr⟩

/-! ### Newman's Lemma -/

theorem Newman (hterm : Terminating R) (hloc : LocallyConfluent R) :
    Confluent R := by
  intro a
  induction a using hterm.induction with
  | _ a ih =>
    intro b c hab hac
    rcases hab.casesHead with rfl | ⟨a₁, ha1, ha1b⟩
    · exact ⟨c, hac, .refl⟩
    rcases hac.casesHead with rfl | ⟨a₂, ha2, ha2c⟩
    · exact ⟨b, .refl, hab⟩
    obtain ⟨d, ha1d, ha2d⟩ := hloc ha1 ha2
    obtain ⟨e, hbe, hde⟩ := ih a₁ ha1 ha1b ha1d
    obtain ⟨f, hcf, hef⟩ := ih a₂ ha2 ha2c (ha2d.trans hde)
    exact ⟨f, hbe.trans hef, hcf⟩

/-! ### Consequences of convergence -/

theorem Convergent.churchRosser (h : Convergent R) : ChurchRosser R :=
  h.confluent.churchRosser

theorem Convergent.uniqueNormalForms (h : Convergent R) : UniqueNormalForms R :=
  h.confluent.uniqueNormalForms

theorem Convergent.weaklyNormalizing (h : Convergent R) : WeaklyNormalizing R :=
  h.terminating.weaklyNormalizing

/-- In a convergent system, every term has exactly one normal form. -/
theorem Convergent.exists_unique_nf (h : Convergent R) (a : A) :
    ∃ n, NormalFormOf R a n ∧ ∀ m, NormalFormOf R a m → m = n := by
  obtain ⟨n, hn⟩ := h.weaklyNormalizing a
  exact ⟨n, hn, fun m hm => h.uniqueNormalForms hm hn⟩

end Rel

/-! ## Layer 2 — the `Reduction` class -/

/-- A type with a distinguished one-step reduction, written `a ⟶ b`. -/
class Reduction (A : Type _) where
  /-- The one-step reduction relation. -/
  Step : Rel A

/-- Name the ambient reduction as a term, so `(theReduction A).Confluent` and
    `¬ (theReduction A).Confluent` typecheck without `‹Reduction A›`. -/
@[reducible] def theReduction (A : Type _) [r : Reduction A] : Reduction A := r

namespace Reduction

/-! The properties again, as `abbrev`s delegating to Layer 1.  Because they are
`abbrev`s, `(h : reduction.Confluent).churchRosser` reaches the `Rel.*` lemmas
directly — no wrapper theorems needed. -/

variable {A : Type _}

@[inherit_doc Rel.Reducible]
abbrev Reducible (self : Reduction A) (b : A) : Prop := Rel.Reducible self.Step b
@[inherit_doc Rel.NormalForm]
abbrev NormalForm (self : Reduction A) (b : A) : Prop := Rel.NormalForm self.Step b
@[inherit_doc Rel.NormalFormOf]
abbrev NormalFormOf (self : Reduction A) (a n : A) : Prop := Rel.NormalFormOf self.Step a n
@[inherit_doc Rel.Joinable]
abbrev Joinable (self : Reduction A) (b c : A) : Prop := Rel.Joinable self.Step b c
@[inherit_doc Rel.Confluent]
abbrev Confluent (self : Reduction A) : Prop := Rel.Confluent self.Step
@[inherit_doc Rel.SemiConfluent]
abbrev SemiConfluent (self : Reduction A) : Prop := Rel.SemiConfluent self.Step
@[inherit_doc Rel.LocallyConfluent]
abbrev LocallyConfluent (self : Reduction A) : Prop := Rel.LocallyConfluent self.Step
@[inherit_doc Rel.Diamond]
abbrev Diamond (self : Reduction A) : Prop := Rel.Diamond self.Step
@[inherit_doc Rel.ChurchRosser]
abbrev ChurchRosser (self : Reduction A) : Prop := Rel.ChurchRosser self.Step
@[inherit_doc Rel.Deterministic]
abbrev Deterministic (self : Reduction A) : Prop := Rel.Deterministic self.Step
@[inherit_doc Rel.SN]
abbrev SN (self : Reduction A) (a : A) : Prop := Rel.SN self.Step a
@[inherit_doc Rel.StronglyNormalizing]
abbrev StronglyNormalizing (self : Reduction A) : Prop := Rel.StronglyNormalizing self.Step
@[inherit_doc Rel.Terminating]
abbrev Terminating (self : Reduction A) : Prop := Rel.Terminating self.Step
@[inherit_doc Rel.WeaklyNormalizing]
abbrev WeaklyNormalizing (self : Reduction A) : Prop := Rel.WeaklyNormalizing self.Step
@[inherit_doc Rel.UniqueNormalForms]
abbrev UniqueNormalForms (self : Reduction A) : Prop := Rel.UniqueNormalForms self.Step
@[inherit_doc Rel.WFInduction]
abbrev WFInduction (self : Reduction A) : Prop := Rel.WFInduction self.Step
@[inherit_doc Rel.Convergent]
abbrev Convergent (self : Reduction A) : Prop := Rel.Convergent self.Step

/-! ### Notation -/

namespace Notation

@[inherit_doc Reduction.Step]
scoped infix:50 " ⟶ "  => Reduction.Step
scoped infix:50 " ⟵ "  => fun a b => Reduction.Step b a
scoped infix:50 " ⟶⁼ " => ReflClo Reduction.Step
scoped infix:50 " ⟶⁺ " => TransClo Reduction.Step
scoped infix:50 " ⟶∗ " => ReflTransClo Reduction.Step
scoped infix:50 " ⟷ "  => SymClo Reduction.Step
scoped infix:50 " ⟷∗ " => EquivClo Reduction.Step
scoped notation:50 a:51 " ⟶^[" n "] " b:51 => Reduce.iterate Reduction.Step n a b
/-- `a ↓ b` : `a` and `b` reduce to a common term. -/
scoped infix:50 " ↓ " => fun a b =>
  ∃ c, ReflTransClo Reduction.Step a c ∧ ReflTransClo Reduction.Step b c
/-- `a ↑ b` : `a` and `b` have a common ancestor. -/
scoped infix:50 " ↑ " => fun a b =>
  ∃ c, ReflTransClo Reduction.Step c a ∧ ReflTransClo Reduction.Step c b

end Notation

end Reduction

/-! ## Layer 3 — property typeclasses on the carrier

Attach a property to `A` the mathlib way.  Derived `instance`s below make
instance resolution derive the consequences. -/

/-- `A`'s reduction is confluent. -/
class IsConfluent (A : Type _) [Reduction A] : Prop where
  confluent : (theReduction A).Confluent

/-- `A`'s reduction is locally confluent. -/
class IsLocallyConfluent (A : Type _) [Reduction A] : Prop where
  locallyConfluent : (theReduction A).LocallyConfluent

/-- `A`'s reduction has the diamond property. -/
class IsDiamond (A : Type _) [Reduction A] : Prop where
  diamond : (theReduction A).Diamond

/-- `A`'s reduction is deterministic. -/
class IsDeterministic (A : Type _) [Reduction A] : Prop where
  deterministic : (theReduction A).Deterministic

/-- `A`'s reduction is strongly normalizing / terminating. -/
class IsTerminating (A : Type _) [Reduction A] : Prop where
  terminating : (theReduction A).Terminating

/-- `A`'s reduction has the Church–Rosser property. -/
class IsChurchRosser (A : Type _) [Reduction A] : Prop where
  churchRosser : (theReduction A).ChurchRosser

/-- `A`'s reduction has unique normal forms. -/
class HasUniqueNormalForms (A : Type _) [Reduction A] : Prop where
  uniqueNormalForms : (theReduction A).UniqueNormalForms

/-- `A`'s reduction is convergent: terminating and confluent. -/
class IsConvergent (A : Type _) [Reduction A] : Prop extends
  IsTerminating A, IsConfluent A

section
variable {A : Type _} [Reduction A]

instance [IsDiamond A] : IsConfluent A := ⟨IsDiamond.diamond.confluent⟩
instance [IsDeterministic A] : IsConfluent A := ⟨IsDeterministic.deterministic.confluent⟩
instance [IsConfluent A] : IsChurchRosser A := ⟨IsConfluent.confluent.churchRosser⟩
instance [IsConfluent A] : HasUniqueNormalForms A := ⟨IsConfluent.confluent.uniqueNormalForms⟩

/-- Newman's Lemma, as an instance: terminating + locally confluent ⇒ confluent. -/
instance [IsTerminating A] [IsLocallyConfluent A] : IsConfluent A :=
  ⟨Rel.Newman IsTerminating.terminating IsLocallyConfluent.locallyConfluent⟩

instance [IsTerminating A] [IsConfluent A] : IsConvergent A where

/-- In a convergent carrier, every term has a unique normal form. -/
theorem IsConvergent.exists_unique_nf [IsConvergent A] (a : A) :
    ∃ n, (theReduction A).NormalFormOf a n ∧
      ∀ m, (theReduction A).NormalFormOf a m → m = n :=
  Rel.Convergent.exists_unique_nf ⟨IsTerminating.terminating, IsConfluent.confluent⟩ a

end

/-! ### Sanity checks: every spelling the design promises -/

section
variable {A : Type _} [reduction : Reduction A]
open scoped Reduction.Notation

example (a : A) : a ⟶∗ a := ReflTransClo.refl
example {a b : A} (h : a ⟶ b) : a ⟶∗ b := ReflTransClo.single h
example {a b : A} (h : a ⟶ b) : a ⟷∗ b := (ReflTransClo.single h).toEquiv

-- `reduction.Confluent`, `Reduction.Confluent reduction`, `¬ reduction.Confluent`
example : reduction.Confluent → reduction.ChurchRosser := fun h => h.churchRosser
example : Reduction.Confluent reduction ↔ reduction.ChurchRosser :=
  Rel.confluent_iff_churchRosser
example (h : ¬ reduction.Confluent) : ¬ Reduction.Confluent reduction := h
example : reduction.Deterministic → reduction.Confluent := fun h => h.confluent

-- `calc` mixing `⟶` and `⟶∗`
example {a b c d : A} (h₁ : a ⟶ b) (h₂ : b ⟶∗ c) (h₃ : c ⟶ d) : a ⟶∗ d :=
  calc a ⟶ b  := h₁
    _  ⟶∗ c   := h₂
    _  ⟶ d    := h₃


-- Layer 3 derivations by instance search
example [IsDeterministic A] : IsConfluent A := inferInstance
example [IsDeterministic A] : HasUniqueNormalForms A := inferInstance
example [IsTerminating A] [IsLocallyConfluent A] : IsConfluent A := inferInstance
example [IsTerminating A] [IsDeterministic A] : IsConvergent A := inferInstance

end

/-! ## Worked examples

One small reduction system per corner of the classification below.
`Det` = deterministic, `SN` = strongly normalizing /
terminating, `WN` = weakly normalizing (every term has a normal form),
`LC` = locally confluent, `CR` = confluent, `UNF` = unique normal forms.

| # | system                          | Det | SN | WN | LC | CR | UNF | confluence via        |
|---|---------------------------------|-----|----|----|----|----|-----|-----------------------|
| 1 | `Empty`   — no steps            | ✓   | ✓  | ✓  | ✓  | ✓  | ✓   | determinism           |
| 2 | `Pred`    — `n+1 ⟶ n`           | ✓   | ✓  | ✓  | ✓  | ✓  | ✓   | determinism           |
| 3 | `Stuck`   — `wrap val ⟶ val`    | ✓   | ✓  | ✓  | ✓  | ✓  | ✓   | determinism †         |
| 4 | `Arith`   — `e + e`             | ✗   | ✓  | ✓  | ✓  | ✓  | ✓   | Newman                |
| 5 | `Fork`    — `b ⟵ a ⟶ c`         | ✗   | ✓  | ✓  | ✗  | ✗  | ✗   | —                     |
| 6 | `NewmanCex` — `0 ⟵ 1 ⇄ 2 ⟶ 3`   | ✗   | ✗  | ✓  | ✓  | ✗  | ✗   | — ‡                   |
| 7 | `WeakNotStrong` — `a ⟳, a ⟶ b`  | ✗   | ✗  | ✓  | ✓  | ✓  | ✓   | semi-confluence       |
| 8 | `Loop`    — `a ⟳`               | ✓   | ✗  | ✗  | ✓  | ✓  | ✓ * | determinism           |
| 9 | `Comm`    — `x ⊕ y ⟶ y ⊕ x`     | ✓   | ✗  | ✗  | ✓  | ✓  | ✓ * | determinism           |
|10 | `CL`      — combinators `S K I` | ✗   | ✗  | ✗  | ✓  | ✓  | ✓   | parallel reduction ⁂  |

† `Stuck` shows `NormalForm ⊋ values`: `wrap bad` and `bad` are irreducible but
  are not the value `val`.
‡ `NewmanCex` is locally confluent yet **not** confluent — the standard witness
  that Newman's Lemma genuinely needs termination.
\* vacuously — no term has a normal form, so the `UNF` quantifier is empty.
⁂ CL's confluence needs the Tait–Martin-Löf argument; only the negative facts
  (non-termination) are formalized here.
§ `ProofSystem` models tactic proof search: it diverges, gets stuck, and offers
  real choices, so every positive property fails — but `reaches_nil_sound` shows
  that a state reducing to `[]` is genuinely derivable in natural deduction. -/

namespace Examples
open scoped Reduction.Notation

/-! ### 1. The empty ARS: no steps, so (vacuously) everything holds. -/
namespace Empty

inductive E | pt deriving DecidableEq

inductive Step : Rel E

instance : Reduction E := ⟨Step⟩

theorem deterministic : Step.Deterministic := by intro a b c h; cases h
theorem terminating : Step.Terminating :=
  Rel.terminating_by_measure (fun _ => 0) (by intro a b h; cases h)
theorem all_normal (x : E) : Step.NormalForm x := by rintro ⟨c, h⟩; cases h

instance : IsDeterministic E := ⟨deterministic⟩
instance : IsTerminating E := ⟨terminating⟩

example : IsConvergent E := inferInstance

end Empty

/-! ### 5. A fork that cannot be joined: `b ⟵ a ⟶ c`, distinct normal forms. -/
namespace Fork

inductive V | a | b | c deriving DecidableEq
open V

inductive Step : Rel V
  | ab : Step a b
  | ac : Step a c

instance : Reduction V := ⟨Step⟩

theorem b_nf : Step.NormalForm b := by rintro ⟨_, h⟩; cases h
theorem c_nf : Step.NormalForm c := by rintro ⟨_, h⟩; cases h

def μ : V → Nat | .a => 1 | _ => 0

theorem terminating : Step.Terminating :=
  Rel.terminating_by_measure μ (by intro x y h; cases h <;> decide)

instance : IsTerminating V := ⟨terminating⟩

theorem not_uniqueNormalForms : ¬ (theReduction V).UniqueNormalForms := fun h =>
  absurd (h ⟨.single Step.ab, b_nf⟩ ⟨.single Step.ac, c_nf⟩) (by decide)

/-- Contrapositive of `Confluent.uniqueNormalForms`. -/
theorem not_confluent : ¬ (theReduction V).Confluent := fun h =>
  not_uniqueNormalForms h.uniqueNormalForms

theorem not_locallyConfluent : ¬ (theReduction V).LocallyConfluent := by
  intro h
  obtain ⟨d, hbd, hcd⟩ := h Step.ab Step.ac
  exact absurd ((b_nf.rtc_eq hbd).trans (c_nf.rtc_eq hcd).symm) (by decide)

end Fork

/-! ### 6. Hindley's counterexample: locally confluent but not confluent.

```
      0 ⟵ 1 ⇄ 2 ⟶ 3        (0 and 3 are normal)
```
Non-terminating (`1 ⇄ 2`), so Newman does not apply — and indeed `1 ⟶∗ 0` and
`1 ⟶∗ 3` cannot be joined. -/
namespace NewmanCex

inductive N4 | n0 | n1 | n2 | n3 deriving DecidableEq
open N4

inductive Step : Rel N4
  | e10 : Step n1 n0
  | e12 : Step n1 n2
  | e21 : Step n2 n1
  | e23 : Step n2 n3

instance : Reduction N4 := ⟨Step⟩

theorem n0_nf : Step.NormalForm n0 := by rintro ⟨c, h⟩; cases h
theorem n3_nf : Step.NormalForm n3 := by rintro ⟨c, h⟩; cases h

theorem locallyConfluent : Step.LocallyConfluent := by
  intro x y z hxy hxz
  cases hxy <;> cases hxz <;>
    first
      | exact Rel.Joinable.refl _
      | exact ⟨n0, .refl, ReflTransClo.head Step.e21 (.single Step.e10)⟩
      | exact ⟨n0, ReflTransClo.head Step.e21 (.single Step.e10), .refl⟩
      | exact ⟨n3, ReflTransClo.head Step.e12 (.single Step.e23), .refl⟩
      | exact ⟨n3, .refl, ReflTransClo.head Step.e12 (.single Step.e23)⟩

instance : IsLocallyConfluent N4 := ⟨locallyConfluent⟩

theorem not_terminating : ¬ Step.Terminating := by
  intro hterm
  have key : ∀ t, t = n1 ∨ t = n2 → False := by
    intro t
    induction t using hterm.induction with
    | _ t ih =>
      rintro (rfl | rfl)
      · exact ih n2 Step.e12 (.inr rfl)
      · exact ih n1 Step.e21 (.inl rfl)
  exact key n1 (.inl rfl)

/-- Locally confluent, but the fork `0 ⟵∗ 1 ⟶∗ 3` has no common reduct. -/
theorem not_confluent : ¬ Step.Confluent := by
  intro h
  obtain ⟨d, h1, h2⟩ :=
    h (.single Step.e10) (ReflTransClo.head Step.e12 (.single Step.e23))
  exact absurd ((n0_nf.rtc_eq h1).trans (n3_nf.rtc_eq h2).symm) (by decide)

end NewmanCex

/-! ### 7. Weakly but not strongly normalizing, yet confluent.

`a ⟳` and `a ⟶ b` with `b` normal.  A term can diverge (`a ⟶ a ⟶ ⋯`) but also
always *can* reach the normal form `b`, and the system is confluent. -/
namespace WeakNotStrong

inductive W2 | a | b deriving DecidableEq
open W2

inductive Step : Rel W2
  | aa : Step a a
  | ab : Step a b

instance : Reduction W2 := ⟨Step⟩

theorem b_nf : Step.NormalForm b := by rintro ⟨c, h⟩; cases h

theorem not_deterministic : ¬ Step.Deterministic := fun h =>
  absurd (h Step.aa Step.ab) (by decide)

theorem not_terminating : ¬ Step.Terminating := by
  intro hterm
  have key : ∀ t, t = a → False := by
    intro t
    induction t using hterm.induction with
    | _ t ih => rintro rfl; exact ih a Step.aa rfl
  exact key a rfl

theorem weaklyNormalizing : Step.WeaklyNormalizing := by
  intro x
  cases x with
  | a => exact ⟨b, .single Step.ab, b_nf⟩
  | b => exact ⟨b, .refl, b_nf⟩

/-- Only `a` and `b` are reachable from `a`. -/
theorem reach {s x : W2} (h : ReflTransClo Step s x) : s = a → x = a ∨ x = b := by
  induction h with
  | refl => exact fun hs => .inl hs
  | @tail _ y x _ r ih =>
    intro hs
    rcases ih hs with rfl | rfl
    · cases r with
      | aa => exact .inl rfl
      | ab => exact .inr rfl
    · cases r

theorem semiConfluent : Step.SemiConfluent := by
  intro s t u hst hsu
  cases hst with
  | aa =>
    rcases reach hsu rfl with rfl | rfl
    · exact ⟨a, .refl, hsu⟩
    · exact ⟨b, .single Step.ab, .refl⟩
  | ab =>
    rcases reach hsu rfl with rfl | rfl
    · exact ⟨b, .refl, .single Step.ab⟩
    · exact ⟨b, .refl, .refl⟩

instance : IsConfluent W2 := ⟨semiConfluent.confluent⟩

-- confluence ⇒ unique normal forms, by search
example : HasUniqueNormalForms W2 := inferInstance

end WeakNotStrong

/-! ### 8. A single self-loop `a ⟳`: deterministic (hence confluent), but no
    term has a normal form. -/
namespace Loop

inductive U | u deriving DecidableEq
open U

inductive Step : Rel U
  | uu : Step u u

instance : Reduction U := ⟨Step⟩

theorem deterministic : Step.Deterministic := by
  intro x y z hy hz; cases hy; cases hz; rfl

instance : IsDeterministic U := ⟨deterministic⟩

example : IsConfluent U := inferInstance

theorem not_terminating : ¬ Step.Terminating := by
  intro hterm
  have key : ∀ t : U, False := by
    intro t
    induction t using hterm.induction with
    | _ t ih => cases t; exact ih u Step.uu
  exact key u

theorem no_normalForm : ¬ Step.WeaklyNormalizing := by
  intro h
  obtain ⟨n, _, hnf⟩ := h u
  cases n
  exact hnf ⟨u, Step.uu⟩

end Loop

/-! ### 2. Predecessor on `ℕ`: `n+1 ⟶ n`.  Deterministic, hence convergent. -/
namespace Pred

/-- `Step n m` means `n = m + 1`. -/
def Step : Rel Nat := fun n m => n = m + 1

instance : Reduction Nat := ⟨Step⟩

theorem deterministic : Step.Deterministic := by
  intro a b c hb hc; simp only [Step] at hb hc; omega

theorem terminating : Step.Terminating :=
  Rel.terminating_by_measure (fun n => n)
    (by intro a b h; simp only [Step] at h; omega)

instance : IsDeterministic Nat := ⟨deterministic⟩
instance : IsTerminating Nat := ⟨terminating⟩

-- `IsConfluent Nat` and `IsConvergent Nat` now come for free.
example : IsConvergent Nat := inferInstance

theorem zero_nf : Step.NormalForm 0 := by rintro ⟨c, h⟩; simp only [Step] at h; omega

theorem toZero : ∀ n, ReflTransClo Step n 0
  | 0     => .refl
  | n + 1 => ReflTransClo.head (rfl : n + 1 = n + 1) (toZero n)

theorem convergent : Step.Convergent := ⟨terminating, deterministic.confluent⟩

/-- Every number's unique normal form is `0`. -/
example (n : Nat) : ∃ m, Step.NormalFormOf n m ∧ ∀ m', Step.NormalFormOf n m' → m' = m :=
  ⟨0, ⟨toZero n, zero_nf⟩,
   fun _ hm => convergent.uniqueNormalForms hm ⟨toZero n, zero_nf⟩⟩

end Pred

/-! ### 4. Arithmetic `e + e`: non-deterministic, terminating, locally confluent
    ⇒ confluent by Newman (fired as an instance). -/
namespace Arith

inductive Expr | lit : Nat → Expr | add : Expr → Expr → Expr
  deriving DecidableEq
open Expr

inductive Step : Rel Expr
  | plus  {m n}    : Step (add (lit m) (lit n)) (lit (m + n))
  | left  {e e' f} : Step e e' → Step (add e f) (add e' f)
  | right {e f f'} : Step f f' → Step (add e f) (add e f')

instance : Reduction Expr := ⟨Step⟩

def size : Expr → Nat
  | lit _   => 0
  | add e f => size e + size f + 1

theorem step_size : ∀ {e e'}, Step e e' → size e' < size e := by
  intro e e' h; induction h <;> simp only [size] <;> omega

theorem terminating : Step.Terminating :=
  Rel.terminating_by_measure size step_size

instance : IsTerminating Expr := ⟨terminating⟩

theorem lit_or_reducible : ∀ e, (∃ n, e = lit n) ∨ Step.Reducible e
  | lit n   => .inl ⟨n, rfl⟩
  | add e f => .inr <| by
    rcases lit_or_reducible e with ⟨m, rfl⟩ | ⟨e', he⟩
    · rcases lit_or_reducible f with ⟨n, rfl⟩ | ⟨f', hf⟩
      · exact ⟨lit (m + n), Step.plus⟩
      · exact ⟨add (lit m) f', Step.right hf⟩
    · exact ⟨add e' f, Step.left he⟩

theorem nf_iff {e : Expr} : Step.NormalForm e ↔ ∃ n, e = lit n := by
  refine ⟨fun h => (lit_or_reducible e).resolve_right h, ?_⟩
  rintro ⟨n, rfl⟩ ⟨c, h⟩; cases h

theorem star_left {e e' f : Expr} (h : ReflTransClo Step e e') :
    ReflTransClo Step (add e f) (add e' f) :=
  ReflTransClo.congr (add · f) (fun r => Step.left r) h
theorem star_right {e f f' : Expr} (h : ReflTransClo Step f f') :
    ReflTransClo Step (add e f) (add e f') :=
  ReflTransClo.congr (add e ·) (fun r => Step.right r) h

theorem locallyConfluent : Step.LocallyConfluent := by
  intro a b c hb
  induction hb generalizing c with
  | plus =>
    intro hc; cases hc with
    | plus => exact Rel.Joinable.refl _
    | left h => cases h
    | right h => cases h
  | @left e e₁ f he ih =>
    intro hc; cases hc with
    | plus => cases he
    | @left _ e₂ _ he₂ => obtain ⟨d, h₁, h₂⟩ := ih he₂; exact ⟨add d f, star_left h₁, star_left h₂⟩
    | @right _ _ f₂ hf₂ => exact ⟨add e₁ f₂, .single (Step.right hf₂), .single (Step.left he)⟩
  | @right e f f₁ hf ih =>
    intro hc; cases hc with
    | plus => cases hf
    | @left _ e₂ _ he₂ => exact ⟨add e₂ f₁, .single (Step.left he₂), .single (Step.right hf)⟩
    | @right _ _ f₂ hf₂ => obtain ⟨d, h₁, h₂⟩ := ih hf₂; exact ⟨add e d, star_right h₁, star_right h₂⟩

instance : IsLocallyConfluent Expr := ⟨locallyConfluent⟩

-- terminating + locally confluent ⇒ confluent ⇒ convergent, all by search
example : IsConvergent Expr := inferInstance

/-- `(1 + 2) + (3 + 4) ⟶∗ 10`. -/
example : add (add (lit 1) (lit 2)) (add (lit 3) (lit 4)) ⟶∗ lit 10 :=
  calc add (add (lit 1) (lit 2)) (add (lit 3) (lit 4))
        ⟶∗ add (lit 3) (add (lit 3) (lit 4)) := .single (Step.left Step.plus)
    _   ⟶  add (lit 3) (lit 7)               := Step.right Step.plus
    _   ⟶  lit 10                            := Step.plus

end Arith

/-! ### 3. Stuck terms: `NormalForm` is strictly bigger than "value".

`wrap val ⟶ val`, plus a dead constant `bad`.  Deterministic, terminating and
confluent, but `bad` and `wrap bad` are irreducible without being the value
`val` — the abstract shape of "`5 / 0` is stuck". -/
namespace Stuck

inductive T | val | bad | wrap : T → T deriving DecidableEq
open T

inductive Step : Rel T
  | unwrap        : Step (wrap val) val
  | inWrap {e e'} : Step e e' → Step (wrap e) (wrap e')

instance : Reduction T := ⟨Step⟩

def size : T → Nat
  | val    => 0
  | bad    => 0
  | wrap e => size e + 1

theorem step_size : ∀ {e e'}, Step e e' → size e' < size e := by
  intro e e' h; induction h <;> simp only [size] <;> omega

theorem terminating : Step.Terminating :=
  Rel.terminating_by_measure size step_size

theorem deterministic : Step.Deterministic := by
  intro a b c hb hc
  induction hb generalizing c with
  | unwrap =>
    cases hc with
    | unwrap   => rfl
    | inWrap h => cases h
  | @inWrap e e' he ih =>
    cases hc with
    | unwrap        => cases he
    | @inWrap _ c' h => exact congrArg wrap (ih h)

instance : IsDeterministic T := ⟨deterministic⟩
instance : IsTerminating T := ⟨terminating⟩

example : IsConvergent T := inferInstance

/-- `bad` is irreducible… -/
theorem bad_nf : Step.NormalForm bad := by rintro ⟨c, h⟩; cases h
/-- …and so is `wrap bad`… -/
theorem wrap_bad_nf : Step.NormalForm (wrap bad) := by
  rintro ⟨c, h⟩; cases h with | inWrap h => cases h
/-- …but neither is the value `val`. -/
theorem wrap_bad_stuck : wrap bad ≠ val := by decide

/-- `wrap bad` is its own normal form, and it is not `val`. -/
example : Step.NormalFormOf (wrap bad) (wrap bad) ∧ wrap bad ≠ val :=
  ⟨⟨.refl, wrap_bad_nf⟩, wrap_bad_stuck⟩

end Stuck

/-! ### 10. Combinatory logic (SKI): confluent but non-terminating. -/
namespace CL

inductive Tm | S | K | I | app : Tm → Tm → Tm
  deriving DecidableEq
open Tm

inductive Step : Rel Tm
  | redI {x}     : Step (app I x) x
  | redK {x y}   : Step (app (app K x) y) x
  | redS {x y z} : Step (app (app (app S x) y) z) (app (app x z) (app y z))
  | appL {a a' b} : Step a a' → Step (app a b) (app a' b)
  | appR {a b b'} : Step b b' → Step (app a b) (app a b')

instance : Reduction Tm := ⟨Step⟩

/-- `S K K` behaves as the identity. -/
theorem SKK (x : Tm) : app (app (app S K) K) x ⟶∗ x :=
  ReflTransClo.head Step.redS (.single Step.redK)

abbrev SII : Tm := app (app S I) I
abbrev Ω   : Tm := app SII SII
abbrev t₁  : Tm := app (app I SII) (app I SII)
abbrev t₂  : Tm := app SII (app I SII)

theorem cycle₁ : Step Ω t₁  := Step.redS
theorem cycle₂ : Step t₁ t₂ := Step.appL Step.redI
theorem cycle₃ : Step t₂ Ω  := Step.appR Step.redI

/-- `Ω` sits on a 3-cycle, so SKI does not terminate. -/
theorem not_terminating : ¬ Step.Terminating := by
  intro hterm
  have key : ∀ t, t = Ω ∨ t = t₁ ∨ t = t₂ → False := by
    intro t
    induction t using hterm.induction with
    | _ t ih =>
      rintro (rfl | rfl | rfl)
      · exact ih t₁ cycle₁ (.inr (.inl rfl))
      · exact ih t₂ cycle₂ (.inr (.inr rfl))
      · exact ih Ω  cycle₃ (.inl rfl)
  exact key Ω (.inl rfl)

end CL

/-! ### 9. Commutativity as a rewrite rule: deterministic (confluent), never
    terminating, and no compound term has a normal form. -/
namespace Comm

inductive Tm | atom : Nat → Tm | op : Tm → Tm → Tm
  deriving DecidableEq
open Tm

inductive Step : Rel Tm
  | swap {a b} : Step (op a b) (op b a)

instance : Reduction Tm := ⟨Step⟩

theorem deterministic : Step.Deterministic := by
  intro x y z hy hz; cases hy; cases hz; rfl

instance : IsDeterministic Tm := ⟨deterministic⟩

-- deterministic ⇒ confluent, by search
example : IsConfluent Tm := inferInstance

theorem not_terminating : ¬ Step.Terminating := by
  intro hterm
  have key : ∀ t, ∀ a b, t = op a b → False := by
    intro t
    induction t using hterm.induction with
    | _ t ih => rintro a b rfl; exact ih (op b a) Step.swap b a rfl
  exact key (op (atom 0) (atom 1)) _ _ rfl

/-- Every term reachable from an `op` is again an `op`, hence reducible. -/
theorem reachable_op {s t : Tm} (h : ReflTransClo Step s t) :
    (∃ x y, s = op x y) → ∃ x y, t = op x y := by
  induction h with
  | refl        => exact id
  | tail _ r ih => intro hs; obtain ⟨x, y, rfl⟩ := ih hs; cases r; exact ⟨_, _, rfl⟩

theorem op_not_normalizing (a b : Tm) : ¬ Step.Normalizing (op a b) := by
  rintro ⟨n, hn, hnf⟩
  obtain ⟨x, y, rfl⟩ := reachable_op hn ⟨a, b, rfl⟩
  exact hnf ⟨op y x, Step.swap⟩

end Comm

end Examples

end Reduce
