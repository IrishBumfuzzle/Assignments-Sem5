#set document(title: "Assignment 2 — Proofs as Programs", author: "CS1.402 PoPL")
#set page(paper: "a4", margin: (x: 2.2cm, y: 2.0cm), numbering: "1 / 1")
#set text(font: ("Liberation Serif", "DejaVu Serif"), size: 10.2pt)
#set par(justify: true, leading: 0.62em)
#show heading: set block(above: 1.25em, below: 0.65em)
#show raw.where(block: false): it => box(
  fill: rgb("#f2f0ee"), inset: (x: 3pt, y: 0pt), outset: (y: 3pt),
  radius: 2pt, text(font: "DejaVu Sans Mono", size: 0.88em, it))
#show raw.where(block: true): it => block(
  fill: rgb("#f7f6f4"), stroke: (left: 2pt + rgb("#b9b2a8")),
  inset: (x: 8pt, y: 7pt), radius: 2pt, width: 100%,
  text(font: "DejaVu Sans Mono", size: 0.84em, it))

#let box-note(title, body, color: rgb("#6a4c93")) = block(
  width: 100%, inset: 9pt, radius: 3pt, stroke: 0.6pt + color,
  fill: color.lighten(93%), above: 1.0em, below: 1.0em,
  [#text(weight: "bold", fill: color, title) \ #body])
#let pts(n) = text(fill: rgb("#7a5c00"), weight: "bold", size: 0.9em, [#n pts])

#align(center)[
  #text(size: 17pt, weight: "bold")[Assignment 2: Proofs as Programs]
  #v(-0.3em)
  #text(size: 12.5pt)[Termination, List Induction, Logic & Types, Refinement Types]
  #v(0.2em)
  #text(size: 9.5pt)[
    CS1.402 Principles of Programming Languages · PoPL 2026-Monsoon · IIIT-H \
    75 points (machine-checked) · #strong[≈ 10 hours]
  ]
]
#v(0.3em)
#line(length: 100%, stroke: 0.5pt)

Assignment 1 focused on constructing functional programs in Lean. Assignment 2 shifts focus to formal verification: writing total functions, specifying custom termination measures, performing list induction, and verifying properties using dependent and refinement types.

#box-note("Before you start")[
  You can reference `A2/Examples.lean` for sample proofs and techniques.
]

= What you submit

`A2/A2.lean` is provided as a skeleton where signatures and theorem statements are already given. Replace each `sorry` with valid Lean code, and #strong[change nothing before the `:=`].

Do not edit `A1/A1Solution.lean`, `.github/`, or `tests/`.

= Part A: Termination is part of your program #h(1fr) #pts(17)

In Lean, total recursive functions require a proof of termination showing that recursive calls decrease according to a well-founded relation.

+ *Non-structural iteration (`myRange`):* `myRange (s e : Int)` counts toward `e` from either direction. Provide an appropriate `termination_by` measure expression.
+ *Merge sort termination (`msort` & `merge`):* `merge` and `msort` operate on dynamically computed list slices. Provide the necessary `decreasing_by` proofs demonstrating measure reduction.
+ *Fuel-bounded functions (`collatz`):* Model functions with unknown termination bounds by taking an explicit `fuel` parameter, returning `Option Nat` to represent exhaustion.

= Part B: Structural Induction on Lists #h(1fr) #pts(25)

Lists are inductive data structures defined by `[]` and `cons`. Prove structural properties of recursive operations using the `induction` tactic.

+ *Length Additivity (`myLength_append`):*\ Prove by list induction that `myLength (xs ++ ys) = myLength xs + myLength ys`. #pts(8)
+ *Duplication Length (`myLength_dupli`):*\ Prove by list induction that `myLength (dupli l) = 2 * myLength l`. #pts(9)
+ *Reversal Distributivity (`myReverse_append`):*\ Prove by list induction that `myReverse (xs ++ ys) = myReverse ys ++ myReverse xs`. #pts(8)

= Part C: `Prop` and `Type` are different #h(1fr) #pts(18)

Lean distinguishes data computational types (`Type`) from evidence-only propositions (`Prop`).

+ *Constructive vs. Classical Existence (`Σ` vs `∃`):*
  - Implement `witness` to extract data from dependent pairs `Σ n : Nat, PLift (3 < n)`.
  - Prove `sigmaToExists` by converting data tuples into existential propositions.
  - Prove `witnessClassical_spec` for classical extraction via `witnessClassical`.
+ *Proof Irrelevance:* Prove `proofIrrelevance` (`h₁ = h₂` for `p : Prop`), prove `twoProofsAgree`, and contrast with `dataIsRelevant` for `Type`.
+ *Sums vs. Disjunctions (`Sum` vs `Or`):* Implement `sumSwap` for computational data variants `α ⊕ β → β ⊕ α`, prove logical symmetry `orSwap`, and complete `orElimToProp`.
+ *Dependent Conditionals:* Complete `safeGet` for bounded indexing, implement `lookup` using dependent `if h : c then ... else ...`, and prove `lookup_of_lt`.

= Part D: Refinement Types #h(1fr) #pts(15)

A refinement type `{x : α // P x}` pairs a underlying value with a proof asserting an invariant.

+ *Invariant-Guaranteed Non-Empty Lists (`NEList`):*
  - Define `nehead` and `nelast` to extract the head and last elements of `NEList α`.
  - Define `neappend` showing that appending to a non-empty list preserves non-emptiness.
  - Prove `nehead_cons` verifying correct head extraction.


= Submission Rules & Constraints

Keep the provided definitions. Do not rename existing declarations; you may add local helper functions if needed.

*Tactics:* Only `sorry`, `admit`, `stop`, and `native_decide` are rejected.

*Search tactics:* `exact?`, `apply?`, `simp?`, `rw?`, and `termination_by?` are encouraged while developing, but *must be removed* before final submission.

#box-note("Partial marks policy", color: rgb("#a33"))[
  Code that fails to compile scores zero for the whole file. If stuck, leave `sorry` as a placeholder to ensure compilation. Partial marks will be awarded.
]
