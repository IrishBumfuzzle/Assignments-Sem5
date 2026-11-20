#import "@preview/fletcher:0.5.8" as fletcher: diagram, node, edge
#import "@preview/curryst:0.5.1": rule, prooftree

#set document(title: "Assignment 3 - Reduction Systems & Simulation", author: "CS1.402 PoPL")
#set page(paper: "a4", margin: (x: 2.2cm, y: 2.0cm), numbering: "1 / 1")
#set text(font: ("Liberation Serif"), size: 10.2pt)
#set par(justify: true, leading: 0.62em)
#show heading: set block(above: 1.25em, below: 0.65em)
#show figure.caption: set text(size: 9pt)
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

// ---- helpers for rules and diagrams ----------------------------------------
#let nm(s) = text(font: "DejaVu Sans Mono", size: 7.5pt, fill: rgb("#555"), s)
#let rules(..rs) = align(center, block(above: 0.9em, below: 0.9em, grid(
  columns: rs.pos().len(), column-gutter: 2.0em, align: bottom,
  ..rs.pos().map(prooftree))))
#let figcap(body) = align(center, text(size: 9pt, style: "italic", body))

#let c-left = rgb("#2b6cb0")
#let c-down = rgb("#c05621")
#let c-acc  = rgb("#6a4c93")

// term syntax of the boolean language
#let tru = $mono("tru")$
#let fls = $mono("fls")$
#let ite(c, a, b) = $mono("if") #h(0.25em) #c #h(0.25em) mono("then") #h(0.25em) #a #h(0.25em) mono("else") #h(0.25em) #b$
#let vtrue = $sans("true")$
#let vfalse = $sans("false")$

#align(center)[
  #text(size: 17pt, weight: "bold")[Assignment 3: Reduction Systems & Simulation]
  #v(-0.3em)
  #text(size: 12.5pt)[Termination, Confluence, Proof Search, Behavioural Equivalence]
  #v(0.2em)
  #text(size: 9.5pt)[
    CS1.402 Principles of Programming Languages · PoPL 2026-Monsoon · IIIT-H \
    75 points (machine-checked) · #strong[≈ 15 hours]
  ]
]
#v(0.3em)
#line(length: 100%, stroke: 0.5pt)

An *abstract reduction system* (ARS) is just a relation `a ⟶ b`, and questions like "does evaluation always finish?" or "does the order of evaluation matter?" are investigated via the properties of _termination_ and _confluence_. You will be proving properties about Abstract Reduction Systems and Labelled Transition Systems.

#box-note("Before you start")[
  Read `A3/ARS.lean` and `A3/SYST.lean`. Both contain the definitions you need _and_ worked examples (`Pred`, `Arith`, `Stuck`, `WeakNotStrong`, `OneStream`, …) whose proofs resemble the ones asked for here.
]

= What you submit

`A3/A3.lean` is provided as a skeleton where signatures and theorem statements are already given. Replace each `sorry` with valid Lean code, and #strong[change nothing before the `:=`] (for `D1`/`D2`, fill in the `start`, `output`, `step` fields).

Do not edit `A3/ARS.lean`, `A3/SYST.lean`, `.github/`.


// =============================================================================
= Part A: A reduction system on the grid #h(1fr) #pts(15)

On `ℕ × ℕ`, every point may walk one unit left or one unit down:

#rules(
  rule(name: nm("left"), $(i + 1, j) ⟶ (i, j)$),
  rule(name: nm("down"), $(i, j + 1) ⟶ (i, j)$),
)

#let grid-ars = {
  let N = 4
  let nodes = ()
  let edges = ()
  for i in range(N) {
    for j in range(N) {
      let origin = i == 0 and j == 0
      nodes.push(node((i, -j), text(size: 8pt, $(#i, #j)$),
        stroke: if origin { 0.9pt + c-acc } else { 0.5pt + gray },
        fill: if origin { c-acc.lighten(88%) } else { white },
        extrude: if origin { (0, -2.2) } else { (0,) }))
      if i > 0 { edges.push(edge((i, -j), (i - 1, -j), "-|>", stroke: 0.7pt + c-left)) }
      if j > 0 { edges.push(edge((i, -j), (i, -(j - 1)), "-|>", stroke: 0.7pt + c-down)) }
    }
  }
  for j in range(N) {
    nodes.push(node((N, -j), $dots.c$, stroke: none))
    edges.push(edge((N, -j), (N - 1, -j), "-|>", stroke: (paint: c-left, thickness: 0.7pt, dash: "dotted")))
  }
  for i in range(N) {
    nodes.push(node((i, -N), $dots.v$, stroke: none))
    edges.push(edge((i, -N), (i, -(N - 1)), "-|>", stroke: (paint: c-down, thickness: 0.7pt, dash: "dotted")))
  }
  diagram(spacing: (2.4em, 1.25em), node-inset: 3pt, node-corner-radius: 3pt, ..nodes, ..edges)
}

#block(breakable: false, width: 100%)[
#align(center, grid-ars)
#figcap[
  The grid ARS. #text(fill: c-left)[Horizontal arrows] are `left` steps, #text(fill: c-down)[vertical arrows] are `down` steps.
]]

== Prove the following
+ *Termination (`IsTerminating`):* Prove Termination . #pts(4)

+ *Non-determinism (`not_deterministic`):* exhibit a point with two distinct successors. #pts(2)
+ *Normal forms (`normalForm_iff`):* the only normal form is `(0, 0)`. #pts(3)
+ *Reachability (`toOrigin`):* every `(i, j) ⟶∗ (0, 0)`. #pts(2)
+ *Confluence (`Confluent`):* Prove that the ARS is confluent. (Hint: Use Newman's Lemma) #pts(4)

// =============================================================================
= Part B: A boolean / `if` language #h(1fr) #pts(20)

*Terms.* Expressions (`Cond.Exp`) are generated by the grammar

$ e, f, a, b ::= tru | fls | not e | e and f | ite(e, a, b) $

where $not e$ is `notE e`, $e and f$ is `andE e f` and $ite(e, a, b)$ is `iteE e a b`.

*Reductions* Term reductions (`Cond.Step`) are governed by the following rules.

#rules(
  rule(name: nm("notT"), $not tru ⟶ fls$),
  rule(name: nm("notF"), $not fls ⟶ tru$),
  rule(name: nm("andT"), $tru and x ⟶ x$),
  rule(name: nm("andF"), $fls and x ⟶ fls$),
)
#rules(
  rule(name: nm("iteT"), $ite(tru, a, b) ⟶ a$),
  rule(name: nm("iteF"), $ite(fls, a, b) ⟶ b$),
)
#rules(
  rule(name: nm("inNot"), $not e ⟶ not e'$, $e ⟶ e'$),
  rule(name: nm("inAnd"), $e and f ⟶ e' and f$, $e ⟶ e'$),
  rule(name: nm("inIte"), $ite(e, a, b) ⟶ ite(e', a, b)$, $e ⟶ e'$),
)

*Semantics.* In the given language, the meaning of any expression evaluates to a boolean $v in {vtrue, vfalse}$. 
Evaluation (`Cond.eval`) is given by the following rules.
($e ⇓ v$ is read as "Expression $e$ evaluates to Value $v$")

#rules(
  rule(name: nm("tru"), $tru ⇓ vtrue$),
  rule(name: nm("fls"), $fls ⇓ vfalse$),
  rule(name: nm("not"), $not e ⇓ overline(v)$, $e ⇓ v$),
  rule(name: nm("and"), $e and f ⇓ v_1 "&&" v_2$, $e ⇓ v_1$, $f ⇓ v_2$),
)
#rules(
  rule(name: nm("ifT"), $ite(e, a, b) ⇓ v$, $e ⇓ vtrue$, $a ⇓ v$),
  rule(name: nm("ifF"), $ite(e, a, b) ⇓ v$, $e ⇓ vfalse$, $b ⇓ v$),
)
== Prove the Following.
+ *Termination (`IsTerminating`):* every step shrinks `size`, so the language terminates. #pts(3)
+ *Determinism (`deterministic`):* no expression has two different successors. Induct on the first step and case on the second. #pts(6)
+ *Evaluation trace:* show $ite((not fls), (tru and fls), tru) scripts(⟶)^* fls$ with a `calc` chain. #pts(2)
+ *Progress (`value_or_reducible`):* every expression is $tru$, $fls$, or can step. #pts(4)
+ *Preservation (`step_eval`, `star_eval`):* if $e ⟶ e'$ (or $e scripts(⟶)^* e'$) and $e ⇓ v$, then $e' ⇓ v$. #pts(3)
+ *Correctness (`normalFormOf_eval`):* The normal form of $e$ is the value $"eval" e$ predicts.. #pts(2)

// =============================================================================
= Part C: Tactic proof search as reduction #h(1fr) #pts(25)

*Terms.* Formulas, contexts, sequents and proof states (`ProofSystem.Formula`, `Sequent`, `List Sequent`):

$
  A, B, P &::= p_n | top | A => B | A and B && #h(2em) & p_n = "atom" n \
  Γ &::= dot | A :: Γ && & "a list." \
  s &::= [] | (Γ ⊢ P) ∷ s && & "a list of goals. The head goal is worked on"
$

*Reductions.* One tactic step $s ⟶ s'$ (`ProofSystem.Step`) rewrites the head goal. The finished proof is the empty state $[ ]$.

#rules(
  rule(name: nm("assumption"), $(Γ ⊢ P) ∷ s ⟶ s$, $P in Γ$),
  rule(name: nm("trivial"), $(Γ ⊢ top) ∷ s ⟶ s$),
  rule(name: nm("introImp"), $(Γ ⊢ A => B) ∷ s ⟶ (A, Γ ⊢ B) ∷ s$),
)
#rules(
  rule(name: nm("splitAnd"), $(Γ ⊢ A and B) ∷ s ⟶ (Γ ⊢ A) ∷ (Γ ⊢ B) ∷ s$),
  rule(name: nm("applyImp"), $(Γ ⊢ B) ∷ s ⟶ (Γ ⊢ A) ∷ s$, $(A => B) in Γ$),
)
#rules(
  rule(name: nm("elimAnd"), $(Γ ⊢ P) ∷ s ⟶ (A, B, Γ ⊢ P) ∷ s$, $A and B in Γ$),
)

// Each reduction read _backwards_ is an instance of the matching derivation rule and that is precisely what `step_sound` asks you to prove.


*Semantics.* A sequent $Γ ⊢ P$ is _valid_ when it is derivable (`Derivable Γ P`) in the following sequent calculus. A proof state is valid (`DerivableState s`) when every sequent in it is.

#rules(
  rule(name: nm("assumption"), $Γ ⊢ P$, $P in Γ$),
  rule(name: nm("trivial"), $Γ ⊢ top$),
  rule(name: nm("impI"), $Γ ⊢ A => B$, $A, Γ ⊢ B$),
)
#rules(
  rule(name: nm("andI"), $Γ ⊢ A and B$, $Γ ⊢ A$, $Γ ⊢ B$),
  rule(name: nm("impE"), $Γ ⊢ B$, $Γ ⊢ (A => B)$, $Γ ⊢ A$),
  rule(name: nm("andE"), $Γ ⊢ P$, $A and B in Γ$, $A, B, Γ ⊢ P$),
)

== Prove the following
+ *Proofs as reductions (`proof_andComm`, `proof_modusPonens`):* reduce #box($[(dot ⊢ (p and q) => (q and p))]$) and #box($[(dot ⊢ p => (p => q) => q)]$) to $[]$. `proof_k` is a worked example. #pts(7)
+ *Divergence (`not_terminating`):* using `loop`, show the system is not strongly normalizing. #pts(3)
+ *Stuck states (`stuck_nf`):* $q, q => p ⊢ p$ admits no tactic. #pts(3)
+ *No confluence (`not_locallyConfluent`, `not_confluent`):* from `forked` $= [(q, q => p ⊢ q)]$, `assumption` finishes the proof while `applyImp` gets stuck. #pts(4)
+ *Soundness (`step_sound`, `star_sound`, `reaches_nil_sound`):* every tactic step is backward sound, hence $s scripts(⟶)^* []$ implies every sequent of $s$ is derivable. #pts(8)

#box-note("Take-away")[
  Proof search is sound but is neither terminating nor confluent. A wrong `apply` can loop or strand you.
]

// =============================================================================
= Part D: Label Transition Systems #h(1fr) #pts(15)

Three Label Transition Systems are given. Prove the following theorems regarding Simulation and Inclusion.
#let st(s, o) = align(center, text(size: 8.5pt)[#s \ #text(size: 7.5pt, fill: c-acc)[↦ #o]])

#figure(placement: none, diagram(
  spacing: (3.2em, 2.6em), node-stroke: 0.6pt, node-corner-radius: 3pt, node-inset: 5pt,
  edge-stroke: 0.7pt,
  // Counter
  node((-0.9, 0), text(size: 9pt, weight: "bold")[`Counter`], stroke: none),
  node((0, 0), st($0$, 0), name: <c0>),
  node((1, 0), st($1$, 1), name: <c1>),
  node((2, 0), st($2$, 0), name: <c2>),
  node((3, 0), st($3$, 1), name: <c3>),
  node((4, 0), $dots.c$, stroke: none, name: <cd>),
  edge((0, -0.75), <c0>, "-|>"),
  edge(<c0>, <c1>, "-|>", $()$),
  edge(<c1>, <c2>, "-|>", $()$),
  edge(<c2>, <c3>, "-|>", $()$),
  edge(<c3>, <cd>, "-|>", $()$),
  // Toggle
  node((-0.9, 2), text(size: 9pt, weight: "bold")[`Toggle`], stroke: none),
  node((1, 2), st($sans("false")$, 0), name: <tf>),
  node((2, 2), st($sans("true")$, 1), name: <tt>),
  edge((0.25, 2), <tf>, "-|>"),
  edge(<tf>, <tt>, "-|>", $()$, bend: 30deg),
  edge(<tt>, <tf>, "-|>", $()$, bend: 30deg),
  // Parity relation
  edge(<c0>, <tf>, stroke: (paint: gray, thickness: 0.6pt, dash: "dashed")),
  edge(<c1>, <tt>, stroke: (paint: gray, thickness: 0.6pt, dash: "dashed")),
  edge(<c2>, <tf>, stroke: (paint: gray, thickness: 0.6pt, dash: "dashed")),
  edge(<c3>, <tt>, stroke: (paint: gray, thickness: 0.6pt, dash: "dashed")),
),
  caption: [
    `Counter` (top) and `Toggle` (bottom). The dashed lines are the relation
    `Parity n b` $:<=> n mod 2 = b."toNat"$, relating even counts to $sans("false")$ and odd counts to $sans("true")$.
  ],
) <fig-counter>

#figure(placement: none, diagram(
  spacing: (4.5em, 2em), node-stroke: 0.6pt, node-corner-radius: 3pt, node-inset: 5pt,
  edge-stroke: 0.7pt,
  node((-1, 0), text(size: 9pt, weight: "bold")[`Stutter`], stroke: none),
  node((0, 0), st($sans("false")$, 0), name: <sf>),
  node((1, 0), st($sans("true")$, 1), name: <st>),
  edge((-0.6, 0), <sf>, "-|>"),
  edge(<sf>, <st>, "-|>", $()$, bend: 30deg),
  edge(<st>, <sf>, "-|>", $()$, bend: 30deg),
  edge(<sf>, <sf>, "-|>", $()$, bend: 130deg, loop-angle: 90deg),
  edge(<st>, <st>, "-|>", $()$, bend: 130deg, loop-angle: 90deg),
),
  caption: [`Stutter`: like `Toggle`, but it may also stay put, so it can emit $0, 0, 0, dots$],
) <fig-stutter>

+ *Toggle simulates Counter (`counter_sim_toggle`):* prove `Simulation Counter Toggle Parity`. #pts(5)
+ *Counter simulates Toggle (`toggle_sim_counter`):* prove the converse with the _same_ relation, flipped. #pts(5)
+ *Equal behaviour (`counter_B_omega_eq_toggle`):* Show that counter and toggle are Behaviourally Equivalent. #pts(2)
+ *Inclusion is not trivial (`stutter_not_le_toggle`):* Show `¬ Stutter ≼ Toggle`. #pts(3)

= Submission Rules & Constraints

Keep the provided definitions. Do not rename existing declarations; you may add local helper lemmas if needed.

*Tactics:* Only `sorry`, `admit`, `stop`, and `native_decide` are rejected.

*Search tactics:* `exact?`, `apply?`, `simp?`, `rw?`, and `termination_by?` are encouraged while developing, but *must be removed* before final submission.

#box-note("Partial marks policy", color: rgb("#a33"))[
  Code that fails to compile scores zero for the whole file. If stuck, leave `sorry` as a placeholder to ensure compilation. Partial marks will be awarded.
]
