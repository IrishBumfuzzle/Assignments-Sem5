# Additional/Optional reading

Feel free to reach out to TA in case of any assistance. If you are curious about how any of these things work, or want to read more about them, here are some references. You are not expected to read all of these.

## Part A: termination

- ***Functional Programming in Lean*, Jeremy Avigad & David Thrane Christiansen
: chapter on well-founded recursion.**
  <https://lean-lang.org/functional_programming_in_lean/>
  
  Explains `termination_by`, `decreasing_by`, and why `partial` is a different kind of definition, not a relaxed one.
- ***Theorem Proving in Lean 4*, 8 (Induction and Recursion).**
  <https://lean-lang.org/theorem_proving_in_lean4/>
  
  Structural versus well-founded recursion

## Part B: `Prop` and `Type`

- **Philip Wadler, *Propositions as Types*, CACM 2015.**
  <https://homepages.inf.ed.ac.uk/wadler/papers/propositions-as-types/propositions-as-types.pdf>
  
  The best explanation of why proofs and programs are the same thing.
- ***Theorem Proving in Lean 4*, 3 (Propositions and Proofs) and 11 (Axioms
  and Computation).**
  
  11 explains proof irrelevance, `Classical.choice` and
  "why is `Exists.choose` noncomputable" are explained.

## Part C: refinement types

- **Bengt Nordström, Kent Petersson & Jan Smith, *Programming in Martin-Löf's
  Type Theory*, chapter on subsets.** The original treatment of `{x // p x}`.
- **Conor McBride & James McKinna, *The View from the Left*, JFP 2004.**
  Why dependent pattern matching looks the way it does.
- **Adam Chlipala, *Certified Programming with Dependent Types*, chapter
  "Subset Types and Variations".** <http://adam.chlipala.net/cpdt/>
  Coq rather than Lean, but the design discussion does transfer between them.

## Part D: invariants and abstraction

- **Chris Okasaki, *Purely Functional Data Structures*
- **Barbara Liskov & Stephen Zilles, *Programming with Abstract Data Types*,
  1974**, and Hoare's *Proof of Correctness of Data Representations* (1972).

## Part E: types that compute

- **Lennart Augustsson, *Cayenne: a language with dependent types*, ICFP 1998.**
- **Nicolas Oury & Wouter Swierstra, *The Power of Pi*, ICFP 2008.**
- **Edwin Brady, *Type-Driven Development with Idris*, chapter on dependent
  types in practice.**

## Reference, for when you are stuck on Lean itself

- **Lean 4 documentation index**: <https://lean-lang.org/documentation/>
- **Loogle**: <https://loogle.lean-lang.org/> search core Lean by the *shape*
  of a lemma, e.g. `Nat.succ_le_succ` or `?a + ?b = ?b + ?a`.
- **Lean Zulip**, `#new members`: <https://leanprover.zulipchat.com/>
  Ask there. Do not paste your assignment solution into a public channel.
