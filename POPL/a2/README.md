# CS1.402 PoPL Assignment 2: Proofs as Programs

This repository contains **Assignment 2** for *CS1.402 Principles of Programming Languages (Monsoon 2026, IIIT Hyderabad)*. This assignment focuses on formal verification in **Lean 4**: writing total functions, specifying custom termination measures, proving properties by list induction, and working with propositions vs. types and refinement types (Total: **75 Marks**).

---

## 📌 Problem Overview & Grading Breakdown (75 Marks)

### **Part A: Termination is Part of Your Program (17 pts)**
- **A1. Non-structural iteration (`myRange`):** Specify a `termination_by` measure expression using integer distance.
- **A2. Merge sort termination (`msort` & `merge`):** Provide `decreasing_by` proofs demonstrating measure reduction over dynamically computed list slices.
- **A3. Fuel-bounded functions (`collatz`):** Model non-terminating / unknown bound iterations using an explicit `fuel` parameter returning `Option Nat`.

### **Part B: Structural Induction on Lists (25 pts)**
- **B1. Length Additivity (`myLength_append` - 8 pts):** Prove `myLength (xs ++ ys) = myLength xs + myLength ys` by list induction.
- **B2. Duplication Length (`myLength_dupli` - 9 pts):** Prove `myLength (dupli l) = 2 * myLength l` by list induction.
- **B3. Reversal Distributivity (`myReverse_append` - 8 pts):** Prove `myReverse (xs ++ ys) = myReverse ys ++ myReverse xs` by list induction.

### **Part C: `Prop` and `Type` are Different (18 pts)**
- **C1. Constructive vs. Classical Existence:** Implement `witness` data extraction, prove `sigmaToExists`, and prove `witnessClassical_spec`.
- **C2. Proof Irrelevance:** Prove `proofIrrelevance` (`h₁ = h₂` for `p : Prop`), prove `twoProofsAgree`, and contrast with `dataIsRelevant` for `Type`.
- **C3. Sums vs. Disjunctions:** Implement variant swapping `sumSwap` (`α ⊕ β → β ⊕ α`), prove logical symmetry `orSwap`, and complete `orElimToProp`.
- **C4. Dependent Conditionals:** Complete bounded indexing `safeGet`, implement lookup with dependent `if h : c then ... else ...`, and prove `lookup_of_lt`.

### **Part D: Refinement Types (15 pts)**
- **D1. Invariant-Guaranteed Lists (`NEList`):** Implement `nehead` and `nelast` for non-empty lists `{l : List α // l ≠ []}`, define `neappend` preserving non-emptiness, and prove `nehead_cons`.

---

## 📁 Repository Layout

```
.
├── PoplAssignment/
│   └── A2/
│       ├── A2.lean           # Assignment 2 problem skeleton (fill in 'sorry')
│       ├── A2Solution.lean   # Reference solution implementation
│       ├── Example.lean      # Worked examples for list induction, termination, logic, & subtypes
│       ├── reading.md        # Recommended reading list
│       └── tacticsUse.md     # Approved Lean 4 tactics guide
├── assignment2.pdf           # Assignment 2 specification document
├── assignment2.typ           # Typst source for assignment document
├── lakefile.toml             # Lake project configuration
└── lean-toolchain            # Lean 4 toolchain version specification
```

---

## 🛠️ Setup & Build

### Prerequisites
- [Lean 4](https://lean-lang.org/) (Toolchain specified in `lean-toolchain`: `v4.33.1`)
- [elan](https://github.com/leanprover/elan) (Lean version manager)

### Build Command
To compile and verify project solutions, run:
```bash
lake build PoplAssignment.A2.A2Solution PoplAssignment.A2.Example
```

---

## 📝 Guidelines & Workflow

1. **Implementation:**
   - Complete your solutions in `PoplAssignment/A2/A2.lean`.
   - Replace `sorry` with valid Lean terms/tactics without modifying function signatures before `:=`.
2. **Tactics Policy:**
   - Search tactics (`exact?`, `apply?`, `simp?`, `rw?`, `termination_by?`) are allowed during development but **must be removed** before submitting.
   - Prohibited tactics/keywords: `sorry`, `admit`, `stop`, and `native_decide`.
3. **Checking Proof Integrity:**
   - You can inspect axioms for a completed theorem using:
     ```lean
     #print axioms <theorem_name>
     ```

---

## 🔗 Documentation & References

- [Tactics Reference](PoplAssignment/A2/tacticsUse.md)
- [Reading Material](PoplAssignment/A2/reading.md)
- [Lean 4 Reference Manual](https://lean-lang.org/documentation/)