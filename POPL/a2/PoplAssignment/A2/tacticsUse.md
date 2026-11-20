# Tactics

Assignment 2 allows a much wider tactic set than Assignment 1 did. The reason
is that the real check moved: `Grade.lean` inspects the **axioms** every
finished proof depends on, so a declaration resting on `sorryAx` or
`Lean.ofReduceBool` scores zero however it was written. The list below is a
teaching aid — it tells you which tactics you are expected to reach for — not
the thing standing between you and a mark.

Run `lake env lean --run Check.lean` to see exactly what the grader will say.

## Allowed

### Getting started on a goal

| Tactic | What it does | Example |
| --- | --- | --- |
| `intro h` | move a hypothesis from the goal into context | `intro h; exact h` |
| `exact e` | close the goal with the term `e` | `exact Nat.le_refl n` |
| `apply f` | close the goal with `f`, leaving its arguments as goals | `apply Nat.le_trans` |
| `refine e` | like `exact`, with `?_` for the parts you will supply later | `refine ⟨?_, ?_⟩` |
| `rfl` | both sides are the same *by computation* | `show 2 + 2 = 4; rfl` |
| `show T` | restate the goal as anything definitionally equal to it | `show 1 + myLength xs = _` |
| `assumption` | some hypothesis already is the goal | |
| `exfalso` | replace the goal with `False` | |
| `contradiction` | the context is already inconsistent | |

`show` is the workhorse of this assignment. When a goal mentions a function you
wrote, `show` is how you unfold it by hand and see what you are really proving.

### Rewriting

| Tactic | What it does | Example |
| --- | --- | --- |
| `rw [h]` | rewrite left-to-right with an equation | `rw [ih, Nat.add_assoc]` |
| `rw [← h]` | rewrite right-to-left | `rw [← ih]` |
| `rw [h] at h'` | rewrite in a hypothesis instead of the goal | `rw [hc] at h` |
| `subst h` | eliminate a variable using `h : a = b` | `subst h; rfl` |
| `unfold f` | replace `f` by its definition | `unfold pop at h` |
| `simp` / `simp only [...]` | simplify, optionally with a fixed lemma list | `simp only [hxy]` |
| `dsimp` | simplify only by definitional unfolding | |
| `calc` | a chain of steps with reasons | see `Examples.lean` |
| `conv` | rewrite inside a subterm | |

A function defined by **well-founded recursion** does not reduce with `rfl` or
`show`. Use `rw [f]` instead — that is its equation lemma. `merge` and `msort`
in Part A are both like this, and it is the single most common thing to get
stuck on:

```lean
-- does NOT work: merge does not unfold definitionally
show (if x ≤ y then x :: merge xs (y :: ys) else _) = _
-- works:
rw [merge, if_pos hle]
```

### Case analysis and induction

| Tactic | What it does |
| --- | --- |
| `induction l with \| nil => … \| cons x xs ih => …` | induction, naming each case |
| `induction l generalizing acc` | generalize a variable **before** inducting — see W6 |
| `induction xs, ys using merge.induct` | induct the way the *function* recurses (below) |
| `cases h with \| inl a => … \| inr b => …` | split on a hypothesis or a value |
| `cases h : f x with …` | split, and remember the equation `h` |
| `by_cases h : p` | split on a decidable proposition, `h` in scope both ways |
| `split` | split on the `if`/`match` the goal is stuck on |
| `injection h` | constructors are injective |
| `case`, `next`, `·` | focus one goal |
| `constructor`, `left`, `right`, `exists e` | build a proof of a structure, `Or`, `Exists` |

**Functional induction.** When you define a function, Lean generates an
induction principle matching its *actual* recursion, termination argument and
all — `#check @A2.Term.merge.induct` prints the one for `merge`, with exactly
the four cases the definition has. Nothing in this assignment requires it, but
it is the right tool the moment you want to prove something about a
well-founded definition, and it is worth knowing it exists.

### Arithmetic and decision

| Tactic | What it does |
| --- | --- |
| `omega` | linear arithmetic over `Nat` and `Int`, hypotheses included |
| `decide` | the goal is decidable and small — evaluate it |

`omega` is allowed **everywhere** now, not only inside `decreasing_by`. It does
not unfold your functions, though: it treats `myLength xs` as an opaque atom.
The usual move is to `show` the goal with the definition unfolded and *then*
call `omega`.

### Structuring

`have`, `<;>`, `all_goals`, `try`, `repeat`, `first`, `generalize`,
`specialize`, `rename_i`, `funext`, and `( )` are all allowed.

## Not allowed

| | Why |
| --- | --- |
| `sorry`, `admit` | the proof is not finished; the grader sees `sorryAx` |
| `native_decide` | evaluates the goal in compiled code and adds the `ofReduceBool` axiom, which the grader rejects |
| `stop` | discards the rest of the proof |

## Search tactics — use them, then remove them

These are **not banned from your workflow**. They are banned from your
*submission*, and the distinction matters:

| Tactic | Ask it |
| --- | --- |
| `exact?` | is there a library lemma that closes this goal? |
| `apply?` | …that applies to it? |
| `simp?` | which lemmas would `simp` use? |
| `rw?` | what could I rewrite with here? |
| `termination_by?` | what measure would Lean guess for this definition? |

Each prints a `Try this:` line containing an explicit tactic. Paste that in,
delete the query, and you are done — you keep the answer and lose nothing.
`Check.lean` says so directly if you forget:

```
A2.lean:88:12: in `merge_sorted`: `exact?` is a search tool, not a proof:
run it, then submit the tactic it printed after `Try this:`
```

`termination_by?` is the fastest way into Part A. Write the function, let Lean
guess the measure, and check whether the guess is the one you meant.

## Other things Lean will tell you if you ask

```lean
#check foo                    -- its type
#check @foo                   -- ...with implicit arguments shown
#print foo                    -- its definition
#print axioms foo             -- what it depends on  ← the grader's own check
#eval  foo 3                  -- run it
#reduce (types := true) T     -- reduce a type; this is how you see `Args` compute
set_option pp.explicit true   -- show what the pretty-printer is hiding
```

`#print axioms` is worth knowing well. It is exactly what `Grade.lean` runs:

```
#print axioms A2.Refined.msort_sorted
⇒ 'A2.Refined.msort_sorted' depends on axioms: [propext, Quot.sound]
```

`propext`, `Quot.sound` and `Classical.choice` are ordinary and always fine.
`sorryAx` means you are not finished.
