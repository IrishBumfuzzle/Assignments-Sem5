-- =============================================================================
-- CS1.402 Principles of Programming Languages (PoPL 2026-Monsoon @ IIITH)
--
-- The Assignment 1 solutions, feel free to replace with your own solutions!
-- =============================================================================

namespace A1

-- Algebraic Data Type for P07 (Nested List Structure)
inductive NestedList (α : Type) where
  | elem : α → NestedList α
  | list : List (NestedList α) → NestedList α

-- Algebraic Data Type for P11, P12, P13 (Modified Run-Length Encoding Item)
inductive RLEItem (α : Type) where
  | single : α → RLEItem α
  | run : Nat → α → RLEItem α
  deriving BEq, Repr

-- P01 (*): Find the last element of a list.
def myLast {α : Type} (l : List α) : Option α :=
  match l with
  | [] => none
  | [x] => some x
  | _ :: rest => myLast rest

-- P02 (*): Find the last but one element of a list.
-- Returns the last two elements; a one-element list is returned unchanged.
def myButLast {α : Type} (l : List α) : Option (List α) :=
  match l with
  | [] => none
  | [x] => some [x]
  | [x, y] => some [x, y]
  | _ :: rest => myButLast rest

-- P03 (*): Find the K'th element of a list (1-indexed).
def elementAt {α : Type} (l : List α) (k : Nat) : Option α :=
  match l, k with
  | [], _ => none
  | _, 0 => none
  | x :: _, 1 => some x
  | _ :: rest, k + 1 => elementAt rest k

-- P04 (*): Find the number of elements of a list.
def myLength {α : Type} (l : List α) : Nat :=
  match l with
  | [] => 0
  | _ :: rest => 1 + myLength rest

-- P05 (*): Reverse a list.
def myReverse {α : Type} (l : List α) : List α :=
  match l with
  | [] => []
  | x :: rest => myReverse rest ++ [x]

-- P06 (*): Find out whether a list is a palindrome.
def isPalindrome {α : Type} [BEq α] (l : List α) : Bool :=
  l == myReverse l

-- P07 (**): Flatten a nested list structure.
-- `NestedList` is a nested inductive, so the recursion is spelled out over the
-- list of children with a mutually recursive helper.
mutual

def myFlatten {α : Type} (nl : NestedList α) : List α :=
  match nl with
  | .elem a => [a]
  | .list ls => myFlattenAll ls

def myFlattenAll {α : Type} (ls : List (NestedList α)) : List α :=
  match ls with
  | [] => []
  | nl :: rest => myFlatten nl ++ myFlattenAll rest

end

-- P08 (**): Eliminate consecutive duplicates of list elements.
def compress {α : Type} [BEq α] (l : List α) : List α :=
  match l with
  | [] => []
  | [x] => [x]
  | x :: y :: rest =>
    if x == y then compress (y :: rest) else x :: compress (y :: rest)

-- P09 (**): Pack consecutive duplicates of list elements into sublists.
-- (A1 wrote this as `partial def`; the recursion is structural, so here it is
-- total. Proofs about `encode` need its equation lemmas.)
def pack {α : Type} [BEq α] (l : List α) : List (List α) :=
  match l with
  | [] => []
  | x :: rest =>
    match pack rest with
    | [] => [[x]]
    | group :: groups =>
      match group with
      | y :: _ => if x == y then (x :: group) :: groups else [x] :: group :: groups
      | [] => [x] :: groups

-- P10 (**): Run-length encoding of a list.
def encode {α : Type} [BEq α] (l : List α) : List (Nat × α) :=
  (pack l).filterMap fun group => group.head?.map fun x => (myLength group, x)

-- P11 (**): Modified run-length encoding.
def encodeModified {α : Type} [BEq α] (l : List α) : List (RLEItem α) :=
  (encode l).map fun (n, x) => if n == 1 then .single x else .run n x

-- P12 (**): Decode a run-length encoded list.
def decode {α : Type} [BEq α] (l : List (RLEItem α)) : List α :=
  match l with
  | [] => []
  | .single x :: rest => x :: decode rest
  | .run n x :: rest => List.replicate n x ++ decode rest

-- P13 (**): Run-length encoding of a list (direct solution).
def encodeDirect {α : Type} [BEq α] (l : List α) : List (RLEItem α) :=
  match l with
  | [] => []
  | x :: rest =>
    match encodeDirect rest with
    | [] => [.single x]
    | .single y :: items =>
      if x == y then .run 2 y :: items else .single x :: .single y :: items
    | .run n y :: items =>
      if x == y then .run (n + 1) y :: items else .single x :: .run n y :: items

-- P14 (*): Duplicate the elements of a list.
def dupli {α : Type} (l : List α) : List α :=
  match l with
  | [] => []
  | x :: rest => x :: x :: dupli rest

-- P15 (**): Replicate the elements of a list a given number of times.
def repli {α : Type} (l : List α) (n : Nat) : List α :=
  match l with
  | [] => []
  | x :: rest => List.replicate n x ++ repli rest n

-- P16 (**): Drop every N'th element from a list (1-indexed).
-- N = 0 drops nothing.
def dropEvery {α : Type} (l : List α) (n : Nat) : List α :=
  let rec go (xs : List α) (i : Nat) : List α :=
    match xs with
    | [] => []
    | x :: rest => if i == n then go rest 1 else x :: go rest (i + 1)
  go l 1

-- P17 (*): Split a list into two parts; the length of the first part is given.
def split {α : Type} (l : List α) (n : Nat) : List α × List α :=
  match n, l with
  | 0, _ => ([], l)
  | _, [] => ([], [])
  | n + 1, x :: rest =>
    let (front, back) := split rest n
    (x :: front, back)

-- P18 (**): Extract a slice from a list (1-indexed, s and e inclusive).
def slice {α : Type} (l : List α) (s e : Nat) : List α :=
  let start := (max s 1) - 1
  let (_, tail) := split l start
  (split tail (e - start)).1

-- P19 (**): Rotate a list N places to the left. Negative N rotates right.
def rotate {α : Type} (l : List α) (n : Int) : List α :=
  let len := myLength l
  if len == 0 then
    l
  else
    -- `%` on Int is euclidean modulo, so this is non-negative
    let k := (n % (len : Int)).toNat
    let (front, back) := split l k
    back ++ front

-- P20 (*): Remove the K'th element from a list (1-indexed).
-- Returns the remaining list together with the removed element (if any).
def removeAt {α : Type} (l : List α) (n : Nat) : List α × Option α :=
  match l, n with
  | [], _ => ([], none)
  | _, 0 => (l, none)
  | x :: rest, 1 => (rest, some x)
  | x :: rest, n + 1 =>
    let (remaining, removed) := removeAt rest n
    (x :: remaining, removed)

-- P21 (*): Insert an element at a given position into a list (1-indexed).
-- Positions past the end of the list append the element.
def insertAt {α : Type} (e : α) (l : List α) (i : Nat) : List α :=
  match l, i with
  | [], _ => [e]
  | _, 0 => e :: l
  | _, 1 => e :: l
  | x :: rest, i + 1 => x :: insertAt e rest i

-- P22 (*): Create a list containing all integers within a given range.
-- Both endpoints are inclusive; counts down when s > e.
partial def myRange (s e : Int) : List Int :=
  if s < e then s :: myRange (s + 1) e
  else if s > e then s :: myRange (s - 1) e
  else [s]

-- P23 (**): Extract a given number of randomly selected elements from a list.
-- Selection is without replacement, so at most `myLength l` elements come back.
partial def rndSelect {α : Type} (l : List α) (x : Nat) : IO (List α) := do
  let len := myLength l
  if x == 0 || len == 0 then
    return []
  let idx ← IO.rand 1 len
  match removeAt l idx with
  | (remaining, some v) => return v :: (← rndSelect remaining (x - 1))
  | (_, none) => return []

-- P24 (*): Lotto: Draw N different random numbers from the set 1..M.
partial def lottoSelect (x y : Nat) : IO (List Nat) := do
  if y == 0 then
    return []
  rndSelect ((myRange 1 (y : Int)).map Int.toNat) x

-- P25 (*): Generate a random permutation of the elements of a list.
partial def rndPermu {α : Type} (l : List α) : IO (List α) :=
  rndSelect l (myLength l)

end A1
