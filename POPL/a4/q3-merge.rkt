#lang racket
;;; =====================================================================
;;; Q3: Merge two sorted lists
;;; =====================================================================
(require "mapcode.rkt")
(require "tests/q3-tests.rkt")
(provide merge)

;;; Problem (see assignment5.pdf)
;;;   I = (list a b), a and b lists of numbers sorted ascending
;;;   A = list of numbers
;;;   f(a, b) = the ascending list of all elements of a and b,
;;;             keeping duplicates
;;;   Called as (merge a b); rho receives input = (list a b).
;;;
;;; Your task: choose a state space X and define rho, F and pi so that
;;;   (merge a b) = pi(F^∞(rho (list a b)))   passes all the tests below.
;;; Rules:
;;;   - F performs one step, and (F x) = x exactly on the final states.
;;;   - rho, F and pi must not be recursive and must not call merge
;;;     (or any helper that solves the whole problem).
;;;   - Allowed: define, let, if, cond, match, list, equal?, and
;;;     cons, first, rest, null?, append, <, <= (not sort or reverse).
;;;   - Do not change the code below the line marked "DO NOT EDIT".
;;; Tip: (parameterize ([mapcode-trace #t]) ...) prints every state.

;;; X = (list a b acc), with a, b, acc : lists of numbers
;;;   a, b : the parts of the two inputs not yet merged
;;;   acc  : the merged prefix of the answer, in ascending order

;;; rho : I -> X
(define (rho input)
  (match input 
    [(list a b ) (list a b '())] 
  )
)

;;; F : X -> X
(define (F state)
  (match state
    [(list '() '() acc) state]
    [(list '() a acc) (list '() (rest a) (append acc (list (first a))))]
    [(list a '() acc) (list (rest a) '() (append acc (list (first a))))]
    [(list a b acc)
      (if (< (first a) (first b))
        (list (rest a) b (append acc (list (first a))))
        (list a (rest b) (append acc (list (first b))))
      )
    ]
  )
)

;;; pi : X -> A
(define (pi state)
  (match state [(list _ _ ans) ans])
)

;;; ---------------------------- DO NOT EDIT ----------------------------
(define (merge a b)
  ((mapcode rho F pi) (list a b)))

(test merge)
