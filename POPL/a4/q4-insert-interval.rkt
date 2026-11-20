#lang racket
;;; =====================================================================
;;; Q4: Insert Interval (LeetCode 57)
;;; =====================================================================
(require "mapcode.rkt")
(require "tests/q4-tests.rkt")
(provide insert-interval)

;;; Problem (see assignment5.pdf)
;;;   An interval is (list lo hi) with lo, hi natural numbers and lo <= hi.
;;;   It covers all real numbers from lo to hi.
;;;   A list of intervals is non-overlapping if it is sorted by start and
;;;   each interval ends strictly before the next begins (hi < next lo).
;;;   I = (list new old), new an interval, old a non-overlapping list
;;;   A = non-overlapping list of intervals
;;;   f(new, old) = the unique non-overlapping list covering exactly the
;;;                 points covered by old together with new.
;;;   Intervals that share an endpoint, such as (4 8) and (8 10), merge into
;;;   (4 10). Intervals (1 2) and (3 5) stay apart, since 2.5 lies in neither.
;;;   Called as (insert-interval new old); rho receives input = (list new old).
;;;
;;; Your task: choose a state space X and define rho, F and pi so that
;;;   (insert-interval new old) = pi(F^∞(rho (list new old)))   passes all the tests below.
;;; Rules:
;;;   - F performs one step, and (F x) = x exactly on the final states.
;;;   - rho, F and pi must not be recursive and must not call insert-interval
;;;     (or any helper that solves the whole problem).
;;;   - Allowed: define, let, if, cond, match, list, equal?, and
;;;     cons, first, rest, null?, append, min, max, <, <=
;;;     (not sort or reverse).
;;;   - Do not change the code below the line marked "DO NOT EDIT".
;;; Tip: (parameterize ([mapcode-trace #t]) ...) prints every state.

;;; X = (list cur old acc)
;;;   cur : the new interval, widened by every old interval merged into it
;;;         so far becomes '() once it has been placed in acc
;;;   old : the old intervals not yet looked at
;;;   acc : the finished prefix of the answer

;;; rho : I -> X
(define (rho input)
  (match input
    [(list new old) (list new old '())]))

;;; F : X -> X
(define (F state)
  (match state
    [(list '() '() acc) state]
    [(list '() (cons w ws) acc)
     (list '() ws (append acc (list w)))]
    [(list cur '() acc)
     (list '() '() (append acc (list cur)))]
    [(list (list cl ch) (cons (list l h) ws) acc)
     (cond
       [(< h cl) (list (list cl ch) ws (append acc (list (list l h))))]
       [(< ch l) (list '() (cons (list l h) ws) (append acc (list (list cl ch))))]
       [else (list (list (min cl l) (max ch h)) ws acc)])]))

;;; pi : X -> A
(define (pi state)
  (match state
    [(list _ _ acc) acc]))

;;; ---------------------------- DO NOT EDIT ----------------------------
(define (insert-interval new old)
  ((mapcode rho F pi) (list new old)))

(test insert-interval)
