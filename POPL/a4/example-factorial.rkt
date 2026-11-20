#lang racket
;;; =====================================================================
;;; Worked example (given): factorial as a mapcode
;;; =====================================================================
(require "mapcode.rkt")
(require rackunit)
(provide fac)

;;; Problem
;;;   I = nat?    A = nat?    f(n) = n!
;;;
;;; State space
;;;   X = (list remaining product), with remaining, product : nat?
;;;   remaining : the factors not yet multiplied in (remaining, ..., 1)
;;;   product   : the product of the factors already multiplied in
;;;   Invariant: product * remaining! = n!
;;;   Bound function (X -> nat?): beta((list remaining product)) = remaining
;;;     Each non-final step of F decreases remaining by 1, so F reaches a
;;;     fixed point (remaining = 0) after exactly n steps.
;;;
;;; Trace for n = 3:
;;;   rho     F        F        F        F
;;;   3 -> (3 1) -> (2 3) -> (1 6) -> (0 6) -> (0 6)   fixed point
;;;                                     pi -> 6

;;; rho : I -> X
(define (rho n)
  (list n 1))

;;; F : X -> X   (one step; identity exactly on the final states)
(define (F state)
  (match state
    [(list 0 product) state]
    [(list remaining product)
     (list (sub1 remaining) (* product remaining))]))

;;; pi : X -> A
(define (pi state)
  (match state
    [(list remaining product) product]))

(define fac (mapcode rho F pi))

(check-equal? (fac 0) 1)
(check-equal? (fac 1) 1)
(check-equal? (fac 3) 6)
(check-equal? (fac 5) 120)
(check-equal? (fac 10) 3628800)

;;; Tracing: with mapcode-trace set to #t, a run prints the input,
;;; every state visited, and the answer.
(parameterize ([mapcode-trace #t])
  (fac 3))
;;; prints:
;;;   =============================
;;;   inst=3
;;;   x: (3 1)
;;;   x: (2 3)
;;;   x: (1 6)
;;;   x: (0 6)
;;;   ans=6
;;;   =============================
;;;   6
