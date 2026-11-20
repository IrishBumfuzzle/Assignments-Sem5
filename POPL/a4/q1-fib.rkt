#lang racket
;;; =====================================================================
;;; Q1: Fibonacci
;;; =====================================================================
(require "mapcode.rkt")
(require "tests/q1-tests.rkt")
(provide fib)

;;; Problem (see assignment5.pdf)
;;;   I = nat?    A = nat?
;;;   f(0) = 0,  f(1) = 1,  f(n+2) = f(n+1) + f(n)
;;;
;;; Your task: choose a state space X and define rho, F and pi so that
;;;   (fib n) = pi(F^∞(rho n))   passes all the tests below.
;;; Rules:
;;;   - F performs one step, and (F x) = x exactly on the final states.
;;;   - rho, F and pi must not be recursive and must not call fib
;;;     (or any helper that solves the whole problem).
;;;   - Allowed: define, let, if, cond, match, list, equal?, and
;;;     +, -, add1, sub1, =, <, <=.
;;;   - Do not change the code below the line marked "DO NOT EDIT".
;;; Tip: (parameterize ([mapcode-trace #t]) ...) prints every state.

;;; X = (list a b remaining), with a, b, remaining : nat?
;;;   a         : current Fibonacci number fib(k)
;;;   b         : next Fibonacci number fib(k+1)
;;;   remaining : steps remaining (n - k)

;;; rho : I -> X
(define (rho n)
  (list 0 1 n))

;;; F : X -> X
(define (F state)
  (match state
    [(list a b 0) state]
    [(list a b remaining)
     (list b (+ a b) (sub1 remaining))]))

;;; pi : X -> A
(define (pi state)
  (match state
    [(list ans _ _) ans]))

;;; ---------------------------- DO NOT EDIT ----------------------------
(define fib (mapcode rho F pi))

(test fib)
