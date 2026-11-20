#lang racket
;;; =====================================================================
;;; Q2: Reverse digits
;;; =====================================================================
(require "mapcode.rkt")
(require "tests/q2-tests.rkt")
(provide reverse-digits)

;;; Problem (see assignment5.pdf)
;;;   I = nat?    A = nat?
;;;   f(n) = the number whose decimal digits are those of n, in reverse order.
;;;   Trailing zeros of n disappear: f(1200) = 21.  f(0) = 0.
;;;
;;; Your task: choose a state space X and define rho, F and pi so that
;;;   (reverse-digits n) = pi(F^∞(rho n))   passes all the tests below.
;;; Rules:
;;;   - F performs one step, and (F x) = x exactly on the final states.
;;;   - rho, F and pi must not be recursive and must not call reverse-digits
;;;     (or any helper that solves the whole problem).
;;;   - Allowed: define, let, if, cond, match, list, equal?, and
;;;     quotient, remainder, *, +, =, <, zero?.
;;;   - Do not convert the number to a string or list of characters.
;;;   - Do not change the code below the line marked "DO NOT EDIT".
;;; Tip: (parameterize ([mapcode-trace #t]) ...) prints every state.

;;; X = (list n acc), with n, acc : nat
;;;   n   : the digits of the input not yet moved
;;;   acc : the moved digits, last digit of the input first

;;; rho : I -> X
(define (rho n)
  (list n 0))

;;; F : X -> X
(define (F state)
  (match state
    [(list 0 acc) state]
    [(list n acc)
     (list (quotient n 10) (+ (* acc 10) (remainder n 10)))]))

;;; pi : X -> A
(define (pi state)
  (match state
    [(list _ acc) acc]))

;;; ---------------------------- DO NOT EDIT ----------------------------
(define reverse-digits (mapcode rho F pi))

(test reverse-digits)
