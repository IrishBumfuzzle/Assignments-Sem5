#lang racket
;;; =====================================================================
;;; Mapcode library (given; do not modify)
;;; =====================================================================

(provide limit-map mapcode mapcode-trace)

;;; Set to #t to print every state visited, for example
;;;   (parameterize ([mapcode-trace #t]) (fib 5))
(define mapcode-trace (make-parameter #f))


;;; Limit Map
;;; ---------

;;; limit-map: F:X->X -> [X -> fix(F)]
;;; Starting from x, applies F until a fixed point is reached,
;;; that is, until (equal? x (F x)), and returns that fixed point.
;;; If F has no fixed point reachable from x, this loops forever.
(define (limit-map
         F
         #:break? [break? (lambda (x) #f)] ; by default don't exit early
         #:max [max #f]                    ; by default no bound on iterations
         #:equal? [equal? equal?])         ; Racket's built-in equal?
  (lambda (x)
    (letrec ([loop (lambda (x xp m) ; xp = (F x)
                     (when (mapcode-trace)
                       (printf "x: ~a~n" x))
                     (cond
                       [(break? x) x]
                       [(eq? m max) x]
                       [(equal? x xp) x]
                       [else (loop xp (F xp) (add1 m))]))])
      (if (break? x) x
          (loop x (F x) 0)))))


;;; Mapcode
;;; -------

;;; mapcode : [rho:[I -> X], F:[X -> X], pi:[X -> A]] -> [I -> A]
;;; (mapcode rho F pi) is the function  inst |-> pi(F^∞(rho(inst)))
(define mapcode
  (lambda (rho F pi)
    (lambda (inst)
      (when (mapcode-trace)
        (printf "=============================~n")
        (printf "inst=~a~n" inst))
      (let* ([F^∞ (limit-map F)]
             [x0 (rho inst)]
             [xn (F^∞ x0)]
             [a (pi xn)])
        (when (mapcode-trace)
          (printf "ans=~a~n" a)
          (printf "=============================~n"))
        a))))
