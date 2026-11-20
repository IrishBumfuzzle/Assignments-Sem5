#lang racket
(require rackunit)
(provide test)

(define (test reverse-digits)
  (check-equal? (reverse-digits 0) 0)
  (check-equal? (reverse-digits 7) 7)
  (check-equal? (reverse-digits 12) 21)
  (check-equal? (reverse-digits 121) 121)
  (check-equal? (reverse-digits 1234) 4321)
  (check-equal? (reverse-digits 1200) 21))
