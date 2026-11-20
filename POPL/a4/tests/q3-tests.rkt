#lang racket
(require rackunit)
(provide test)

(define (test merge)
  (check-equal? (merge '() '()) '())
  (check-equal? (merge '() '(2 3)) '(2 3))
  (check-equal? (merge '(2 3) '()) '(2 3))
  (check-equal? (merge '(2 4) '(1 3)) '(1 2 3 4))
  (check-equal? (merge '(1 5 9) '(2 3 10 11)) '(1 2 3 5 9 10 11))
  (check-equal? (merge '(1 2) '(1 2)) '(1 1 2 2)))
