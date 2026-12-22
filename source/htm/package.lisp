(cl:defpackage #:statistical-learning.hierachical-temporal-memory
  (:use #:common-lisp #:statistical-learning.aux-package)
  (:nicknames #:statistical-learning.htm #:sl.htm)
  (:export #:parameters
           #:state
           #:htm
           #:htm-ensemble
           #:htm-parameters
           #:spatial-pooler
           #:parallel
           #:reset-state
           #:handle-input))
