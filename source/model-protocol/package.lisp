(cl:in-package #:cl-user)


(defpackage #:statistical-learning.model-protocol
  (:use #:cl #:statistical-learning.aux-package)
  (:nicknames #:statistical-learning.mp #:sl.mp)
  (:export
   #:fundamental-model
   #:fundamental-model-parameters
   #:fundamental-training-state
   #:sample-training-state-info/proxy
   #:sample-training-state
   #:sample-training-state*/proxy
   #:make-model*
   #:make-model*/proxy
   #:make-supervised-model
   #:make-training-state
   #:make-training-state/proxy
   #:make-unsupervised-model
   #:supervised-p
   #:unsupervised-p
   #:parameters
   #:predict
   #:supervised-model
   #:unsupervised-model
   #:supervised-model-parameters
   #:unsupervised-model-parameters
   #:target-data
   #:train-data
   #:training-parameters
   #:weights
   #:cache
   #:model-cache))
