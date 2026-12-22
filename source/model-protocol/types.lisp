(cl:in-package #:statistical-learning.model-protocol)


(defclass fundamental-model (sl.common:proxy-enabled)
  ((%parameters :initarg :parameters
                :reader parameters)))


(defclass fundamental-model-parameters (sl.common:proxy-enabled)
  ())


(defclass fundamental-training-state ()
  ((%training-parameters :initarg :training-parameters
                         :accessor training-parameters)
   (%cached :initarg :cached
            :reader cached)
   (%model-cached :initarg :model-cached
                  :reader model-cached))
  (:default-initargs :cached (make-hash-table :test 'equal)
                     :model-cached (make-hash-table :test 'equal)))


(defclass supervised-model (fundamental-model)
  ())


(defclass unsupervised-model (fundamental-model)
  ())


(defclass supervised-model-parameters (fundamental-model-parameters)
  ())


(defclass unsupervised-model-parameters (fundamental-model-parameters)
  ())
(defun supervised-p (x)
  "T if X is a supervised model or the parameters of one."
  (typep x '(or supervised-model supervised-model-parameters)))


(defun unsupervised-p (x)
  "T if X is an unsupervised model or the parameters of one."
  (typep x '(or unsupervised-model unsupervised-model-parameters)))
