(cl:in-package #:statistical-learning.htm)


(defmethod cl-ds.utils:cloning-information append
    ((object parameters))
  '((:spatial-pooler spatial-pooler)
    (:parallel parallel)))

(defmethod cl-ds.utils:cloning-information append
    ((model htm))
  '((:ensemble htm-ensemble)
    (:state htm-state)))

(defmethod sl.mp:make-training-state/proxy
    (parameters/proxy (parameters parameters)
     &rest initargs
     &key data target-data &allow-other-keys)
  (declare (ignore initargs))
  (bind ((spatial-pooler (spatial-pooler parameters)))
    (when (null spatial-pooler)
      (error 'cl-ds:invalid-argument-value
             :value spatial-pooler
             :argument 'spatial-pooler
             :format-control "HTM parameters were built without a :SPATIAL-POOLER."))
    (cond
      ((sl.mp:supervised-p spatial-pooler)
       (unless target-data
         (error 'cl-ds:invalid-argument-value
                :value target-data
                :argument 'target-data
                :format-control "SPATIAL-POOLER is supervised, so TARGET-DATA is required."))
       (apply #'sl.mp:make-supervised-model
              spatial-pooler
              data
              target-data
              initargs))
      ((sl.mp:unsupervised-p spatial-pooler)
       (unless data
         (error 'cl-ds:invalid-argument-value
                :value data
                :argument 'data
                :format-control "SPATIAL-POOLER is unsupervised, so DATA is required."))
       (apply #'sl.mp:make-unsupervised-model spatial-pooler data initargs))
      (t
       (error 'cl-ds:invalid-argument-value
              :value spatial-pooler
              :argument 'spatial-pooler
              :format-control "SPATIAL-POOLER must be a supervised or an unsupervised model.")))))

(defmethod sl.mp:make-model*/proxy
    (parameters/proxy (parameters parameters) (state sl.ensemble:ensemble-model))
  (declare (ignore parameters/proxy))
  (make-instance 'statistical-learning.htm::htm
                 :ensemble state
                 :parameters parameters))

(defmethod sl.mp:predict ((model htm) data &optional parallel)
  (declare (ignore parallel))
  (handle-input model data))
