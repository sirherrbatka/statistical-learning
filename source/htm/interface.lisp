(cl:in-package #:statistical-learning.htm)


(defmethod cl-ds.utils:cloning-information append
    ((object parameters))
  '((:spatial-pooler spatial-pooler)
    (:parallel parallel)))

(defmethod cl-ds.utils:cloning-information append
    ((state state))
  '((:data sl.mp:train-data)
    (:weights sl.mp:weights)
    (:currently-active-neurons currently-active-neurons)
    (:previously-active-neurons previously-active-neurons)))

(defmethod cl-ds.utils:cloning-information append
    ((model htm))
  '((:ensemble htm-ensemble)
    (:weights weights)
    (:state htm-state)))

(defmethod htm-parameters ((model htm))
  (sl.mp:parameters model))

(defmethod sl.mp:make-training-state/proxy
    (parameters/proxy (parameters parameters)
     &rest initargs &key data &allow-other-keys)
  (declare (ignore initargs parameters/proxy))
  (bind ((data (sl.data:wrap data))
         ((:flet validate-data (data))
          (sl.data:bind-data-matrix-dimensions
            ((data-points attributes data))
            (when (zerop attributes)
              (error 'cl-ds:invalid-argument-value
                     :value data :argument 'data
                     :format-control "DATA has no attributes"))
            (when (zerop data-points)
              (error 'cl-ds:invalid-argument-value
                     :value data :argument 'data
                     :format-control "DATA has no data-points.")))))
    (validate-data data)
    (make 'state
          :data data
          :training-parameters parameters)))

(defmethod sl.mp:make-model*/proxy
    (parameters/proxy (parameters parameters) state)
  (declare (ignore parameters/proxy))
  (bind ((data (sl.mp:train-data state))
         (pooler (spatial-pooler parameters)))
    (when (null pooler)
      (error 'cl-ds:invalid-argument-value
             :value pooler :argument 'spatial-pooler
             :format-control "HTM parameters were built without a :SPATIAL-POOLER."))
    (make 'htm
          :parameters parameters
          :ensemble (etypecase pooler
                      (sl.mp:fundamental-model pooler)
                      (sl.mp:fundamental-model-parameters
                       (sl.mp:make-unsupervised-model pooler data)))
          :weights (sl.mp:weights state)
          :state state)))

(defmethod sl.mp:predict ((model htm) data &optional parallel)
  (declare (ignore parallel))
  (handle-input model data))
