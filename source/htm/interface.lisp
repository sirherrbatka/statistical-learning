(cl:in-package #:statistical-learning.htm)


;; Every slot needs an entry, or CLONE silently drops it: PARAMETER-VALUE
;; in types.lisp then errors with "Parameter ~A is required but was not
;; supplied." for the ones without an :INITFORM. :PROXY comes from
;; sl.common:proxy-enabled and :PARAMETERS from sl.mp:fundamental-model,
;; so they are deliberately not repeated here.
(defmethod cl-ds.utils:cloning-information append
    ((object parameters))
  '((:cells-per-column cells-per-column)
    (:activation-threshold activation-threshold)
    (:spatial-pooler spatial-pooler)
    (:learning-rate learning-rate)
    (:decay-rate decay-rate)
    (:winners-per-column winners-per-column)
    (:drop-out-threshold drop-out-threshold)))

;; %WEIGHTS is the learned distal synapse table. Leaving it out made
;; CLONE return an HTM with a fresh empty table -- silent loss of all
;; training, since :WEIGHTS has a :DEFAULT-INITARGS that hides it.
(defmethod cl-ds.utils:cloning-information append
    ((model htm))
  '((:ensemble htm-ensemble)
    (:weights weights)
    (:state htm-state)))

;; Shallow by design, like the rest of the protocol: the clone shares
;; the three activation tables with the original, so the two are NOT
;; independent -- feed one and the other's context changes too.
(defmethod cl-ds.utils:cloning-information append
    ((object state))
  '((:currently-active-neurons currently-active-neurons)
    (:previously-active-neurons previously-active-neurons)
    (:activity-hash-table activity-hash-table)
    (:active-leaves active-leaves)))

;; Build the spatial pooler first: HTM training is a two-stage
;; process. Step 1: require a :SPATIAL-POOLER (e.g. an isolation
;; forest) -- without it there is no spatial selection. Step 2:
;; dispatch on its supervision: supervised poolers need
;; TARGET-DATA, unsupervised ones need DATA. The pooler is
;; trained via MAKE-SUPERVISED/UNSERVISED-MODEL and handed back
;; as the training state; HANDLE-INPUT then runs the temporal
;; pipeline over the trained ensemble.
(defmethod sl.mp:make-training-state/proxy
    (parameters/proxy (parameters parameters)
     &rest initargs
     &key data target-data &allow-other-keys)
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

;; Wrap the trained ensemble in an HTM model, pairing it with
;; the temporal-memory PARAMETERS. WEIGHTS and STATE are filled
;; in by the :default-initargs of the HTM class.
(defmethod sl.mp:make-model*/proxy
    (parameters/proxy (parameters parameters) (state sl.ensemble:ensemble-model))
  (declare (ignore parameters/proxy))
  (make-instance 'statistical-learning.htm::htm
                 :ensemble state
                 :parameters parameters))

;; Prediction is the temporal pipeline itself: HANDLE-INPUT
;; feeds DATA row by row through HANDLE-LEAVES and returns one
;; surprise factor per row (high surprise = the sequence was
;; not predicted = anomaly-like).
(defmethod sl.mp:predict ((model htm) data &optional parallel)
  (handle-input model data parallel))
