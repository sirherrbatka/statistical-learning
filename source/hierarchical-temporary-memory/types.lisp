(cl:in-package #:statistical-learning.htm)


;;; Temporal-memory configuration. This class configures ONLY the
;;; temporal-memory layer: the spatial pooler (e.g. an isolation forest)
;;; is supplied separately via :SPATIAL-POOLER and does the per-step
;;; spatial selection. The slots below tune how cells inside a column
;;; predict, learn and forget:
;;;   * %cells-per-column      -- neurons (cells) per column-leaf.
;;;   * %activation-threshold  -- distal activity a cell needs to win.
;;;   * %learning-rate         -- Hebbian step toward 1.0 on a hit.
;;;   * %decay-rate            -- multiplicative shrink on a miss.
;;;   * %winners-per-column    -- k: strongest cells fired per column.
;;;   * %drop-out-threshold    -- prune synapses weaker than this.
(defclass parameters (sl.mp:unsupervised-model-parameters)
  ((%cells-per-column
    :initarg :cells-per-column
    :accessor cells-per-column
    :initform 20
    :documentation "Number of temporal memory cells per spatial pooler column. Each cell maintains its own sequence memory; higher values enable more complex temporal patterns but increase memory and computation cost.")
   (%activation-threshold
    :initarg :activation-threshold
    :accessor activation-threshold)
   (%spatial-pooler
    :initarg :spatial-pooler
    :reader spatial-pooler
    :initform nil)
   (%learning-rate
    :initarg :learning-rate
    :accessor learning-rate)
   (%decay-rate
    :initarg :decay-rate
    :accessor decay-rate)
   (%winners-per-column
    :initarg :winners-per-column
    :reader winners-per-column)
   (%drop-out-threshold
    :initarg :drop-out-threshold
    :accessor drop-out-threshold))
  (:documentation "Hierarchical Temporal Memory (HTM) configuration parameters, controlling only the TemporalMemory component. These parameters define cell behavior, connectivity, duty-cycle bounds, and learning dynamics essential for robust sequence learning and anomaly detection."))

;; Validate every required parameter, then normalize the numeric
;; ones to single-float. Step 1: PARAMETER-VALUE fetches a slot or
;; errors if the caller omitted it. Step 2: VALIDATE-PARAMETER checks
;; each range (cells >= 1, k in [1, cells], rates in (0,1] / [0,1),
;; threshold >= 0, drop-out in [0,1]). Step 3: the SETF coerces the
;; four float parameters so downstream arithmetic (e.g. RANDOM) is
;; uniform regardless of whether the caller passed integers or
;; double-floats.
(defmethod initialize-instance :after ((instance parameters) &key &allow-other-keys)
  (bind (((:flet parameter-value (slot-name))
          (if (slot-boundp instance slot-name)
              (slot-value instance slot-name)
              (error "Parameter ~A is required but was not supplied." slot-name)))
         ((:flet validate-parameter (value name description test))
          (unless (funcall test value)
            (error "Invalid value ~S for parameter ~A: ~A" value name description)) )
         (cells (parameter-value '%cells-per-column))
         (threshold (parameter-value '%activation-threshold))
         (learning-rate (parameter-value  '%learning-rate))
         (decay-rate (parameter-value '%decay-rate))
         (k (parameter-value '%winners-per-column))
         (prune (parameter-value '%drop-out-threshold)))
    (validate-parameter cells "cells-per-column"
                        "must be an integer >= 1"
                        (lambda (v) (and (integerp v) (plusp v))))
    (validate-parameter threshold "activation-threshold"
                        "must be a real >= 0"
                        (lambda (v) (and (realp v) (>= v 0))))
    (validate-parameter learning-rate "learning-rate"
                        "must be a real in (0, 1]"
                        (lambda (v) (and (realp v) (> v 0) (<= v 1))))
    (validate-parameter decay-rate "decay-rate"
                        "must be a real in [0, 1)"
                        (lambda (v) (and (realp v) (>= v 0) (< v 1))))
    (validate-parameter k "winners-per-column"
                        (format nil "must be an integer in [1, ~D] (cells-per-column)" cells)
                        (lambda (v) (and (integerp v) (plusp v) (<= v cells))))
    (validate-parameter prune "drop-out-threshold"
                        "must be a real in [0, 1]"
                        (lambda (v) (and (realp v) (>= v 0) (<= v 1))))
    ;; Normalize numeric parameters to single-float so downstream float
    ;; arithmetic (e.g. (random learning-rate)) behaves uniformly.
    (setf (activation-threshold instance) (coerce threshold 'single-float)
          (learning-rate instance) (coerce learning-rate 'single-float)
          (decay-rate instance) (coerce decay-rate 'single-float)
          (drop-out-threshold instance) (coerce prune 'single-float))))

;; Per-step temporal state, kept separate from the learned
;; WEIGHTS so RESET-STATE can clear the context without erasing
;; training. Two tables track the active-neuron sets:
;;   * %currently-active-neurons -- cells that fired this step.
;;   * %previously-active-neurons -- cells that fired last step;
;;     these are the SOURCES whose distal synapses predict this step.
;; %activity-hash-table accumulates distal activation for the step,
;; and %active-leaves records which spatial-pooler leaves (columns)
;; were selected for the current data point.
(defclass state ()
  ((%currently-active-neurons
    :initarg :currently-active-neurons
    :accessor currently-active-neurons)
   (%previously-active-neurons
    :initarg :previously-active-neurons
    :accessor previously-active-neurons)
   (%activity-hash-table
    :initarg :activity-hash-table
    :reader activity-hash-table)
   (%active-leaves
    :initarg :active-leaves
    :reader active-leaves))
  (:default-initargs
   :active-leaves (make-hash-table :test 'eq)
   :previously-active-neurons (make-hash-table :test 'eq)
   :activity-hash-table (make-hash-table :test 'eq)
   :currently-active-neurons (make-hash-table :test 'eq)))

(defun make-state ()
  (make-instance 'state))

;; The HTM model itself. %ensemble is the spatial pooler --
;; in the isolation-forest use case, a forest whose one leaf per
;; tree becomes one column. %weights is the learned distal
;; synapse table, nested Source -> Leaf -> Target -> Weight (see
;; FUNCTIONS.LISP). %state holds only the two-step activation
;; context. All three are required at construction time.
(defclass htm (sl.mp:fundamental-model)
  ((%ensemble
    :initarg :ensemble
    :initform (error "Ensemble required")
    :reader htm-ensemble
    :documentation "Wrapped ensemble (e.g., Random Forest)")
   (%parameters
    :initarg :parameters
    :reader sl.mp:parameters
    :reader htm-parameters
    :initform (error "Parameters required")
    :documentation "HTM-specific parameters")
   (%weights :initarg :weights
             :reader weights)
   (%state :initarg :state
           :reader htm-state
           :documentation "HTM state (active columns, temporal context)"))
  (:documentation "HTM wrapper for ensemble methods.")
  (:default-initargs
   :weights (make-hash-table :test 'eq)
   :state (make-state)))

;; A spatial-pooler leaf turned into an HTM column. Leaves
;; arrive as ordinary tree leaves (e.g. ISOLATION-LEAF); on first
;; sight ENSURE-COLUMN-INITIALIZATION change-class'es them in
;; place into a COLUMN-LEAF holding CELLS-PER-COLUMN fresh
;; NEURON objects, so the leaf identity -- and therefore its
;; position in the forest -- is preserved.
(defclass column-leaf ()
  ((%neurons :initarg :neurons :reader column-neurons))
  (:documentation "HTM column containing neurons with segments"))

(defmethod sl.tp:treep ((leaf column-leaf))
  nil)

(defclass neuron ()
  ()
  (:documentation "Neuron with synaptic segments for temporal pooling"))

;; Lazy get-or-create accessors for the nested weights
;; table (Source -> Leaf -> Target -> Weight). Each level creates
;; and inserts an empty hash table on first access, so callers
;; never have to pre-build the structure; WEIGHTS starts as one
;; empty table and grows one level at a time as synapses form.
(defun weights-neuron-weights (weights-hash-table neuron)
  "Return neuron-weights-hash-table for a neuron. Will create and insert an empty hash-table if it is not present."
  (ensure (gethash neuron weights-hash-table)
    (make-hash-table :test 'eq)))

(defun neuron-weights-leaves-weights (neuron-weights-hash-table column)
  "Returns the leaves hash-table from the neuron-weights hash-table. Will create and insert an empty leaves hash-table into the neuron-weights hash-table if it is absent, and then return the empty hash-table."
  (ensure (gethash column neuron-weights-hash-table)
    (make-hash-table :test 'eq)))

(defun leaves-neuron-weight (leaves-hash-table neuron)
  "Get synaptic weight from the leaves-hash-table."
  (gethash neuron leaves-hash-table))

(defun (setf leaves-neuron-weight) (new-weight leaves-hash-table neuron)
  "Set synaptic weight in the leaves-hash-table."
  (setf (gethash neuron leaves-hash-table) new-weight))
