(cl:in-package #:statistical-learning.htm)


(defun burst-column (neurons result-hash-table)
  "Activate all neurons in a column to signal a prediction error.

When spatial pooling selects a leaf but no neuron within it exceeded the
prediction threshold, bursting activates every cell in that column by setting
them to T in RESULT-HASH-TABLE. This signals surprise and triggers learning
for unexpected input contexts."
  (map nil
       (lambda (neuron)
         (setf (gethash neuron result-hash-table) t))
       neurons))

(defun sum-distal-weights (activity-hash-table neuron-weight-table)
  "Accumulate distal weights for a set of target neurons.

Iterates over NEURON-WEIGHT-TABLE (Target -> Weight) and adds each weight to
the corresponding neuron's running total in ACTIVITY-HASH-TABLE, initializing
missing entries to 0.0 before incrementing."
  (maphash (lambda (neuron weight)
             (incf (gethash neuron activity-hash-table 0.0) weight))
           neuron-weight-table))

(defun propagate-one-source-distal-activity (leaf-weights activity-hash-table)
  "Propagate distal activation from a single previously-active source neuron.

Iterates over all leaves connected to this source (via LEAF-WEIGHTS, which maps
Leaf -> Target -> Weight) and accumulates synapse weights into
ACTIVITY-HASH-TABLE for every reachable target neuron across spatial contexts."
  (maphash-values (lambda (neuron-weights-leafs-weights)
                    (sum-distal-weights activity-hash-table
                                        neuron-weights-leafs-weights))
                  leaf-weights))

(defun compute-distal-activation (weights previously-active-neurons activity-hash-table)
  "Propagate temporal context from previously-active source neurons to their targets.

Iterates over PREVIOUSLY-ACTIVE-NEURONS and, for each source that has entries
in WEIGHTS (stored as Source -> Leaf -> Target -> Weight), accumulates
distal activation into ACTIVITY-HASH-TABLE by summing incoming synapse
weights across all connected leaves and target neurons.

This phase runs before column resolution: it populates the activity table
for the entire network, not just spatially active regions. Column-level
filtering against ACTIVE-LEAFS happens later in RESOLVE-COLUMN-ACTIVATION."
  (maphash-keys (lambda (neuron)
                  (when-let ((column-table (gethash neuron weights)))
                    (propagate-one-source-distal-activity column-table
                                                          activity-hash-table)))
                previously-active-neurons))

(defun compute-distal-activation-parallel (weights previously-active-neurons activity-hash-table)
  "Parallel version of COMPUTE-DISTAL-ACTIVATION.

Each worker accumulates into a private activity table for one source
neuron (SBCL hash tables are not safe for concurrent mutation), and the
partials are merged sequentially into ACTIVITY-HASH-TABLE. WEIGHTS is
read-only during this phase. The merge order may differ from the
sequential version, so accumulated sums can differ in the last ulp."
  (let ((sources '()))
    (maphash-keys (lambda (neuron)
                    (when-let ((column-table (gethash neuron weights)))
                      (push (cons neuron column-table) sources)))
                  previously-active-neurons)
    (when sources
      (let ((partials (lparallel:pmap 'vector
                                      (lambda (source)
                                        (let ((local (make-hash-table :test 'eq)))
                                          (propagate-one-source-distal-activity (cdr source) local)
                                          local))
                                      (coerce sources 'vector))))
        (loop :for local :across partials
              :do (maphash (lambda (neuron weight)
                             (incf (gethash neuron activity-hash-table 0.0) weight))
                           local))))))
(defun resolve-leaf-activation (leaf activity-hash-table parameters)
  "Decide activation for one spatially active LEAF.

Collects the cells whose accumulated distal activity (in
ACTIVITY-HASH-TABLE) exceeds ACTIVATION-THRESHOLD from PARAMETERS. If at
least one cell qualifies, intra-column competition selects the
WINNERS-PER-COLUMN (k) strongest qualifiers via SELECT-TOP-N. If no cell
meets the threshold, the entire column is due to burst.

Pure: reads ACTIVITY-HASH-TABLE and the column's neurons only, mutating
neither. Returns two values: a vector of neurons to activate, and
whether the column burst."
  (let* ((neurons (column-neurons leaf))
         (threshold (activation-threshold parameters))
         (k (winners-per-column parameters))
         (cands (make-array (length neurons) :fill-pointer 0 :element-type t)))
    (iterate
      (for n in-vector neurons)
      (when (> (gethash n activity-hash-table 0.0) threshold)
        (vector-push-extend n cands)))
    (if (emptyp cands)
        (values neurons t)
        (progn
          (select-top-n cands k :key (lambda (n) (gethash n activity-hash-table 0.0)))
          (values (subseq cands 0 (min (length cands) k)) nil)))))

(defun resolve-column-activation (active-leafs activity-hash-table
                                   currently-active-neurons parameters)
  "Resolve column activation based on distal prediction activity.

For each spatially active leaf, RESOLVE-LEAF-ACTIVATION picks the winners
(or bursts the whole column when no cell exceeded the threshold), and
the winners are activated in CURRENTLY-ACTIVE-NEURONS.

Returns the number of leaves that burst during this time step."
  (let ((bursting-count 0))
    (loop for leaf being the hash-keys of active-leafs do
      (multiple-value-bind (winners burst-p)
          (resolve-leaf-activation leaf activity-hash-table parameters)
        (when burst-p (incf bursting-count))
        (loop for n across winners do
          (setf (gethash n currently-active-neurons) t))))
    bursting-count))

(defun resolve-column-activation-parallel (active-leafs activity-hash-table
                                           currently-active-neurons parameters)
  "Parallel version of RESOLVE-COLUMN-ACTIVATION.

Each leaf's neurons are disjoint from every other leaf's, so decisions
are made concurrently and applied sequentially afterwards; the shared
CURRENTLY-ACTIVE-NEURONS table is never mutated by workers."
  (let ((leafs (hash-table-keys-vector active-leafs)))
    (if (zerop (length leafs))
        0
        (let ((decisions (lparallel:pmap 'vector
                                         (lambda (leaf)
                                           (multiple-value-bind (winners burst-p)
                                               (resolve-leaf-activation leaf activity-hash-table parameters)
                                             (list winners burst-p)))
                                         leafs)))
          (let ((bursting-count 0))
            (loop for decision across decisions do
              (when (second decision) (incf bursting-count))
              (loop for n across (first decision) do
                (setf (gethash n currently-active-neurons) t)))
            bursting-count)))))

(defun decay-one-source (source-table currently-active-neurons multiplier drop-out-threshold)
  "Compute decayed weights for one SOURCE-TABLE (leaf -> target subtree).

Returns a fresh hash-table holding the decayed leaf tables: targets in
CURRENTLY-ACTIVE-NEURONS (true positives) are kept unchanged; every other
target is shrunk by MULTIPLIER and dropped below DROP-OUT-THRESHOLD, and
leaf tables left empty are omitted. SOURCE-TABLE is read-only here, so
distinct sources may be computed concurrently; the caller merges the
result into WEIGHTS sequentially."
  (let ((result (make-hash-table :test 'eq)))
    (maphash (lambda (leaf leaf-targets)
               (let ((decayed (make-hash-table :test 'eq)))
                 (maphash (lambda (target-neuron weight)
                            (if (gethash target-neuron currently-active-neurons)
                                (setf (gethash target-neuron decayed) weight)
                                (let ((new-weight (* weight multiplier)))
                                  (when (>= new-weight drop-out-threshold)
                                    (setf (gethash target-neuron decayed) new-weight)))))
                          leaf-targets)
                 (when (plusp (hash-table-count decayed))
                   (setf (gethash leaf result) decayed))))
             source-table)
    result))

(defun merge-decayed-source (source-neuron decayed weights)
  "Merge DECAYED (leaf -> target -> weight) for SOURCE-NEURON into WEIGHTS.

An empty DECAYED reclaims the source table from WEIGHTS."
  (if (zerop (hash-table-count decayed))
      (remhash source-neuron weights)
      (setf (gethash source-neuron weights) decayed)))

(defun decay-false-positive-weights (weights previously-active-neurons currently-active-neurons parameters)
  "Decay distal weights for synapses from previously-active sources whose targets
did not fire this step (false positives).

Since weights are stored as Source -> Leaf -> Target, we iterate over
previously-active source neurons and, within each, every leaf they connect to.
A target that is in CURRENTLY-ACTIVE-NEURONS is a true positive and is left
untouched; every other target -- whether its leaf was spatially inactive or it
simply lost intra-column competition -- is a false positive: its weight is shrunk
by DECAY-RATE, and synapses falling below DROP-OUT-THRESHOLD are pruned.

After each pass, leaf tables left empty by pruning are removed from their source
table, and source tables left empty are removed from WEIGHTS, so the weight
structure does not grow unboundedly over training."
  (let ((multiplier (- 1.0 (decay-rate parameters)))
        (drop-out-threshold (drop-out-threshold parameters)))
    (loop for source-neuron across (hash-table-keys-vector previously-active-neurons) do
      (when-let ((source-table (gethash source-neuron weights)))
        (merge-decayed-source source-neuron
                              (decay-one-source source-table currently-active-neurons multiplier drop-out-threshold)
                              weights)))))

(defun decay-false-positive-weights-parallel (weights previously-active-neurons currently-active-neurons parameters)
  "Parallel version of DECAY-FALSE-POSITIVE-WEIGHTS.

Sources are partitioned by source neuron: each worker computes its
source's decayed tables from a read-only snapshot of WEIGHTS, and the
results are merged sequentially, so WEIGHTS is never mutated by workers."
  (let ((multiplier (- 1.0 (decay-rate parameters)))
        (drop-out-threshold (drop-out-threshold parameters))
        (sources (loop for source-neuron across (hash-table-keys-vector previously-active-neurons)
                       when (gethash source-neuron weights)
                         collect source-neuron)))
    (when sources
      (let ((decayed (lparallel:pmap 'vector
                                     (lambda (source-neuron)
                                       (decay-one-source (gethash source-neuron weights)
                                                         currently-active-neurons
                                                         multiplier
                                                         drop-out-threshold))
                                     sources)))
        (loop for source-neuron in sources
              for result across decayed do
          (merge-decayed-source source-neuron result weights))))))
(defun learn-distal-weights (leaf-weights active-neurons column-neurons learning-rate drop-out-threshold)
  "Update distal weights for one (source, leaf) context. Only targets that are
both in COLUMN-NEURONS and currently in ACTIVE-NEURONS are reinforced
(true positives) or newly formed (false negatives), keeping each synapse
scoped to its own spatial context."
  (iterate
    (for target in-vector column-neurons)
    (when (gethash target active-neurons)
      (if-let ((old-weight (gethash target leaf-weights)))
        (setf (gethash target leaf-weights)
              (min 1.0 (+ old-weight (* learning-rate (- 1.0 old-weight)))))
        (setf (gethash target leaf-weights) (min 1.0 (+ drop-out-threshold (random learning-rate))))))))

(defun reinforce-one-source (source-neuron weights active-neurons active-leafs learning-rate drop-out-threshold)
  "Compute reinforced synapses for one previously-active SOURCE-NEURON.

Returns a fresh hash-table (leaf -> target -> weight) holding, for each
spatially active leaf, the updated leaf table: a private copy of the
existing one (if any) with LEARN-DISTAL-WEIGHTS applied. WEIGHTS is
read-only here, so distinct sources may be computed concurrently; the
caller merges the results into WEIGHTS sequentially."
  (let ((result (make-hash-table :test 'eq))
        (source-table (gethash source-neuron weights)))
    (loop for leaf across active-leafs do
      (let ((leaf-weights (make-hash-table :test 'eq)))
        (when source-table
          (let ((existing (gethash leaf source-table)))
            (when existing
              (maphash (lambda (target weight) (setf (gethash target leaf-weights) weight)) existing))))
        (learn-distal-weights leaf-weights
                              active-neurons
                              (column-neurons leaf)
                              learning-rate
                              drop-out-threshold)
        (setf (gethash leaf result) leaf-weights)))
    result))

(defun merge-reinforced-source (source-neuron updated weights)
  "Merge UPDATED (leaf -> target -> weight) for SOURCE-NEURON into WEIGHTS."
  (let ((source-table (ensure (gethash source-neuron weights)
                              (make-hash-table :test 'eq))))
    (maphash (lambda (leaf leaf-weights)
               (setf (gethash leaf source-table) leaf-weights))
             updated)))

(defun reinforce-active-synapses (previously-active-neurons active-neurons active-leafs weights parameters)
  "Update distal synapses for all neurons in PREVIOUSLY-ACTIVE-NEURONS.

For each previously-active source neuron, lazily initializes the intermediate
hash-tables mapping source -> leaf (skipping inactive leaves) -> target,
and then delegates to LEARN-DISTAL-WEIGHTS to reinforce or form connections."
  (let ((learning-rate (learning-rate parameters))
        (drop-out-threshold (drop-out-threshold parameters))
        (leaf-vector (hash-table-keys-vector active-leafs)))
    (loop for source-neuron across (hash-table-keys-vector previously-active-neurons) do
      (merge-reinforced-source source-neuron
                               (reinforce-one-source source-neuron weights active-neurons leaf-vector learning-rate drop-out-threshold)
                               weights))))

(defun reinforce-active-synapses-parallel (previously-active-neurons active-neurons active-leafs weights parameters)
  "Parallel version of REINFORCE-ACTIVE-SYNAPSES.

Sources are partitioned by source neuron: each worker computes its
source's updated leaf tables from a read-only snapshot of WEIGHTS, and
the results are merged sequentially, so WEIGHTS is never mutated by
workers. Each worker gets a fresh random state, since
LEARN-DISTAL-WEIGHTS draws from RANDOM and the shared *RANDOM-STATE*
is not safe for concurrent use."
  (let ((learning-rate (learning-rate parameters))
        (drop-out-threshold (drop-out-threshold parameters))
        (leaf-vector (hash-table-keys-vector active-leafs))
        (sources (hash-table-keys-vector previously-active-neurons)))
    (when (plusp (length sources))
      (let ((updated (lparallel:pmap 'vector
                                     (lambda (source-neuron)
                                       (let ((*random-state* (make-random-state t)))
                                         (reinforce-one-source source-neuron weights active-neurons leaf-vector learning-rate drop-out-threshold)))
                                     sources)))
        (loop for source-neuron across sources
              for result across updated do
          (merge-reinforced-source source-neuron result weights))))))
(defun hash-table-keys-vector (hash-table)
  "Snapshot the keys of HASH-TABLE into a vector."
  (let ((keys '()))
    (maphash-keys (lambda (key) (push key keys)) hash-table)
    (coerce (nreverse keys) 'vector)))

(defun distinct-leafs-vector (leafs)
  "Vector of distinct leaves in LEAFS, in first-appearance order."
  (let ((seen (make-hash-table :test 'eq))
        (result '()))
    (loop for i from 0 below (length leafs)
          for leaf = (aref leafs i)
          unless (gethash leaf seen)
            do (setf (gethash leaf seen) t)
               (push leaf result))
    (coerce (nreverse result) 'vector)))

(defun make-neuron ()
  (make-instance 'neuron))
(defun ensure-column-initialization (column cells-per-column)
  ;; Guard on slot binding, not just class: a column-leaf made without
  ;; :neurons would otherwise pass the typep check and fail on column-neurons.
  (unless (and (typep column 'column-leaf)
               (slot-boundp column '%neurons)
               (slot-value column '%neurons))
    (change-class column 'column-leaf
                  :neurons (map-into (make-array cells-per-column :element-type t) #'make-neuron))))

(defun surprise-factor (leafs-count bursting-leafs-count)
  "Calculates surprise-factor based on the ratio of leafs not predicted by neurons to all active leafs."
  (declare (type fixnum leafs-count bursting-leafs-count))
  (assert (not (zerop leafs-count)))
  (coerce (/ bursting-leafs-count leafs-count) 'single-float))

(defun handle-leafs (htm leafs &optional parallel)
  "Run one temporal step of the HTM pipeline over LEAFS.

LEAFS is the vector of leaves (one per tree) spatially pooled for a single
data point. Selects the active leafs and ensures their columns are
initialized; propagates distal activity from previously-active neurons;
resolves column activation, bursting any column in which no neuron exceeded
the activation threshold. Computes the surprise factor for this step
(bursting/active ratio), then applies false-positive decay and Hebbian
reinforcement of active synapses, and rotates the active-neuron state for
the next step.

PARALLEL, when true, parallelizes the intra-step phases (column
initialization, distal activation, column resolution, decay and
reinforcement) across the distinct leafs / previously-active sources.
Each phase is still separated by a barrier, and the temporal order of
steps is unchanged.

Returns the surprise factor of this step as a single-float."
  (bind ((parameters (htm-parameters htm))
         (state (htm-state htm))
         ((:accessors previously-active-neurons currently-active-neurons) state)
         (activity-hash-table (activity-hash-table state))
         (weights (weights htm))
         (num-trees (length leafs))
         (active-leafs (active-leafs state)))
    (clrhash activity-hash-table)
    (if parallel
        ;; Initialize each distinct leaf exactly once, in parallel.
        (let ((distinct (distinct-leafs-vector leafs)))
          (when (plusp (length distinct))
            (lparallel:pmap 'vector
                            (lambda (leaf)
                              (ensure-column-initialization leaf (cells-per-column parameters)))
                            distinct)
            (loop for leaf across distinct do
              (setf (gethash leaf active-leafs) t))))
        (iterate
          (with cells-per-column = (cells-per-column parameters))
          (for i from 0 below num-trees)
          (for leaf = (aref leafs i))
          (setf (gethash leaf active-leafs) t)
          (ensure-column-initialization leaf cells-per-column)))
    ;; For each previously-active source neuron, propagate distal activity
    ;; to target neurons that have weights from it (through all connected
    ;; leaves; spatial filtering happens in resolve-column-activation)
    (if parallel
        (compute-distal-activation-parallel weights previously-active-neurons activity-hash-table)
        (compute-distal-activation weights previously-active-neurons activity-hash-table))
    (bind ((bursting-count (if parallel
                               (resolve-column-activation-parallel active-leafs
                                                                   activity-hash-table
                                                                   currently-active-neurons
                                                                   parameters)
                               (resolve-column-activation active-leafs
                                                          activity-hash-table
                                                          currently-active-neurons
                                                          parameters)))
           ;; Surprise-factor based on bursting ratio, before we reset state
           (surprise-factor (surprise-factor (hash-table-count active-leafs) bursting-count)))
      (if parallel
          (decay-false-positive-weights-parallel weights previously-active-neurons currently-active-neurons parameters)
          (decay-false-positive-weights weights previously-active-neurons currently-active-neurons parameters))
      (if parallel
          (reinforce-active-synapses-parallel previously-active-neurons currently-active-neurons active-leafs weights parameters)
          (reinforce-active-synapses previously-active-neurons currently-active-neurons active-leafs weights parameters))
      ;; Prepare state for the next cycle
      (rotatef currently-active-neurons previously-active-neurons)
      (clrhash currently-active-neurons)
      (clrhash active-leafs)
      surprise-factor)))
(defun handle-input (htm data &optional parallel)
  "Process DATA through the HTM temporal pipeline, one time step per row.

DATA is a data matrix (or simple array of rows) in sequence order; each
row is one observation. The ensemble spatially pools every row into one
leaf per tree; rows are then fed to HANDLE-LEAFS in order, which updates
distal activity, resolves column activation, applies the Hebbian weight
update and rotates internal state for the next step.

PARALLEL, when true, parallelizes the spatial pooling phase
(SL.ENSEMBLE:LEAFS) and the intra-step phases of HANDLE-LEAFS; the
temporal loop over rows stays sequential, since each step depends on the
previous step's active neurons and learned weights.

Returns a (rows x 1) single-float data matrix whose i-th element is the
surprise factor of time step i."
  (bind ((ensemble (htm-ensemble htm))
         (data (sl.data:wrap data))
         (leafs (the sl.data:universal-data-matrix
                     (sl.ensemble:leafs ensemble data parallel)))
         (dims (sl.data:data-matrix-dimensions leafs))
         (num-results (first dims))
         (result (sl.data:make-data-matrix num-results 1)))
    (cl-progress-bar:with-progress-bar (num-results "HTM...")
      (iterate
        (for i from 0 below num-results)
        (for point-leafs = (sl.data:mref leafs i 0))
        (setf (sl.data:mref result i 0) (handle-leafs htm point-leafs parallel))
        (cl-progress-bar:update 1)))
    result))
(defun reset-state (htm &aux (state (htm-state htm)))
  (clrhash (currently-active-neurons state))
  (clrhash (previously-active-neurons state)))
