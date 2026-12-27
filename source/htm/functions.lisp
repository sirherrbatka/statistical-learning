(cl:in-package #:statistical-learning.htm)

;;; Temporal-memory pipeline for one data point (HANDLE-LEAVES)
;;; and for a whole data set (HANDLE-INPUT). Weights are stored
;;; as nested hash tables: Source -> Leaf -> Target -> Weight.
;;; A source is a neuron that fired in the previous step; a leaf
;;; is a spatial-pooler column (one per tree); a target is a
;;; neuron in that column. The phases below run in a fixed
;;; order and are separated by barriers in the parallel
;;; variants, so the temporal semantics are identical whether
;;; PARALLEL is true or not.


(defun burst-column (neurons result-hash-table)
  "Activate all neurons in a column to signal a prediction error.

When spatial pooling selects a leaf but no neuron within it exceeded the
prediction threshold, bursting activates every cell in that column by setting
them to T in RESULT-HASH-TABLE. This signals surprise and triggers learning
for unexpected input contexts."
  ;; Every cell fires, not just the strongest: a burst is the
  ;; temporal memory's "I had no prediction" signal, and the
  ;; subsequent learning uses all cells as targets.
  (map nil
       (lambda (neuron)
         (setf (gethash neuron result-hash-table) t))
       neurons))

(defun sum-distal-weights (activity-hash-table neuron-weight-table)
  "Accumulate distal weights for a set of target neurons.

Iterates over NEURON-WEIGHT-TABLE (Target -> Weight) and adds each weight to
the corresponding neuron's running total in ACTIVITY-HASH-TABLE, initializing
missing entries to 0.0 before incrementing."
  ;; The default 0.0 makes this safe for targets that receive
  ;; activation from only one source.
  (maphash (lambda (neuron weight)
             (incf (gethash neuron activity-hash-table 0.0) weight))
           neuron-weight-table))

(defun propagate-one-source-distal-activity (leaf-weights activity-hash-table)
  "Propagate distal activation from a single previously-active source neuron.

Iterates over all leaves connected to this source (via LEAF-WEIGHTS, which maps
Leaf -> Target -> Weight) and accumulates synapse weights into
ACTIVITY-HASH-TABLE for every reachable target neuron across spatial contexts."
  ;; LEAF-WEIGHTS is the middle level of the weights tree: one
  ;; Target -> Weight table per leaf this source connects to.
  (maphash-values (lambda (neuron-weights-leaves-weights)
                    (sum-distal-weights activity-hash-table
                                        neuron-weights-leaves-weights))
                  leaf-weights))

(defun compute-distal-activation (weights previously-active-neurons activity-hash-table)
  "Propagate temporal context from previously-active source neurons to their targets.

Iterates over PREVIOUSLY-ACTIVE-NEURONS and, for each source that has entries
in WEIGHTS (stored as Source -> Leaf -> Target -> Weight), accumulates
distal activation into ACTIVITY-HASH-TABLE by summing incoming synapse
weights across all connected leaves and target neurons.

This phase runs before column resolution: it populates the activity table
for the entire network, not just spatially active regions. Column-level
filtering against ACTIVE-LEAVES happens later in RESOLVE-COLUMN-ACTIVATION."
  ;; Only sources with learned weights contribute; a neuron that
  ;; fired last step but has no synapses yet is a no-op here.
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
  ;; Snapshot the sources that actually have weights first: a source
  ;; without an entry contributes nothing, and PMAP should not be
  ;; spawned for it.
  (let ((sources (vect)))
    (maphash-keys (lambda (neuron)
                    (when-let ((column-table (gethash neuron weights)))
                      (vector-push-extend (cons neuron column-table) sources)))
                  previously-active-neurons)
    (unless (emptyp sources)
      (let ((partials (lparallel:pmap 'vector
                                      (lambda (source)
                                        (let ((local (make-hash-table :test 'eq)))
                                          (propagate-one-source-distal-activity (cdr source) local)
                                          local))
                                      sources)))
        ;; Merge the private partials into the shared table, one
        ;; source at a time, so only this thread ever writes it.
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
         ;; Qualifiers in column order; ties in SELECT-TOP-N then
         ;; break deterministically toward the earlier cell.
         (cands (make-array (length neurons) :fill-pointer 0 :element-type t)))
    ;; Only cells above the threshold can win; below-threshold cells
    ;; are invisible to the competition.
    (iterate
      (for n in-vector neurons)
      (when (> (gethash n activity-hash-table 0.0) threshold)
        (vector-push-extend n cands)))
    (if (emptyp cands)
        ;; Nothing was predicted: the whole column fires (burst).
        (values neurons t)
        ;; Competition: keep only the k strongest qualifiers.
        (progn
          (select-top-n cands k :key (lambda (n) (gethash n activity-hash-table 0.0)))
          (values (subseq cands 0 (min (length cands) k)) nil)))))

(defun resolve-column-activation (active-leaves activity-hash-table
                                   currently-active-neurons parameters)
  "Resolve column activation based on distal prediction activity.

For each spatially active leaf, RESOLVE-LEAF-ACTIVATION picks the winners
(or bursts the whole column when no cell exceeded the threshold), and
the winners are activated in CURRENTLY-ACTIVE-NEURONS.

Returns the number of leaves that burst during this time step."
  (let ((bursting-count 0))
    (loop for leaf being the hash-keys of active-leaves do
      ;; Decide first, then apply: the decision itself is pure, so
      ;; this function can be split into a parallel decide + apply.
      (multiple-value-bind (winners burst-p)
          (resolve-leaf-activation leaf activity-hash-table parameters)
        (when burst-p (incf bursting-count))
        (loop for n across winners do
          (setf (gethash n currently-active-neurons) t))))
    bursting-count))

(defun resolve-column-activation-parallel (active-leaves activity-hash-table
                                           currently-active-neurons parameters)
  "Parallel version of RESOLVE-COLUMN-ACTIVATION.

Each leaf's neurons are disjoint from every other leaf's, so decisions
are made concurrently and applied sequentially afterwards; the shared
CURRENTLY-ACTIVE-NEURONS table is never mutated by workers."
  (let ((leaves (hash-table-keys-vector active-leaves)))
    (if (zerop (length leaves))
        0
        (let ((decisions (lparallel:pmap 'vector
                                         (lambda (leaf)
                                           (multiple-value-bind (winners burst-p)
                                               (resolve-leaf-activation leaf activity-hash-table parameters)
                                             (list winners burst-p)))
                                         leaves)))
          ;; Apply in leaf order: the only shared state is
          ;; CURRENTLY-ACTIVE-NEURONS, and it is written sequentially.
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
    ;; Walk one leaf at a time: each leaf's targets are independent,
    ;; so the decayed leaf table can be built wholesale and either
    ;; kept or dropped as a unit.
    (maphash (lambda (leaf leaf-targets)
               (let ((decayed (make-hash-table :test 'eq)))
                 (maphash (lambda (target-neuron weight)
                            (if (gethash target-neuron currently-active-neurons)
                                ;; True positive: predicted and fired.
                                (setf (gethash target-neuron decayed) weight)
                                ;; False positive: shrink, prune if too weak.
                                (let ((new-weight (* weight multiplier)))
                                  (when (>= new-weight drop-out-threshold)
                                    (setf (gethash target-neuron decayed) new-weight)))))
                          leaf-targets)
                 ;; A leaf whose targets all decayed away disappears.
                 (when (plusp (hash-table-count decayed))
                   (setf (gethash leaf result) decayed))))
             source-table)
    result))

(defun merge-decayed-source (source-neuron decayed weights)
  "Merge DECAYED (leaf -> target -> weight) for SOURCE-NEURON into WEIGHTS.

An empty DECAYED reclaims the source table from WEIGHTS."
  ;; An empty result means every synapse from this source was pruned;
  ;; drop the source entirely instead of leaving an empty table behind.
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
  ;; Decay is multiplicative: a weight w becomes w * (1 - decay-rate)
  ;; each step it misses, so it fades geometrically instead of
  ;; vanishing in one step.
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
        ;; Only sources that actually have weights need work; sources
        ;; without an entry would just produce an empty decay.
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
        ;; PMAP preserves order, so DECAYED lines up with SOURCES.
        (loop for source-neuron in sources
              for result across decayed
              :do (merge-decayed-source source-neuron result weights))))))

(defun learn-distal-weights (leaf-weights active-neurons column-neurons learning-rate drop-out-threshold)
  "Update distal weights for one (source, leaf) context. Only targets that are
both in COLUMN-NEURONS and currently in ACTIVE-NEURONS are reinforced
(true positives) or newly formed (false negatives), keeping each synapse
scoped to its own spatial context."
  ;; Only cells that fired this step are learned into; the rest of the
  ;; column is left to DECAY-ONE-SOURCE.
  (iterate
    (for target in-vector column-neurons)
    (when (gethash target active-neurons)
      ;; Existing synapse: Hebbian move toward 1.0, scaled by the
      ;; remaining headroom so weights asymptote instead of overshooting.
      (if-let ((old-weight (gethash target leaf-weights)))
        (setf (gethash target leaf-weights)
              (min 1.0 (+ old-weight (* learning-rate (- 1.0 old-weight)))))
        ;; No synapse yet: form one just above the drop-out threshold,
        ;; so it survives at least one decay pass.
        (setf (gethash target leaf-weights) (min 1.0 (+ drop-out-threshold (random learning-rate))))))))

(defun reinforce-one-source (source-neuron weights active-neurons active-leaves learning-rate drop-out-threshold)
  "Compute reinforced synapses for one previously-active SOURCE-NEURON.

Returns a fresh hash-table (leaf -> target -> weight) holding, for each
spatially active leaf, the updated leaf table: a private copy of the
existing one (if any) with LEARN-DISTAL-WEIGHTS applied. WEIGHTS is
read-only here, so distinct sources may be computed concurrently; the
caller merges the results into WEIGHTS sequentially."
  (let ((result (make-hash-table :test 'eq))
        (source-table (gethash source-neuron weights)))
    ;; Only spatially active leaves get synapses: a leaf that was not
    ;; selected this step has no column to learn into.
    (loop for leaf across active-leaves do
      (let ((leaf-weights (make-hash-table :test 'eq)))
        ;; Start from the existing weights so reinforcement is
        ;; incremental rather than from scratch.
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
  "Merge UPDATED (leaf -> target -> weight) for SOURCE-NEURON into WEIGHTS.

Called only from the sequential side: each leaf table in UPDATED
replaces the stored one wholesale, since REINFORCE-ONE-SOURCE already
copied the pre-existing weights into it."
  (let ((source-table (ensure (gethash source-neuron weights)
                              (make-hash-table :test 'eq))))
    (maphash (lambda (leaf leaf-weights)
               (setf (gethash leaf source-table) leaf-weights))
             updated)))

(defun reinforce-active-synapses (previously-active-neurons active-neurons active-leaves weights parameters)
  "Update distal synapses for all neurons in PREVIOUSLY-ACTIVE-NEURONS.

For each previously-active source neuron, lazily initializes the intermediate
hash-tables mapping source -> leaf (skipping inactive leaves) -> target,
and then delegates to LEARN-DISTAL-WEIGHTS to reinforce or form connections."
  ;; Snapshot ACTIVE-LEAVES once: REINFORCE-ONE-SOURCE iterates over it
  ;; per source, and a vector is cheaper than re-walking the table.
  (let ((learning-rate (learning-rate parameters))
        (drop-out-threshold (drop-out-threshold parameters))
        (leaf-vector (hash-table-keys-vector active-leaves)))
    (loop for source-neuron across (hash-table-keys-vector previously-active-neurons) do
      (merge-reinforced-source source-neuron
                               (reinforce-one-source source-neuron weights active-neurons leaf-vector learning-rate drop-out-threshold)
                               weights))))
(defun reinforce-active-synapses-parallel (previously-active-neurons active-neurons active-leaves weights parameters)
  "Parallel version of REINFORCE-ACTIVE-SYNAPSES.

Sources are partitioned by source neuron: each worker computes its
source's updated leaf tables from a read-only snapshot of WEIGHTS, and
the results are merged sequentially, so WEIGHTS is never mutated by
workers. Each worker gets a fresh random state, since
LEARN-DISTAL-WEIGHTS draws from RANDOM and the shared *RANDOM-STATE*
is not safe for concurrent use."
  (let ((learning-rate (learning-rate parameters))
        (drop-out-threshold (drop-out-threshold parameters))
        (leaf-vector (hash-table-keys-vector active-leaves))
        (sources (hash-table-keys-vector previously-active-neurons)))
    ;; Skip the pmap entirely when nothing was active last step.
    (when (plusp (length sources))
      (let ((updated (lparallel:pmap 'vector
                                     (lambda (source-neuron)
                                       (let ((*random-state* (make-random-state t)))
                                         (reinforce-one-source source-neuron weights active-neurons leaf-vector learning-rate drop-out-threshold)))
                                     sources)))
        ;; PMAP preserves order, so UPDATED lines up with SOURCES.
        (loop for source-neuron across sources
              for result across updated do
          (merge-reinforced-source source-neuron result weights))))))

(defun hash-table-keys-vector (hash-table)
  "Snapshot the keys of HASH-TABLE into a vector.

The snapshot is taken before any worker runs, so parallel phases can
iterate over a stable vector instead of a hash table that a sibling
worker might be mutating. The vector is pre-sized to the table's
count and grown with VECTOR-PUSH-EXTEND from fill pointer 0."
  (let ((keys (make-array (hash-table-count hash-table) :fill-pointer 0)))
    (maphash-keys (lambda (key) (vector-push-extend key keys))
                  hash-table)
    keys))

(defun distinct-leaves-vector (leaves)
  "Vector of distinct leaves in LEAVES, in first-appearance order.

LEAVES has one entry per tree, so the same leaf object can appear
several times in one step. Deduplicating matters for parallel column
initialization: CHANGE-CLASS on the same object from two workers
would race. The result is pre-sized to (length LEAVES) and grown with
VECTOR-PUSH-EXTEND, so its fill pointer ends at the distinct count."
  (let ((seen (make-hash-table :test 'eq))
        (result (make-array (length leaves) :fill-pointer 0 :element-type t)))
    (loop for i from 0 below (length leaves)
          for leaf = (aref leaves i)
          unless (gethash leaf seen)
            do (setf (gethash leaf seen) t)
               (vector-push-extend leaf result))
    result))

(defun make-neuron ()
  (make-instance 'neuron))

(defun ensure-column-initialization (column cells-per-column)
  ;; A leaf arrives here as an arbitrary tree leaf (e.g. an isolation
  ;; leaf). On first sight it is converted in place into a COLUMN-LEAF
  ;; holding CELLS-PER-COLUMN fresh neurons; later steps reuse them.
  ;; Guard on slot binding, not just class: a column-leaf made without
  ;; :neurons would otherwise pass the typep check and fail on column-neurons.
  (unless (and (typep column 'column-leaf)
               (slot-boundp column '%neurons)
               (slot-value column '%neurons))
    (change-class column 'column-leaf
                  :neurons (map-into (make-array cells-per-column :element-type t) #'make-neuron))))

(defun surprise-factor (leaves-count bursting-leaves-count)
  "Surprise of one step: the fraction of active leaves whose columns
burst (i.e. no cell was predicted well enough to fire). 1.0 means
nothing was predicted; 0.0 means every active column had a predicted
winner. Returns a single-float in [0, 1]."
  (declare (type fixnum leaves-count bursting-leaves-count))
  ;; A step with no active leaves has no meaningful surprise; callers
  ;; (HANDLE-LEAVES) always pass at least one.
  (assert (not (zerop leaves-count)))
  (coerce (/ bursting-leaves-count leaves-count) 'single-float))

(defun handle-leaves (htm leaves &optional parallel)
  "Run one temporal step of the HTM pipeline over LEAVES.

LEAVES is the vector of leaves (one per tree) spatially pooled for a single
data point. Selects the active leaves and ensures their columns are
initialized; propagates distal activity from previously-active neurons;
resolves column activation, bursting any column in which no neuron exceeded
the activation threshold. Computes the surprise factor for this step
(bursting/active ratio), then applies false-positive decay and Hebbian
reinforcement of active synapses, and rotates the active-neuron state for
the next step.

PARALLEL, when true, parallelizes the intra-step phases (column
initialization, distal activation, column resolution, decay and
reinforcement) across the distinct leaves / previously-active sources.
Each phase is still separated by a barrier, and the temporal order of
steps is unchanged.

Returns the surprise factor of this step as a single-float."
  ;; Pull everything the phases need out of the HTM object once, so the
  ;; phases below work on plain hash tables and parameters.
  (bind ((parameters (htm-parameters htm))
         (state (htm-state htm))
         ((:accessors previously-active-neurons currently-active-neurons) state)
         (activity-hash-table (activity-hash-table state))
         (weights (weights htm))
         (num-trees (length leaves))
         (active-leaves (active-leaves state)))
    ;; A new step starts from an empty distal-activity accumulation.
    (clrhash activity-hash-table)
    ;; Phase 1 -- spatial selection: register every leaf as active and
    ;; make sure its column exists (change-class on first sight).
    ;; In parallel mode each distinct leaf is initialized exactly once;
    ;; duplicates in LEAVES would otherwise race on change-class.
    (if parallel
        (let ((distinct (distinct-leaves-vector leaves)))
          (when (plusp (length distinct))
            (lparallel:pmap 'vector
                            (lambda (leaf)
                              (ensure-column-initialization leaf (cells-per-column parameters)))
                            distinct)
            (loop for leaf across distinct do
              (setf (gethash leaf active-leaves) t))))
        (iterate
          (with cells-per-column = (cells-per-column parameters))
          (for i from 0 below num-trees)
          (for leaf = (aref leaves i))
          (setf (gethash leaf active-leaves) t)
          (ensure-column-initialization leaf cells-per-column)))
    ;; Phase 2 -- distal prediction: sum the synapse weights arriving
    ;; from last step's active neurons into the activity table. This
    ;; deliberately scans all leaves a source connects to; spatial
    ;; filtering against ACTIVE-LEAVES happens in phase 3.
    (if parallel
        (compute-distal-activation-parallel weights previously-active-neurons activity-hash-table)
        (compute-distal-activation weights previously-active-neurons activity-hash-table))
    ;; Phase 3 -- column resolution: decide, per active leaf, which
    ;; cells fire (or whether the whole column bursts). The surprise
    ;; factor is the bursting fraction, computed before learning so
    ;; it reflects this step's predictions, not the update.
    (bind ((bursting-count (if parallel
                               (resolve-column-activation-parallel active-leaves
                                                                   activity-hash-table
                                                                   currently-active-neurons
                                                                   parameters)
                               (resolve-column-activation active-leaves
                                                          activity-hash-table
                                                          currently-active-neurons
                                                          parameters)))
           (surprise-factor (surprise-factor (hash-table-count active-leaves) bursting-count)))
      ;; Phase 4 -- learning, in a fixed order: first decay synapses
      ;; whose targets did not fire (false positives), then reinforce
      ;; the ones that did. Decay must run first so a synapse that
      ;; fires this step is not decayed and then reinforced.
      (if parallel
          (decay-false-positive-weights-parallel weights previously-active-neurons currently-active-neurons parameters)
          (decay-false-positive-weights weights previously-active-neurons currently-active-neurons parameters))
      (if parallel
          (reinforce-active-synapses-parallel previously-active-neurons currently-active-neurons active-leaves weights parameters)
          (reinforce-active-synapses previously-active-neurons currently-active-neurons active-leaves weights parameters))
      ;; Phase 5 -- rotate state for the next step: this step's active
      ;; neurons become the "previously-active" sources, and the
      ;; fresh (old previously-active) table is cleared for reuse.
      (rotatef currently-active-neurons previously-active-neurons)
      (clrhash currently-active-neurons)
      (clrhash active-leaves)
      surprise-factor)))

(defun handle-input (htm data &optional parallel)
  "Process DATA through the HTM temporal pipeline, one time step per row.

DATA is a data matrix (or simple array of rows) in sequence order; each
row is one observation. The ensemble spatially pools every row into one
leaf per tree; rows are then fed to HANDLE-LEAVES in order, which updates
distal activity, resolves column activation, applies the Hebbian weight
update and rotates internal state for the next step.

PARALLEL, when true, parallelizes the spatial pooling phase
(SL.ENSEMBLE:LEAVES) and the intra-step phases of HANDLE-LEAVES; the
temporal loop over rows stays sequential, since each step depends on the
previous step's active neurons and learned weights.

Returns a (rows x 1) single-float data matrix whose i-th element is the
surprise factor of time step i."
  ;; Spatial pooling is done once, up front, for every row: it is a pure
  ;; function of the ensemble and the data, so it can run in parallel
  ;; without touching HTM state.
  (bind ((ensemble (htm-ensemble htm))
         (data (sl.data:wrap data))
         (leaves (the sl.data:universal-data-matrix
                     (sl.ensemble:leaves ensemble data parallel)))
         (dims (sl.data:data-matrix-dimensions leaves))
         (num-results (first dims))
         (result (sl.data:make-data-matrix num-results 1)))
    ;; The row loop itself is inherently sequential: step i reads the
    ;; active neurons and weights produced by step i-1.
    (cl-progress-bar:with-progress-bar (num-results "HTM...")
      (iterate
        (for i from 0 below num-results)
        (for point-leaves = (sl.data:mref leaves i 0))
        (setf (sl.data:mref result i 0) (handle-leaves htm point-leaves parallel))
        (cl-progress-bar:update 1)))
    result))

(defun reset-state (htm &aux (state (htm-state htm)))
  ;; Forget which neurons were active in the last two steps so the next
  ;; HANDLE-LEAVES starts from a clean temporal context. Learned WEIGHTS
  ;; are intentionally kept: resetting state must not erase training.
  (clrhash (currently-active-neurons state))
  (clrhash (previously-active-neurons state)))
