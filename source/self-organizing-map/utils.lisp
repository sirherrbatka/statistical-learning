(cl:in-package #:sl.som)


(defun subscripts (grid)
  (let* ((array-dimensions (array-dimensions grid))
         (generator (cl-ds.utils:cycle-over-address array-dimensions))
         (result (make-array (array-total-size grid))))
    (map-into result generator)
    result))


(-> manhattan-distance (t t) single-float)
(defun manhattan-distance (a b)
  (iterate
    (declare (type single-float result))
    (with result = 0.0)
    (for ea in a)
    (for eb in b)
    (incf result (abs (- ea eb)) )
    (finally (return (the single-float result)))))


(defun all-manhattan-distances (grid)
  (cl-ds.utils:make-distance-matrix-from-vector 'single-float
                                                #'manhattan-distance
                                                (subscripts grid)
                                                :initial-element 0.0))


(defun units-data-matrix (units)
  (iterate
    (with data-points-count = (array-total-size units))
    (with attributes-count = (length (row-major-aref units 0)))
    (with result = (sl.data:make-data-matrix data-points-count
                                             attributes-count))
    (for i from 0 below data-points-count)
    (for unit = (row-major-aref units i))
    (iterate
      (for j from 0 below attributes-count)
      (setf (sl.data:mref result i j) (aref unit j)))
    (finally (return result))))


(defun jaccard-distance (leaves-1 leaves-2)
  (let ((length-1 (length leaves-1))
        (length-2 (length leaves-2)))
    (assert (= length-1 length-2))
    (iterate
      (with result = length-1)
      (for i from 0 below length-1)
      (when (eq (aref leaves-1 i)
                (aref leaves-2 i))
        (decf result))
      (finally (return result)))))


(defun update-units (state iteration units-container training-data)
  (let* ((training-parameters (sl.mp:training-parameters state))
         (parallel (parallel training-parameters))
         (distances (all-distances state))
         (weights (weights state))
         (sample (index units-container))
         (weight (sl.opt:weight-at weights sample))
         (decay (~> state sl.mp:training-parameters decay))
         (iterations (number-of-iterations training-parameters))
         (alpha (alpha decay (initial-alpha training-parameters) iteration iterations))
         (sigma (sigma decay (initial-sigma state) iteration iterations))
         (best-matching-unit
           (find-best-matching-unit training-parameters
                                    units-container))
         (units (units units-container))
         (all-indexes (all-indexes state)))
    (declare (type sl.data:data-matrix training-data)
             (type single-float alpha sigma weight)
             (type fixnum best-matching-unit)
             (type grid units))
    (flet ((update-weight (unit-index)
             (declare (type array-index unit-index))
             (iterate
               (declare (type fixnum i)
                        (type unit unit)
                        (type single-float h distance))
               (with distance = (if (= unit-index best-matching-unit)
                                    0.0
                                    (cl-ds.utils:mref distances
                                                      unit-index
                                                      best-matching-unit)))
               (with h = (~> (/ distance sigma)
                             cl-ds.utils:square
                             -
                             exp
                             (* alpha)
                             (* weight)))
               (with unit = (row-major-aref units unit-index))
               (for i from 0 below (length unit))
               (for v = (sl.data:mref training-data sample i))
               (decf #1=(aref unit i)
                     (* h (- #1# v))))))
      (funcall (if parallel #'lparallel:pmap #'map)
               nil
               #'update-weight
               all-indexes))))


(defun make-unit (attributes-count random-ranges)
  (lret ((result (make-array attributes-count
                             :element-type 'single-float)))
    (map-into result (curry #'random-in-range -1.0 1.0))
    (unless (null random-ranges)
      (map-into result
                (compose (rcurry #'coerce 'single-float)
                         (curry #'apply #'random-in-range))
                random-ranges))
    result))


(defun make-grid (grid-dimensions attributes-count random-ranges)
  (lret ((result (make-array grid-dimensions :element-type 'unit)))
    (map-into (cl-ds.utils:unfold-table result)
              (curry #'make-unit attributes-count random-ranges))))
