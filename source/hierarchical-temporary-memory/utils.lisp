(cl:in-package #:statistical-learning.htm)

;;; Top-N selection by an in-place min-heap, used by
;;; RESOLVE-LEAF-ACTIVATION to pick the WINNERS-PER-COLUMN
;;; strongest cells of a column.
;;;
;;; The heap lives in the first N slots of the caller's vector and
;;; is destructive: SELECT-TOP-N returns the *same* vector, with
;;; the N largest elements (by KEY) in the first N slots, unordered
;;; among themselves. The remaining slots hold the evicted
;;; elements, also in no particular order.
;;;
;;; Invariant maintained by SIFT-UP / SIFT-DOWN: the root
;;; (slot 0) holds the smallest key among the first N slots, so
;;; SELECT-TOP-N only has to compare each remaining element
;;; against the root -- the current N-th best -- to decide
;;; whether it belongs in the top N.

(defun sift-up (heap idx key)
  ;; Step 1: the parent of IDX in a binary heap stored as an array
  ;; is at (floor (/ (1- idx) 2)).
  (let ((parent (floor (/ (1- idx) 2))))
    ;; Step 2: stop at the root, or when the parent is not larger
    ;; than IDX -- the heap invariant already holds above IDX.
    (when (and (> idx 0)
               (> (funcall key (aref heap parent))
                  (funcall key (aref heap idx))))
      ;; Step 3: swap IDX with its parent, then repeat from the
      ;; parent's slot: the element may still be smaller than
      ;; *its* parent.
      (rotatef (aref heap idx) (aref heap parent))
      (sift-up heap parent key))))

(defun sift-down (heap idx key size)
  ;; Step 1: the children of IDX are at 2*idx+1 and 2*idx+2.
  ;; Only the first SIZE slots belong to the heap.
  (let* ((left (+ (* 2 idx) 1))
         (right (+ (* 2 idx) 2))
         (smallest idx))
    ;; Step 2: pick the smaller child, if either child is smaller
    ;; than the current element.
    (when (and (< left size)
               (< (funcall key (aref heap left))
                  (funcall key (aref heap smallest))))
      (setf smallest left))
    (when (and (< right size)
               (< (funcall key (aref heap right))
                  (funcall key (aref heap smallest))))
      (setf smallest right))
    ;; Step 3: if a child is smaller, swap with it and repeat from
    ;; the child's slot; otherwise the invariant holds below IDX.
    (when (/= smallest idx)
      (rotatef (aref heap idx) (aref heap smallest))
      (sift-down heap smallest key size))))

(defun select-top-n (vector n &key (key #'identity))
  "Returns the vector with the n largest elements moved to the front using an in-place min-heap.
   :key allows providing a function to extract the weight of an element."
  (let ((len (length vector)))
    (cond
      ;; Step 0a: nothing to select.
      ((<= n 0) vector)
      ;; Step 0b: everything is already in the top N.
      ((>= n len) vector)
      (t
       ;; Step 1: build a min-heap over the first N elements, one
       ;; insertion at a time. After this loop the root is the
       ;; smallest of the first N -- the current N-th best.
       (dotimes (i n)
         (sift-up vector i key))
       ;; Step 2: scan the rest. Any element beating the root
       ;; displaces it and takes the root slot; SIFT-DOWN then
       ;; restores the heap within the first N slots. Elements
       ;; that do not beat the root are ignored.
       (loop for i from n below len
             for val = (aref vector i)
             do (when (> (funcall key val) (funcall key (aref vector 0)))
                  (setf (aref vector 0) val)
                  (sift-down vector 0 key n)))
       ;; Step 3: the first N slots now hold the top N (unordered).
       vector))))
