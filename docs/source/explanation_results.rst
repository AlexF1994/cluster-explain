Explanation results
===================

``ExplainedClustering`` provides pointwise, cluster, and global relevance when an
explainer produces that level. Pointwise results retain observation order and
cluster-level results retain original cluster labels, including non-contiguous or
string labels. Feature-column order is preserved. Global-only explainers return a
one-dimensional global series, including for a one-feature data set.

Result equality is label-aware and compares floating-point values with tolerance.
Matching signed infinities compare equal; NaNs compare unequal.

.. automodule:: cxplain.base_explainer
   :members:
