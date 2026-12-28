Explainers
==========

All explainers accept nonempty, finite, real numeric data with shape
``(n_observations, n_features)``. Array-like numeric inputs are converted to
floating-point arrays. Cluster predictions must have one value per observation.
Feature names, when supplied, must be unique strings and match the feature count.

Explain-before-fit
------------------

Model-based explainers must be fitted before ``explain()`` is called. Calling
``explain()`` first raises :class:`cxplain.errors.NotFittedError`. The exception
is also raised by ``BaseExplainer`` subclasses for missing fitted state.
:class:`cxplain.gradient.GradientExplainer` is ready at construction because it
requires no learned surrogate model.

XKM
---

.. automodule:: cxplain.xkm
   :members:

``XkmExplainer`` supports four flavours:

* ``next_best`` compares the assigned center with the closest alternative center
  for each feature.
* ``all`` compares the assigned-center distance with the sum of distances to all
  centers.
* ``within_scatter`` scores the assigned feature distance after weighting it by
  the assigned cluster size.
* ``scatter_ratio`` compares assigned-cluster scatter with scatter from the other
  clusters, weighted by cluster size.

The ``next_best`` flavour requires at least two centers and returns zero when both
compared distances are zero. ``all`` and ``scatter_ratio`` preserve negative
infinity when their total or alternative-distance denominator is zero. These
infinities intentionally propagate into cluster and global means; consumers must
handle them explicitly.

Set ``chunk_size`` to a positive integer to process observations in batches and
avoid storing the full ``(n_observations, n_clusters, n_features)`` distance
tensor. ``None`` keeps the original dense behavior. Chunked and dense modes return
the same relevance scores. Chunking is opt-in because measurements show its
runtime benefit depends on workload size.

ExKMC
-----

.. automodule:: cxplain.exkmc
   :members:

``ExKMCExplainer`` requires a fitted scikit-learn ``KMeans`` model. The tree uses
its center count and validates the fitted centers against the supplied data.

NEON
----

.. automodule:: cxplain.neon
   :members:

NEON supports ``propagation="legacy"`` and ``propagation="new"``. The default
legacy rule preserves historical behavior. The new rule uses cross-cluster
midpoints during positive-input propagation. Predictions must identify valid
centers, and margins must be finite and positive; ties and non-nearest assignments
raise ``ValueError`` rather than producing undefined explanations.

Tree-based explanations
-----------------------

.. automodule:: cxplain.tree
   :members:

Decision-tree and random-forest explainers fit a surrogate classifier to the
cluster labels and expose its feature importances as global relevance.

Shapley values
--------------

.. automodule:: cxplain.shap
   :members:

``ShapExplainer`` selects the SHAP output for each observation's assigned class.
Numeric, negative, non-contiguous, and string class labels are supported and
preserved in cluster-level results. Constant single-class data uses zero SHAP
attribution with the explicit one-class output shape.

Gradient-based explanations
---------------------------

.. automodule:: cxplain.gradient
   :members:

Gradient pointwise relevance remains signed. By default,
``enable_abs_calculation=True`` applies absolute values only when cluster and
global relevance are aggregated; set it to ``False`` to aggregate signed values.
