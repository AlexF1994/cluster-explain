Metrics
=======

Metric classes calculate a separate contribution for each feature. They do not
sum contributions across features.

* ``euclidean`` returns the squared feature difference, ``(x - y) ** 2``, and a
  gradient of ``2 * (x - y)``.
* ``manhatten`` is the package's existing spelling for Manhattan distance. It
  returns ``abs(x - y)`` and the coordinate sign as its gradient. At equal
  coordinates, where the derivative is not unique, the implementation chooses the
  zero subgradient.

Unknown names raise :class:`cxplain.errors.MetricNotImplementedError`.

.. automodule:: cxplain.metrics
   :members:
