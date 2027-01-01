Evaluators
==========

An evaluator scores the candidates. To write your own, subclass
:class:`naskit.BaseEvaluator` and implement ``optimize``.

.. autoclass:: naskit.ImageClassificationEvaluator

.. autoclass:: naskit.QueryableBenchmarkEvaluator

.. autoclass:: naskit.ZeroCostEvaluator

Base class
----------

.. autoclass:: naskit.BaseEvaluator
