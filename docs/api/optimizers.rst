Optimizers
==========

An optimizer decides which architectures to evaluate next. To write your own,
subclass :class:`naskit.BaseOptimizer` and implement ``sample``.

.. autoclass:: naskit.RandomSearch

Experimental
------------

.. autoclass:: naskit.GeneticAlgorithms

.. autoclass:: naskit.ReinforcementLearning

Base class
----------

.. autoclass:: naskit.BaseOptimizer

.. autoclass:: naskit.Candidate
