NASKit Documentation
====================

NASKit is a Neural Architecture Search (NAS) research framework with separable
search spaces, optimizers, evaluators and tasks. The supported surface is macro
DAG search with train-from-scratch image classification, plus optional
NASBench-101 querying.

What is supported
-----------------

**Supported**
   - Macro DAG search spaces with shape-aware operation assignment
   - Random search
   - Training and validating candidates on image classification tasks
   - Querying NASBench-101 instead of training (optional extra)

**Experimental** (the API may change)
   - ``GeneticAlgorithms`` and ``ReinforcementLearning`` optimizers
   - ``CellSearchSpace``, which searches for cells and stacks them into a network

**Not implemented**
   - Text and audio tasks, which exist only as placeholders
   - Continual learning

Contents
--------

.. toctree::
   :maxdepth: 2
   :caption: User Guide

   user_guide/installation
   user_guide/quickstart
   user_guide/concepts
   user_guide/examples

.. toctree::
   :maxdepth: 2
   :caption: Tutorials

   tutorials/basic_nas
   tutorials/cell_based_search

.. toctree::
   :maxdepth: 1
   :caption: API Reference

   api/controller
   api/search_spaces
   api/operations
   api/optimizers
   api/evaluators
   api/tasks

Indices
-------

* :ref:`genindex`
* :ref:`search`
