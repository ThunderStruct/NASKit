Search Spaces
=============

A search space samples, mutates and compiles architectures. To write your own,
subclass :class:`naskit.BaseSearchSpace`.

.. autoclass:: naskit.MacroSearchSpace

.. autoclass:: naskit.NASBenchSearchSpace

Experimental
------------

.. autoclass:: naskit.CellSearchSpace

Base class
----------

.. autoclass:: naskit.BaseSearchSpace

Compiled networks
-----------------

``compile`` turns a sampled architecture into a ``Network``, which is both a
PyTorch module and a NetworkX graph.

.. autoclass:: naskit.src.search_space.model.network.Network
   :exclude-members: __init__, compile, parameters, cuda, cpu, to, serialize
