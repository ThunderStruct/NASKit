Operations
==========

These are the operations a search space can sample from. ``HYPERPARAMS`` lists
the values that are searched over; only the ones that are valid for the actual
input shape are considered. Operations are passed to the search space as
classes, without creating them first:

.. code-block:: python

   from naskit import MacroSearchSpace, composite_ops, reduction_ops

   search_space = MacroSearchSpace(
       num_vertices=6,
       operations=[composite_ops.ConvBnReLUBlock, reduction_ops.MaxPool2d]
   )

Composite
---------

In ``naskit.composite_ops``:

.. automodule:: naskit.src.search_space.operations.composite_ops
   :exclude-members: __init__, forward, flops, get_partials, OPERATION_TYPE

Reduction
---------

In ``naskit.reduction_ops``:

.. automodule:: naskit.src.search_space.operations.reduction_ops
   :exclude-members: __init__, forward, flops, get_partials, OPERATION_TYPE

Activation
----------

In ``naskit.activation_ops``:

.. automodule:: naskit.src.search_space.operations.activation_ops
   :exclude-members: __init__, forward, flops, get_partials, OPERATION_TYPE

Feature extraction (experimental)
---------------------------------

In ``naskit.fe_operations``:

.. automodule:: naskit.src.search_space.operations.fe_operations
   :exclude-members: __init__, forward, flops, get_partials, OPERATION_TYPE

Normalization (experimental)
----------------------------

In ``naskit.norm_ops``:

.. automodule:: naskit.src.search_space.operations.norm_ops
   :exclude-members: __init__, forward, flops, get_partials, OPERATION_TYPE

Base class
----------

To write your own operation, subclass ``AbstractOperation``, as shown in
:doc:`../user_guide/examples`. It is imported from
``naskit.src.search_space.operations.searchable_operation``.

.. autoclass:: naskit.src.search_space.operations.searchable_operation.AbstractOperation
   :inherited-members: Module
   :exclude-members: __new__
