Core Concepts
=============

A NASKit experiment has four parts:

1. A **search space** defines and samples architectures.
2. An **optimizer** decides which architecture to try next.
3. An **evaluator** scores an architecture.
4. A **task** holds the data, the search space and the budget.

``NASController`` connects them. Each NAS epoch comes down to three steps:

.. code-block:: text

   candidates = optimizer.ask()        # sample and compile
   evaluator.optimize(...)             # for each candidate
   optimizer.tell(candidates)          # feedback, best candidate updated

Everything that happens in between can be changed with `Hooks`_.

Search spaces
-------------

Macro search space
~~~~~~~~~~~~~~~~~~

Each vertex of a directed acyclic graph is one operation:

.. code-block:: python

   from naskit import MacroSearchSpace
   from naskit import composite_ops, reduction_ops

   search_space = MacroSearchSpace(
       num_vertices=6,
       operations=[
           composite_ops.ConvBnReLUBlock,
           reduction_ops.MaxPool2d,
       ],
       encoding='graph'    # or 'single-branch' for a chain
   )

   adjacency, operations = search_space.sample(
       in_shape=(1, 3, 32, 32),
       out_shape=(1, 10)
   )

Sampling has two stages. First, a random topology is proposed and repaired so
that every vertex lies on a path from the input to the output. Vertices left
isolated are removed, so a sample can have fewer than ``num_vertices``. Second,
operations are assigned by a depth-first search from the output. Each vertex is
assigned after its inputs, so only configurations that are valid for its actual
input shape are considered. If a vertex has no valid configuration, the attempt
is discarded and a new topology is drawn.

.. figure:: ../_static/sampling-process.svg
   :figclass: nk-figure
   :alt: Three panels: repairing a random topology, assigning operations by
         depth-first search, and choosing one operation from the valid set

   How one architecture is sampled.

``sample`` returns a lightweight specification. The operations are not
instantiated until ``search_space.compile`` builds the network.

Where branches merge, their outputs are aligned to the largest resolution and
concatenated along the channel dimension.

NASBench-101 search space
~~~~~~~~~~~~~~~~~~~~~~~~~

``NASBenchSearchSpace`` is a macro search space restricted to the 7 vertices,
9 edges and 3 operations that NASBench-101 covers.

Cell search space
~~~~~~~~~~~~~~~~~

``CellSearchSpace`` (experimental) searches for a normal cell and a reduction
cell, then stacks copies of them to form the network. An operation is only used
if it is valid at every depth where its cell is repeated. See
:doc:`../tutorials/cell_based_search`.

Operations
----------

Operations are grouped into modules:

- ``composite_ops``: ``ConvBnReLUBlock``, ``ActivatedConv``, ``ResidualBlock``,
  ``InceptionBlock``
- ``reduction_ops``: ``MaxPool2d``, ``AvgPool2d``, ``GlobalAvgPool2d``,
  ``StridedConv2d``, ``StridedSepConv``, ``TransformChannels``,
  ``ReduceResolution``
- ``activation_ops``: ``ReLU``, ``LeakyReLU``, ``Swish``, ``HSwish``
- ``fe_operations``: ``Conv2d``, ``SepConv2d``, ``DilatedConv2d``, ``Identity``
- ``norm_ops``: ``BatchNormalization``, ``LayerNormalization``,
  ``GroupNormalization``, ``InstanceNormalization``, ``Dropout``

Each operation declares its hyperparameter values and, through
``get_partials``, which of them are valid for a given input shape.

Optimizers
----------

- ``RandomSearch`` samples from the search space and skips architectures that
  have already been evaluated.
- ``GeneticAlgorithms`` (experimental) evolves a population. Parents are picked
  by tournament, children are created by crossover and mutation, and the fittest
  of the parents and children survive. Each NAS epoch evaluates a generation of
  ``population_size`` candidates.
- ``ReinforcementLearning`` (experimental) trains an LSTM policy with REINFORCE.
  The policy makes the choices that are normally random, and the score of each
  candidate is its reward.

Both work with any search space. ``GeneticAlgorithms`` needs it to implement
``mutate``, and ``crossover`` unless ``crossover_rate`` is 0.

A new optimizer only has to implement ``sample``. The default ``ask`` wraps each
sampled model in a ``Candidate`` with the task's training budget, and the
default ``tell`` records the results and updates the best candidate.

Evaluators
----------

- ``ImageClassificationEvaluator`` trains and validates each candidate.
- ``QueryableBenchmarkEvaluator`` looks the candidate up in NASBench-101.
- ``ZeroCostEvaluator`` scores the candidate at initialization, without training
  it. See :ref:`zero-cost-proxies`.

Tasks and budgets
-----------------

``VisionTask`` takes two budgets. ``nas_epochs`` is the number of search
iterations, and ``candidate_epochs`` is the number of training epochs for each
candidate.

``candidate_epochs`` is only the default. An optimizer can give every candidate
its own budget by overriding ``ask``, and can ask for the same model again to
continue its training. See :ref:`successive-halving`.

An objective can also set a *target* threshold, which stops the search early,
and a *minimum* threshold, which keeps the search running past ``nas_epochs``
until it is met. Pass ``max_nas_epochs`` to ``controller.run`` to put a hard
limit on such a search.

Hooks
-----

A hook is a function that the pipeline calls at a specific point. All of them
are registered in the same way, with an ID of your choice:

.. code-block:: python

   from naskit import Hook, NASController, RandomSearch


   def log_accuracy(model, task, metrics, epoch):
       print(f'epoch {epoch}: {metrics["val_avg_acc"]:.3f}')


   controller = NASController(search_algorithm=RandomSearch())
   controller.register_hook(Hook.POST_EPOCH, 'log-accuracy', log_accuracy)
   controller.remove_hook(Hook.POST_EPOCH, 'log-accuracy')

There are two kinds. The pipeline acts on what a **policy** returns. An
**event** only observes, and its return value is ignored. In the order they are
called:

.. list-table::
   :header-rows: 1
   :widths: 14 24 38 24

   * - Step
     - Hook
     - Arguments
     - Returns
   * - Sample
     - ``OPERATION_WEIGHTS``
     - ``weights, topological_order, max_depth, prev_ops, sampled_ops,
       in_shape``
     - the new weights
   * -
     - ``SELECTOR``
     - ``choice_id, choices, weights, context``
     - one of the choices
   * - Compile
     - ``CANDIDATE_FILTER``
     - ``model, task``
     - ``False`` to reject it
   * -
     - ``POST_SAMPLE``
     - ``model, task``
     - *event*
   * - Evaluate
     - ``TRAINING_BUDGET``
     - ``model, task, epochs``
     - the number of epochs
   * -
     - ``POST_EPOCH``
     - ``model, task, metrics, epoch``
     - *event*
   * -
     - ``EARLY_STOP``
     - ``model, task, metrics, epoch``
     - ``True`` to stop training
   * -
     - ``POST_CANDIDATE``
     - ``model, task``
     - *event*
   * - End of search
     - ``POST_SEARCH``
     - ``optimizer, task``
     - *event*

Some details worth knowing:

- Several hooks can share a point, and are called in the order they were
  registered. The exception is ``SELECTOR``, which makes the final decision, so
  only one is allowed.
- An optimizer that passes its own selector, such as ``ReinforcementLearning``,
  takes precedence over the ``SELECTOR`` hook.
- In a cell search space, ``OPERATION_WEIGHTS`` is called once for each node of
  each cell type. Depths and shapes are those of the first cell of that type.
- ``POST_EPOCH`` and ``EARLY_STOP`` are only called by evaluators that train.
- A resumed candidate does not go through ``CANDIDATE_FILTER`` and
  ``POST_SAMPLE`` again.

Two older mechanisms still work, for settings that belong to one search space or
one task rather than to the pipeline:
``search_space.register_operation_weight_hook`` and the ``callbacks`` argument
of ``VisionTask``.

Reproducibility
---------------

.. code-block:: python

   from naskit.src.utilities.reproducibility import set_reproducible

   set_reproducible(42)

This seeds Python, NumPy and PyTorch. With the same seed, NASKit version and
operations in the same order, a search space samples the same architectures.
Training results can still vary slightly between hardware and library versions.
