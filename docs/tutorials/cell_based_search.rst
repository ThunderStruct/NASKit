Cell Search (Experimental)
==========================

``CellSearchSpace`` searches for small graphs of operations, called cells, and
stacks them to form a network. This is the *micro* search space of NASNet, ENAS
and DARTS. It is much smaller than a macro search space, and its size does not
depend on how deep the network is.

The complete script is
``examples/tutorials/tutorial_03_cell_low_fidelity.py``.

Step 1: Define the search space
-------------------------------

.. code-block:: python

   from naskit import CellSearchSpace
   from naskit import activation_ops, composite_ops, reduction_ops

   search_space = CellSearchSpace(
       operations=[
           composite_ops.ConvBnReLUBlock,
           reduction_ops.MaxPool2d,
           activation_ops.ReLU,
       ],
       num_cells=5,
       reduction_cell_indices=[1, 3],
       nodes_per_cell=4,
       filter_count=16
   )

This network has five cells. The ones at indices 1 and 3 are *reduction* cells,
and the rest are *normal* cells. All cells of a type share the same topology and
operations, but not their weights.

Each cell has two input nodes, which are the outputs of the previous two cells,
and ``nodes_per_cell`` nodes that each apply an operation to two earlier nodes.
The outputs of the nodes that no other node uses are concatenated to form the
cell's output.

Step 2: Look at a sample
------------------------

.. code-block:: python

   shapes = dict(in_shape=(1, 3, 32, 32), out_shape=(1, 10))

   adjacency, operations, cells = search_space.sample(**shapes)

   for cell_type, (cell_adjacency, cell_operations) in cells.items():
       print(cell_type.value)
       print(cell_adjacency)
       for operation in cell_operations:
           print('  ', operation.func.__name__, operation.keywords)

``adjacency`` and ``operations`` describe the whole network, in the same format
as a macro sample. ``cells`` holds the two cells it was stacked from.

Sampling is shape-aware. The input of every cell is projected to a known shape:
``filter_count`` channels at full resolution, with twice the channels and half
the resolution after each reduction cell. An operation is only used in a cell if
it is valid at every depth where that cell is repeated. In addition:

- Operations in normal cells keep the resolution of their input.
- Operations in reduction cells that read the cell's input at least halve its
  resolution. At least one of the given operations must be able to do this.

Architectures can also be mutated, or combined with each other:

.. code-block:: python

   first = search_space.sample(**shapes)
   second = search_space.mutate(first, **shapes)
   child = search_space.crossover((first, second), **shapes)

Step 3: Run a search
--------------------

A cell search space works with any optimizer and evaluator, except for
``QueryableBenchmarkEvaluator``. This one evolves the cells and ranks them with
a zero-cost proxy instead of training them:

.. code-block:: python

   import torch
   import torchvision.transforms as transforms

   from naskit import GeneticAlgorithms, NASController, ZeroCostEvaluator
   from naskit import VisionDataSource, VisionTask
   from naskit.src.objective.image_classification_objective import ICObjective

   objective = ICObjective()
   objective.add_criterion(metric=ICObjective.Metric.SYNFLOW)

   task = VisionTask(
       id=1,
       version=1,
       name='cell-search',
       datasource=VisionDataSource(
           path='./data',
           dataset=VisionDataSource.Dataset.CIFAR10,
           autoload=True,
           transform=transforms.Compose([
               transforms.ToTensor(),
               transforms.Normalize((0.4914, 0.4822, 0.4465),
                                    (0.2470, 0.2435, 0.2616)),
           ])
       ),
       search_space=search_space,
       objective=objective,
       nas_epochs=5
   )

   optimizer = GeneticAlgorithms(population_size=4)
   controller = NASController(
       search_algorithm=optimizer,
       evaluation_strategy=ZeroCostEvaluator(torch.device('cpu')),
       visualize_candidates=False
   )
   controller.run(task)

   print(optimizer.top_metrics.aggregate()[-1]['synflow'])

``GeneticAlgorithms`` evaluates a whole generation in each NAS epoch, so this
evaluates 20 candidates. To train them instead, use
``ImageClassificationEvaluator`` as in :doc:`basic_nas`.
