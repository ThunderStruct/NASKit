Examples
========

Runnable scripts and notebooks are in the ``examples/tutorials/`` directory of
the repository. This page covers the common extension points.

Weighting operations
--------------------

By default every operation family is equally likely, and so is every
configuration within a family. A weight hook changes that distribution. It
receives the valid configurations with their current weights and returns new
ones. This hook makes pooling less likely:

.. code-block:: python

   from naskit import MacroSearchSpace, composite_ops, reduction_ops


   def fewer_pools(weights, topological_order, max_depth, prev_ops,
                   sampled_ops, in_shape):
       return {
           op: weight * (0.2 if op.func is reduction_ops.MaxPool2d else 1.0)
           for op, weight in weights.items()
       }


   search_space = MacroSearchSpace(
       num_vertices=6,
       operations=[composite_ops.ConvBnReLUBlock, reduction_ops.MaxPool2d]
   )
   search_space.register_operation_weight_hook('fewer-pools', fewer_pools)

   adjacency, operations = search_space.sample((1, 3, 32, 32), (1, 10))

NASKit normalizes the weights after each hook. If all of them are zero, the
sampling attempt is discarded.

The hook above belongs to the search space. To apply it to one pipeline only,
register it on the controller instead, with ``controller.register_hook`` and
``Hook.OPERATION_WEIGHTS``.

Filtering and stopping candidates
---------------------------------

This controller skips networks above one million parameters, and gives up on a
candidate that is still at chance level after its second epoch:

.. code-block:: python

   import torch

   from naskit import Hook, NASController, RandomSearch
   from naskit import ImageClassificationEvaluator


   def is_small(model, task):
       return model.total_params < 1e6


   def at_chance_level(model, task, metrics, epoch):
       return epoch >= 1 and metrics['val_avg_acc'] <= 1 / task.num_classes


   controller = NASController(
       search_algorithm=RandomSearch(),
       evaluation_strategy=ImageClassificationEvaluator(
           device=torch.device('cpu'),
           save_training_logs=False,
           verbose=False
       ),
       visualize_candidates=False
   )
   controller.register_hook(Hook.CANDIDATE_FILTER, 'small-only', is_small)
   controller.register_hook(Hook.EARLY_STOP, 'chance-level', at_chance_level)

See :doc:`concepts` for all the hooks.

Custom operation
----------------

Subclass ``AbstractOperation``, list the hyperparameter values, and return the
valid configurations with their output shapes from ``get_partials``:

.. code-block:: python

   from copy import deepcopy

   import torch.nn as nn

   from naskit.src.search_space.operations.base_operation import OperationType
   from naskit.src.search_space.operations.searchable_operation import (
       AbstractOperation,
   )


   class PointwiseConv(AbstractOperation):
       OPERATION_TYPE = OperationType.SPATIAL_OP
       HYPERPARAMS = {'filter_count': [16, 32]}

       def __init__(self, in_shape, out_shape, filter_count, **kwargs):
           super().__init__(in_shape, out_shape, **kwargs)
           self.filter_count = filter_count
           self.conv = nn.Conv2d(in_shape[1], filter_count, kernel_size=1)

       def forward(self, x):
           return self.conv(x)

       @property
       def flops(self):
           _, channels, height, width = self.in_shape
           return channels * self.filter_count * height * width

       @staticmethod
       def get_partials(in_shape):
           partials = deepcopy(PointwiseConv.get_all_partials())
           for partial in partials:
               filters = partial.keywords['filter_count']
               partial.keywords['in_shape'] = in_shape
               partial.keywords['out_shape'] = (in_shape[0], filters,
                                                *in_shape[2:])
           return partials


   search_space = MacroSearchSpace(
       num_vertices=5,
       operations=[PointwiseConv, reduction_ops.MaxPool2d]
   )
   adjacency, operations = search_space.sample((1, 3, 32, 32), (1, 10))

Custom optimizer
----------------

Subclass ``BaseOptimizer`` and implement ``sample``, which returns a list of
compiled networks, or ``None`` if no candidate could be found. This optimizer
mutates its previous architecture:

.. code-block:: python

   from naskit import BaseOptimizer


   class RandomWalk(BaseOptimizer):
       def __init__(self):
           super().__init__(invalid_arch_tolerance=10,
                            cache_top_n_candidates=1)
           self.current = None

       def sample(self):
           task = self._current_task
           space = task.search_space
           in_shape, out_shape = task.shapes

           if self.current is None:
               self.current = space.sample(in_shape, out_shape)
           else:
               self.current = space.mutate(self.current, in_shape, out_shape)

           return [space.compile(self.current, task.metadata)]

.. _successive-halving:

Successive halving
------------------

An optimizer that also decides on the training budget overrides ``ask`` and
``tell``. This one starts with several candidates, keeps the better half after
each round, and doubles the epochs for the ones that are left:

.. code-block:: python

   from naskit import Candidate, RandomSearch


   class SuccessiveHalving(RandomSearch):
       def __init__(self, num_candidates=8):
           super().__init__()
           self.num_candidates = num_candidates
           self.survivors = []

       def ask(self):
           if len(self.survivors) < 2:
               # start a new bracket
               self.epochs = 1
               samples = [self.sample() for _ in range(self.num_candidates)]
               self.survivors = [models[0] for models in samples if models]

           return [Candidate(model, self.epochs, resumable=True)
                   for model in self.survivors]

       def tell(self, candidates, tasks=None):
           super().tell(candidates, tasks)

           models = [candidate.model for candidate in candidates]
           scores = self._candidate_scoring(models, [self._current_task])
           ranked = sorted(range(len(models)), key=lambda i: scores[i],
                           reverse=True)
           self.survivors = [models[i] for i in ranked[:len(models) // 2]]
           self.epochs *= 2

The epochs of a ``Candidate`` are *additional* epochs. ``resumable=True`` keeps
the state of the training optimizer on the model between rounds, so training for
2 epochs and then 3 more is the same as training for 5. Without it, the weights
are kept, but Adam starts afresh.

Each round counts as one NAS epoch, so one bracket of 8 candidates takes
``nas_epochs=3``.

.. _zero-cost-proxies:

Zero-cost proxies
-----------------

``ZeroCostEvaluator`` ranks untrained networks with a forward and a backward
pass on one batch. The objective decides which proxy to search with, and the
rest are recorded for comparison:

.. code-block:: python

   from naskit import ZeroCostEvaluator
   from naskit.src.objective.image_classification_objective import ICObjective

   objective = ICObjective()
   objective.add_criterion(metric=ICObjective.Metric.SYNFLOW)

   evaluator = ZeroCostEvaluator(device=torch.device('cpu'))

Pass ``objective`` to ``VisionTask`` and ``evaluator`` to ``NASController``. The
built-in proxies are ``grad_norm``, ``snip`` and ``synflow``, along with
``total_params`` and ``mflops``. The last two are baselines: larger networks
tend to score higher on most proxies, so check that a proxy ranks candidates
better than their size does.

To add your own, pass a function and refer to it by its key:

.. code-block:: python

   from naskit.src.evaluation_strategy.zero_cost_proxies import (
       ZERO_COST_PROXIES,
   )


   def logit_spread(model, inputs, labels):
       return model(inputs).std().item()


   evaluator = ZeroCostEvaluator(
       device=torch.device('cpu'),
       proxies={**ZERO_COST_PROXIES, 'logit_spread': logit_spread}
   )
   objective = ICObjective()
   objective.add_criterion(metric='logit_spread')

Every proxy gets its own copy of the network, so it is free to change it. All
candidates are scored on the same batch.

Custom evaluator
----------------

Subclass ``BaseEvaluator`` and implement ``optimize``. It must add an
``EvaluationMetrics`` record to ``model.metrics``, with the keys that the task's
objective uses. ``QueryableBenchmarkEvaluator`` and ``ZeroCostEvaluator`` are
short reference implementations. To support custom training budgets, also accept
the ``epochs`` and ``resumable`` arguments.

Custom image dataset
--------------------

Arrange the images as one folder per class, in ``train`` and ``val`` splits:

.. code-block:: text

   my_dataset/
     train/
       cat/  001.png ...
       dog/  001.png ...
     val/
       cat/  101.png ...
       dog/  101.png ...

All images must end up the same size, so include a resize:

.. code-block:: python

   import torchvision.transforms as transforms
   from naskit import VisionDataSource

   datasource = VisionDataSource(
       path='./my_dataset',
       dataset=VisionDataSource.Dataset.CUSTOM,
       autoload=True,
       transform=transforms.Compose([
           transforms.Resize((32, 32)),
           transforms.ToTensor(),
       ])
   )

NASBench-101
------------

This needs the ``nasbench`` extra. The benchmark file is downloaded to ``path``
on first use, and no training takes place:

.. code-block:: python
   :name: nasbench-example

   from naskit import NASController, RandomSearch, NASBenchSearchSpace
   from naskit import NASBenchDataSource, QueryableBenchmarkEvaluator
   from naskit import VisionTask

   datasource = NASBenchDataSource(
       path='./data',
       dataset=NASBenchDataSource.Dataset.NASBENCH_101,
       autoload=True
   )
   task = VisionTask(id=1, version=1, name='nasbench-101',
                     datasource=datasource,
                     search_space=NASBenchSearchSpace(),
                     nas_epochs=20)

   controller = NASController(
       search_algorithm=RandomSearch(),
       evaluation_strategy=QueryableBenchmarkEvaluator(),
       visualize_candidates=False
   )
   controller.run(task)
