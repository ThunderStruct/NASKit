Macro Search Tutorial
=====================

This tutorial builds a macro search on CIFAR-10 step by step and inspects the
results. The complete script is
``examples/tutorials/tutorial_01_macro_cifar10_train.py``.

The steps below can be run in a notebook. In a script, put them inside a
function and call it under ``if __name__ == '__main__':``, as in
:doc:`../user_guide/quickstart`.

Step 1: Set the seed
--------------------

.. code-block:: python

   import torch
   import torchvision.transforms as transforms

   from naskit.src.utilities.reproducibility import set_reproducible

   set_reproducible(42)

Step 2: Define the search space
-------------------------------

.. code-block:: python

   from naskit import MacroSearchSpace
   from naskit import activation_ops, composite_ops, reduction_ops

   search_space = MacroSearchSpace(
       num_vertices=6,
       operations=[
           composite_ops.ConvBnReLUBlock,
           reduction_ops.MaxPool2d,
           reduction_ops.AvgPool2d,
           activation_ops.ReLU,
       ]
   )

Look at one sample before starting a search. Each operation records the shapes
it was chosen for:

.. code-block:: python

   adjacency, operations = search_space.sample(
       in_shape=(1, 3, 32, 32),
       out_shape=(1, 10)
   )

   print(adjacency)
   for operation in operations:
       print(operation.func.__name__,
             operation.keywords.get('in_shape'), '->',
             operation.keywords.get('out_shape'))

Step 3: Define the task
-----------------------

.. code-block:: python

   from naskit import VisionDataSource, VisionTask

   datasource = VisionDataSource(
       path='./data',
       dataset=VisionDataSource.Dataset.CIFAR10,
       autoload=True,
       transform=transforms.Compose([
           transforms.ToTensor(),
           transforms.Normalize((0.4914, 0.4822, 0.4465),
                                (0.2470, 0.2435, 0.2616)),
       ])
   )

   task = VisionTask(
       id=1,
       version=1,
       name='cifar10-tutorial',
       datasource=datasource,
       search_space=search_space,
       nas_epochs=5,
       candidate_epochs=2,
       train_batch_size=128,
       val_batch_size=128,
       learning_rate=0.001
   )

The CIFAR-10 *test* split is used as the validation data here. For results you
intend to report, hold out part of the training split for the search instead,
and pass your own ``train_data`` and ``val_data`` to ``VisionDataSource``.

Step 4: Run the search
----------------------

.. code-block:: python

   from naskit import ImageClassificationEvaluator, NASController, RandomSearch

   optimizer = RandomSearch()
   evaluator = ImageClassificationEvaluator(
       device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'),
       save_training_logs=True,
       verbose=False
   )
   controller = NASController(
       search_algorithm=optimizer,
       evaluation_strategy=evaluator,
       visualize_candidates=False
   )
   controller.run(task)

Step 5: Inspect the results
---------------------------

``optimizer.metrics.records`` has one row for each epoch of each candidate:

.. code-block:: python

   records = optimizer.metrics.records
   best = records.groupby('model.wl_hash').agg(
       val_acc=('val_avg_acc', 'max'),
       parameters=('model.total_params', 'first'),
       mflops=('model.mflops', 'first'),
   )
   print(best.sort_values('val_acc', ascending=False))

The same table is saved to ``./naskit/results/nas_results/results.csv``.

A few epochs on a few candidates only shows that the pipeline works. It is not
enough to rank architectures reliably.
