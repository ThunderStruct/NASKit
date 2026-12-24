Quick Start
===========

This example samples three macro architectures and trains each one on CIFAR-10
for one epoch. The dataset is downloaded to ``./data`` on the first run.

.. code-block:: python

   import torch
   import torchvision.transforms as transforms

   from naskit import NASController, RandomSearch, MacroSearchSpace
   from naskit import ImageClassificationEvaluator
   from naskit import VisionTask, VisionDataSource
   from naskit import activation_ops, composite_ops, reduction_ops


   def main():
       # 1. the search space: a DAG of 5 vertices, including input and output
       search_space = MacroSearchSpace(
           num_vertices=5,
           operations=[
               reduction_ops.MaxPool2d,
               reduction_ops.AvgPool2d,
               composite_ops.ConvBnReLUBlock,
               activation_ops.ReLU,
           ]
       )

       # 2. the data
       datasource = VisionDataSource(
           path='./data',
           dataset=VisionDataSource.Dataset.CIFAR10,
           autoload=True,
           transform=transforms.Compose([transforms.ToTensor()])
       )

       # 3. the task ties the data, search space and budget together
       task = VisionTask(
           id=1,
           version=1,
           name='cifar10-quickstart',
           datasource=datasource,
           search_space=search_space,
           nas_epochs=3,         # architectures to evaluate
           candidate_epochs=1    # training epochs for each architecture
       )

       # 4. how candidates are proposed, and how they are scored
       optimizer = RandomSearch()
       evaluator = ImageClassificationEvaluator(
           device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'),
           save_training_logs=True,
           verbose=True
       )

       # 5. run the search
       controller = NASController(
           search_algorithm=optimizer,
           evaluation_strategy=evaluator
       )
       controller.run(task)

       print(optimizer.metrics.records[['model.wl_hash', 'val_avg_acc']])


   if __name__ == '__main__':
       main()

Keep the ``if __name__ == '__main__':`` guard. The data loaders start worker
processes, and on macOS and Windows those processes import your script again.

Outputs
-------

``controller.run`` returns nothing. Results are available in memory through
``optimizer.metrics.records``, a pandas ``DataFrame`` with one row for each
training epoch of each candidate, and are also written to disk under
``./naskit/results/``:

- ``nas_results/results.csv``: all candidates and epochs
- ``model_metrics/``: one CSV file for each candidate
- ``plots/``: a plot of each candidate, unless ``visualize_candidates=False``
- ``training_logs/``: training logs
- ``tasks/`` and ``sys_usage/``: the task definition and system usage

Next steps
----------

- :doc:`concepts` explains the components.
- :doc:`examples` covers custom operations, optimizers and datasets.
- :doc:`../tutorials/basic_nas` builds and inspects a search step by step.
