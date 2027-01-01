:hide-toc:

NASKit Documentation
====================

.. container:: nk-hero

   .. container:: nk-hero-text

      .. container:: nk-hero-title

         Bring one new idea. Keep the rest of the pipeline.

      NASKit is an open-source PyTorch platform for inventing, testing and
      comparing neural architecture search (NAS) methods.

      .. code-block:: bash

         pip install naskit-torch

      .. container:: nk-buttons

         .. button-ref:: user_guide/quickstart
            :ref-type: doc
            :color: primary

            Get started

         .. button-link:: https://github.com/ThunderStruct/NASKit
            :color: light
            :outline:

            View on GitHub

   .. image:: _static/naskit-mark-on-dark.svg
      :class: nk-hero-mark
      :alt:

What is NASKit?
---------------

Neural architecture search automates the design of a neural network. It proposes
an architecture, scores it, and uses the score to decide what to try next.

NASKit makes each of those steps a separate part. Most NAS research changes only
one of them, such as how architectures are sampled, how the next one is picked,
or how they are scored. Write that part yourself, and ``NASController`` runs it
with the rest.

.. raw:: html
   :file: diagrams/homepage/framework.html

See :doc:`user_guide/concepts` for each part, and for what every hook receives.

What it looks like
------------------

.. tab-set::

   .. tab-item:: Define a search space

      Choose the operations and the size of the graph, then sample from it:

      .. code-block:: python

         from naskit import MacroSearchSpace, composite_ops, reduction_ops

         search_space = MacroSearchSpace(
             num_vertices=6,
             operations=[composite_ops.ConvBnReLUBlock, reduction_ops.MaxPool2d]
         )
         adjacency, operations = search_space.sample(
             in_shape=(1, 3, 32, 32),
             out_shape=(1, 10)
         )

   .. tab-item:: Write an optimizer

      Implement one method. This one mutates its previous architecture:

      .. code-block:: python

         from naskit import BaseOptimizer


         class RandomWalk(BaseOptimizer):
             def __init__(self):
                 super().__init__(invalid_arch_tolerance=10,
                                  cache_top_n_candidates=1)
                 self.current = None

             def sample(self):
                 task = self._current_task
                 space, shapes = task.search_space, task.shapes
                 self.current = (space.sample(*shapes) if self.current is None
                                 else space.mutate(self.current, *shapes))
                 return [space.compile(self.current, task.metadata)]

   .. tab-item:: Hook into the loop

      Skip every network above one million parameters before it is trained:

      .. code-block:: python

         from naskit import Hook, NASController, RandomSearch

         controller = NASController(search_algorithm=RandomSearch())
         controller.register_hook(Hook.CANDIDATE_FILTER, 'small-only',
                                  lambda model, task: model.total_params < 1e6)

The :doc:`quick start <user_guide/quickstart>` runs a complete search on
CIFAR-10.

Networks that work the first time
---------------------------------

NASKit searches open architecture spaces: any acyclic graph, built from any
operations you define. Such graphs are easy to get wrong, as one badly placed
pooling layer leaves too little resolution for everything after it. NASKit
avoids this while it samples:

.. raw:: html
   :file: diagrams/homepage/sampling.html

The deeper the network, the more this matters. This is the share of sampled
networks that can be built, and that complete a forward and a backward pass:

.. raw:: html
   :file: diagrams/homepage/validity.html

.. container:: nk-note

   300 chain-shaped networks for each bar, with 32×32 inputs. Shape-blind
   sampling picks from the same operations without looking at the input shape.
   The gap is specific to deep, narrow graphs. In densely connected ones, both
   approaches almost always succeed.

What is supported
-----------------

.. list-table::
   :header-rows: 1
   :widths: 20 45 35

   * -
     - Supported
     - Experimental (the API may change)
   * - **Search spaces**
     - Macro graphs, chains, NASBench-101
     - Cells (micro)
   * - **Optimizers**
     - Random search
     - Genetic algorithm, REINFORCE
   * - **Evaluators**
     - Training from scratch, NASBench-101 queries, zero-cost proxies
     -
   * - **Tasks**
     - Image classification
     -

Text and audio tasks exist only as placeholders, and continual learning is not
implemented.

Where to go next
----------------

.. grid:: 1 2 2 3
   :gutter: 3
   :class-container: nk-cards

   .. grid-item-card:: Quick start
      :link: user_guide/quickstart
      :link-type: doc

      Search for a CIFAR-10 classifier in one short script.

   .. grid-item-card:: Core concepts
      :link: user_guide/concepts
      :link-type: doc

      Search spaces, optimizers, evaluators, tasks and hooks.

   .. grid-item-card:: Extend NASKit
      :link: user_guide/examples
      :link-type: doc

      Write your own operations, optimizers, proxies and datasets.

   .. grid-item-card:: Macro search tutorial
      :link: tutorials/basic_nas
      :link-type: doc

      Build a search step by step and inspect the results.

   .. grid-item-card:: Cell search tutorial
      :link: tutorials/cell_based_search
      :link-type: doc

      Evolve small cells and rank them without training.

   .. grid-item-card:: API reference
      :link: api/controller
      :link-type: doc

      Every public class, its parameters and its methods.

.. toctree::
   :hidden:
   :caption: User Guide

   user_guide/installation
   user_guide/quickstart
   user_guide/concepts
   user_guide/examples

.. toctree::
   :hidden:
   :caption: Tutorials

   tutorials/basic_nas
   tutorials/cell_based_search

.. toctree::
   :hidden:
   :caption: API Reference

   api/controller
   api/search_spaces
   api/operations
   api/optimizers
   api/evaluators
   api/tasks

.. toctree::
   :hidden:
   :caption: Project

   GitHub <https://github.com/ThunderStruct/NASKit>
   PyPI <https://pypi.org/project/naskit-torch/>
   Changelog <https://github.com/ThunderStruct/NASKit/blob/main/CHANGELOG.md>
