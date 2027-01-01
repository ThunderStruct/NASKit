<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/_static/naskit-logo-dark.svg">
    <img src="docs/_static/naskit-logo-light.svg" alt="NASKit" width="440">
  </picture>
</p>

<h3 align="center">A Modular Research Toolkit for Neural Architecture Search</h3>

<p align="center">
  An open-source PyTorch platform for inventing, testing and comparing NAS methods.<br>
  Bring one new idea. Keep the rest of the pipeline.
</p>

<p align="center">
  <a href="https://pypi.org/project/naskit-torch/"><img src="https://img.shields.io/pypi/v/naskit-torch?color=10263B" alt="PyPI version"></a>
  <img src="https://img.shields.io/badge/python-3.8%2B-12A594" alt="Python 3.8+">
  <img src="https://img.shields.io/badge/framework-PyTorch-F5A524" alt="PyTorch">
  <img src="https://img.shields.io/badge/status-alpha-10263B" alt="Status: alpha">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-12A594" alt="MIT License"></a>
  <a href="https://colab.research.google.com/drive/1gcrMYri0OqZilQu1Ndh4Y71Qn2Rkmm4R"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open in Colab"></a>
  <a href="https://naskit.readthedocs.io/en/latest/"><img src="https://readthedocs.org/projects/naskit/badge/?version=latest" alt="Read the Docs"></a>
</p>

<p align="center">
  <a href="https://naskit.readthedocs.io">Documentation</a> •
  <a href="#installation">Installation</a> •
  <a href="#quick-start">Quick start</a> •
  <a href="#build-your-own">Build your own</a> •
  <a href="https://naskit.readthedocs.io/en/latest/user_guide/concepts.html">Concepts</a> •
  <a href="examples/tutorials">Tutorials</a> •
  <a href="#roadmap">Roadmap</a>
</p>

---

NASKit searches **open architecture spaces**: any acyclic graph, built from
any operations you define. Search spaces, optimizers, evaluators and tasks are
separate parts, so you can replace one without rewriting the others.

## Why NASKit?

| Feature | What it gives you |
|---|---|
| 🧩 **Swap any part** | Change the search space, optimizer, evaluator or task on its own. The controller loop stays the same. |
| 🕸️ **Search whole networks** | Sample complete graphs with branches, merges and skip connections, not only cells inside a fixed skeleton. |
| 📐 **Shape-aware by construction** | Every operation is chosen for the actual shape of its input, so candidates arrive ready to train. |
| 🎛️ **Steer every decision** | Edges, operations and mutations all pass through one selector. Plug in a heuristic or a learned policy. |
| ⚖️ **Program the prior** | Weight hooks change how likely each operation is, using depth, input shape and everything sampled so far. |
| 🪝 **Hook into any step** | Filter candidates, set their budget, stop them early or log them, all through `controller.register_hook`. |
| ⏱️ **Spend epochs wisely** | An optimizer can give each candidate its own budget and resume it later, as successive halving does. |
| 🔁 **Reproducible sampling** | The same seed gives the same architectures, even in separate processes. |

### Candidates that work the first time

Deep networks are easy to get wrong: one badly placed pooling layer leaves too
little resolution for everything after it. This table shows how many sampled
chain-shaped networks can be built and complete a forward and a backward pass
(300 per cell, 32×32 inputs):

| Depth (vertices) | Shape-blind sampling | NASKit |
|---:|---:|---:|
| 6 | 96% | **100%** |
| 10 | 70% | **100%** |
| 16 | 33% | **100%** |
| 24 | 6% | **100%** |

Shape-blind sampling picks from the same operations without looking at the input
shape. The gap is specific to deep, narrow graphs: in densely connected ones,
skip connections preserve resolution and both approaches almost always succeed.

## How it works

```mermaid
flowchart LR
    subgraph NASController
        direction LR
        O["<b>Optimizer</b><br/>proposes"] --> S["<b>Search space</b><br/>samples"]
        S --> N["<b>Network</b><br/>compiles"]
        N --> E["<b>Evaluator</b><br/>scores"]
        E -->|metrics| O
    end
```

A **task** supplies the data, the objective and the budget, and the controller
runs the loop until that budget is spent or a target is reached.

A candidate stays a lightweight specification until it is compiled, so you can
inspect, mutate or reject it before any weights are allocated.

### Hooks

Every step can be hooked into. *Policies* decide what the pipeline does next, and
*events* only observe:

| Step | Policies | Events |
|---|---|---|
| **1. Sample** an architecture | `OPERATION_WEIGHTS`, `SELECTOR` | |
| **2. Compile** it into a network | `CANDIDATE_FILTER` | `POST_SAMPLE` |
| **3. Evaluate** it | `TRAINING_BUDGET`, `EARLY_STOP` | `POST_EPOCH`, `POST_CANDIDATE` |
| **4. Repeat**, or end the search | | `POST_SEARCH` |

```python
from naskit import Hook, NASController, RandomSearch

controller = NASController(search_algorithm=RandomSearch())

# skip anything above one million parameters
controller.register_hook(Hook.CANDIDATE_FILTER, 'small-only',
                         lambda model, task: model.total_params < 1e6)
```

The arguments of each hook are listed in the
[user guide](docs/user_guide/concepts.rst#hooks).

<details>
<summary><b>See how one architecture is sampled</b></summary>
<br>

A random topology is proposed and repaired. Operations are then assigned by a
depth-first search from the output, so each one is chosen only after its inputs
are known.

<p align="center">
  <img src="docs/_static/sampling-process.svg" alt="Three panels: repairing a random topology, assigning operations by depth-first search, and choosing one operation from the valid set" width="680">
</p>

</details>

## Installation

```bash
pip install naskit-torch
```

The package is imported as `naskit`. (`naskit` on PyPI is an unrelated library.)

To query NASBench-101 instead of training, add the optional extra:

```bash
pip install "naskit-torch[nasbench]"
```

To modify NASKit itself, install it from source:

```bash
git clone https://github.com/ThunderStruct/NASKit.git
cd NASKit
pip install -e .
```

## Quick start

Search for a CIFAR-10 classifier. The dataset is downloaded on the first run.

```python
import torch
import torchvision.transforms as transforms

from naskit import NASController, RandomSearch, MacroSearchSpace
from naskit import ImageClassificationEvaluator, VisionTask, VisionDataSource
from naskit import activation_ops, composite_ops, reduction_ops


def main():
    search_space = MacroSearchSpace(
        num_vertices=5,
        operations=[
            composite_ops.ConvBnReLUBlock,
            reduction_ops.MaxPool2d,
            reduction_ops.AvgPool2d,
            activation_ops.ReLU,
        ]
    )
    datasource = VisionDataSource(
        path='./data',
        dataset=VisionDataSource.Dataset.CIFAR10,
        autoload=True,
        transform=transforms.Compose([transforms.ToTensor()])
    )
    task = VisionTask(id=1, version=1, name='cifar10',
                      datasource=datasource, search_space=search_space,
                      nas_epochs=3,         # architectures to try
                      candidate_epochs=1)   # training epochs for each

    optimizer = RandomSearch()
    evaluator = ImageClassificationEvaluator(
        device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'),
        save_training_logs=False,
        verbose=False
    )
    NASController(search_algorithm=optimizer,
                  evaluation_strategy=evaluator).run(task)

    # every candidate and epoch, as a pandas DataFrame
    print(optimizer.metrics.records[['model.wl_hash', 'val_avg_acc']])


if __name__ == '__main__':
    main()
```

> [!NOTE]
> The built-in CIFAR-10 loader validates on the official test split. For results
> you plan to report, hold out part of the training set and pass your own
> `train_data` and `val_data` to `VisionDataSource`.

## Build your own

### Steer the search

A selector sees every sampling decision and returns one of the valid choices.
This one bans long skip connections:

```python
import numpy as np
from naskit import MacroSearchSpace, composite_ops, reduction_ops


def local_skips(choice_id, choices, weights, context):
    if choice_id.startswith('topology.edge'):
        if context['target'] - context['source'] > 2:
            return 0
    return choices[np.random.choice(len(choices), p=weights)]


space = MacroSearchSpace(
    num_vertices=8,
    operations=[composite_ops.ConvBnReLUBlock, reduction_ops.MaxPool2d]
)
adjacency, operations = space.sample((1, 3, 32, 32), (1, 10),
                                     selector=local_skips)
```

NASKit may still link a stranded vertex to the input or output, so that every
sample is a connected network.

### Write an optimizer

Implement one method. This is a complete random-walk optimizer:

```python
from naskit import BaseOptimizer


class RandomWalk(BaseOptimizer):
    def __init__(self):
        super().__init__(invalid_arch_tolerance=10, cache_top_n_candidates=1)
        self.current = None

    def sample(self):
        task = self._current_task
        space, shapes = task.search_space, task.shapes
        self.current = (space.sample(*shapes) if self.current is None
                        else space.mutate(self.current, *shapes))
        return [space.compile(self.current, task.metadata)]
```

### Everything else

| To add | Extend | Guide |
|---|---|---|
| An operation | `AbstractOperation` | [Custom operation](docs/user_guide/examples.rst#custom-operation) |
| A sampling prior | `register_operation_weight_hook` | [Weighting operations](docs/user_guide/examples.rst#weighting-operations) |
| A pipeline hook | `controller.register_hook` | [Hooks](docs/user_guide/concepts.rst#hooks) |
| A budget for each candidate | `BaseOptimizer.ask` and `tell` | [Successive halving](docs/user_guide/examples.rst#successive-halving) |
| A zero-cost proxy | `ZeroCostEvaluator` | [Zero-cost proxies](docs/user_guide/examples.rst#zero-cost-proxies) |
| A search space | `BaseSearchSpace` | [Search spaces](docs/user_guide/concepts.rst#search-spaces) |
| An evaluator | `BaseEvaluator` | [Custom evaluator](docs/user_guide/examples.rst#custom-evaluator) |
| Your own images | `VisionDataSource.Dataset.CUSTOM` | [Custom dataset](docs/user_guide/examples.rst#custom-image-dataset) |

## What's included

| | Supported | Experimental |
|---|---|---|
| **Search spaces** | Macro graphs, chains, NASBench-101 | Cells (micro) |
| **Optimizers** | Random search | Genetic algorithm, REINFORCE |
| **Evaluators** | Training from scratch, NASBench-101 queries, zero-cost proxies (SynFlow, SNIP, gradient norm) | |
| **Tasks** | Image classification: CIFAR-10/100, MNIST, ImageNet, custom folders | |
| **Operations** | 24 families: convolution, pooling, normalization, activation and composite blocks | |

### Is NASKit the right tool?

**Choose NASKit** to design new search spaces, study how sampling shapes the
results, or develop an optimizer that works on open-ended architectures.

**Choose [NASLib](https://github.com/automl/NASLib)** if you need ready-made
one-shot methods such as DARTS, performance predictors, or a wide range of
tabular benchmarks. NASKit doesn't provide these.

## Tutorials

| | Script | Notebook |
|---|---|---|
| Macro search on CIFAR-10 | [script](examples/tutorials/tutorial_01_macro_cifar10_train.py) | [notebook](examples/tutorials/01_macro_cifar10_train.ipynb) |
| Querying NASBench-101 | [script](examples/tutorials/tutorial_02_nasbench101_query.py) | [notebook](examples/tutorials/02_nasbench101_query.ipynb) |
| Cell search with a zero-cost proxy | [script](examples/tutorials/tutorial_03_cell_low_fidelity.py) | [notebook](examples/tutorials/03_cell_low_fidelity.ipynb) |
| Using your own images | [script](examples/tutorials/tutorial_04_custom_dataset.py) | [notebook](examples/tutorials/04_custom_dataset.ipynb) |

The full documentation is at
[naskit.readthedocs.io](https://naskit.readthedocs.io).

## Roadmap

- [ ] Resolution, channel and connectivity limits, with a balanced default prior
- [ ] Configurable training recipes and held-out validation splits

NASKit is in alpha, so interfaces may change between releases.

## Contributing

Bug reports, new operations and new search methods are welcome. Start with
[CONTRIBUTING.md](CONTRIBUTING.md), or
[open an issue](https://github.com/ThunderStruct/NASKit/issues) to discuss an
idea.

## Citation

If NASKit helps your research, please cite it:

```bibtex
@software{shahawy_naskit,
  author  = {Shahawy, Mohamed},
  title   = {{NASKit}: A Modular Research Toolkit for Shape-Aware Macro
             Neural Architecture Search},
  year    = {2023},
  version = {0.1.1},
  license = {MIT},
  url     = {https://github.com/ThunderStruct/NASKit}
}
```

## License

NASKit is released under the [MIT License](LICENSE).
