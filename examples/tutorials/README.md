# NASKit Tutorials

This folder contains a small set of start-to-finish tutorial workflows.

The notebooks are the primary walkthroughs and are fully self-contained.
Matching scripts are kept only for direct terminal execution.

## Workflows

- `tutorial_01_macro_cifar10_train.py`
  Train sampled macro architectures on CIFAR-10.
- `tutorial_02_nasbench101_query.py`
  Query NASBench-101 using the benchmark-constrained search space.
- `tutorial_03_cell_low_fidelity.py`
  Search for cells with a genetic algorithm and a zero-cost proxy.
- `tutorial_04_custom_dataset.py`
  Use a custom dataset laid out as `train/` and `val/` directories.

Matching notebooks:

- `01_macro_cifar10_train.ipynb`
- `02_nasbench101_query.ipynb`
- `03_cell_low_fidelity.ipynb`
- `04_custom_dataset.ipynb`

Standalone notebooks in `examples/`:

- `naskit_macro_cifar10_quickstart.ipynb`
- `naskit_nasbench_query_demo.ipynb`
- `naskit_custom_optimizer_abc.ipynb`

## Notes

- Scripts assume they are run from the repository root.
- Notebooks can be run directly without importing from the matching scripts.
