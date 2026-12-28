# Changelog

## 0.1.1 - 2026-12-28

- Add the missing `scipy` requirement. Without it, compiling a network failed on
  a clean install.

## 0.1.0 - 2026-12-28

- Publish on PyPI as `naskit-torch`, imported as `naskit`.
- Add macro DAG search, random-search optimization, vision evaluation, and
  optional NASBench-101 query support as the release scope.
- Add Sphinx documentation, tutorial scripts and cleaned notebooks.
- Make seeded sampling identical across processes. Operations are now kept in
  the order they are given, and `set_reproducible` also seeds Python's
  `random`. Samples for a given seed differ from earlier development versions.
- Support any PyTorch device, including `mps`, in
  `ImageClassificationEvaluator`.
- Save candidate plots without opening windows; pass `show_plots=True` to
  `NASController` to open them.
- Add `max_nas_epochs` to `NASController.run` to limit searches that wait for
  a minimum threshold.
- Remove `NASController.reproduce` and `Network.deserialize`, which did not
  work, and the unused bundled copy of Google's NASBench code.
- Add `NASController.register_hook`, a single interface for all pipeline hooks
  (see `Hook`). It replaces the unused `controller.hooks` dictionary.
- Add `BaseOptimizer.ask` and `tell`, which let an optimizer set the training
  budget of each candidate and resume it later. Optimizers that only implement
  `sample` work as before.
- Add `ZeroCostEvaluator`, with SynFlow, SNIP and gradient norm, and parameter
  count and FLOPs as baselines.
- Accept any recorded metric as an objective, by passing its key to
  `add_criterion`.
- Fix `AdaptiveCutoffThreshold` carrying its state from one candidate to the
  next, which cut later candidates short. Custom callbacks that keep a state
  should define `reset()`, which is called before each candidate.
- Fix operations whose declared output shape did not match their actual output,
  which made some sampled networks fail: `ResidualBlock` with more input
  channels than filters, and `ActivatedConv` with a stride above 1.
  `ActivatedConv` also ignored its stride when separable.
- Fix convolutions being rejected when their kernel is larger than the input,
  although their padding makes them valid. For the same reason, `DilatedConv2d`
  was only offered with a kernel size of 1, and so was never dilated. Dilated
  convolutions now also use enough padding to keep their resolution. Samples for
  a given seed differ if the search space has any of these operations.
- Fix the FLOPs of `ConvBnReLUBlock`, `ResidualBlock` and `InceptionBlock`,
  which used the input's channel count for layers that operate on the output's.
- Stop offering `ReduceResolution` and `InstanceNormalization` for feature maps
  that are too small for them.
- Fix the `MODEL_SIZE` and `COMP_PERF` objectives, which had no effect when
  candidates were trained. Their thresholds are now enforced too, so a search
  may stop earlier, or continue for longer, than before. A warning is logged if
  an objective is not recorded by the evaluator.
- Rewrite `CellSearchSpace` as a trainable micro search space. It searches for one
  normal and one reduction cell, checks each operation at every depth where the
  cell is repeated, and compiles to a regular `Network`. Samples are now
  `(adjacency, operations, cells)` tuples instead of `ArchSpec` objects.
- Rewrite `GeneticAlgorithms`. Add crossover, and let parents compete with their
  children to survive. Before, each generation replaced the previous one, even if
  it was worse.
- Rewrite `ReinforcementLearning` with an LSTM policy. It learns from the most
  recent `batch_size` candidates, scored together, and no longer learns from
  choices that led to discarded samples. Its defaults have changed.
- Add `crossover` to search spaces, implemented for macro, NASBench-101 and cell.
- Fix mutation in macro search spaces, which could also change the settings of
  pooling operations it was meant to keep.
- Fix networks with `GlobalAvgPool2d` failing to compile, and macro search spaces
  failing when no edges were sampled or when a graph without operations was
  mutated.
- Fix training appearing to freeze on macOS after each pass through the data,
  where the loader waited for 5 seconds per worker.
- Fix NASBench-101 queries missing most sampled architectures, which were then
  recorded with an accuracy of 0. This requires `nasbenchapi` 1.0.6 or later. An
  architecture that is not in the benchmark now raises an error.
- Declare `networkx` and `psutil` as dependencies and drop `scikit-learn`.
