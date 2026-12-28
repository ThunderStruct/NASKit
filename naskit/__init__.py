"""NASKit public API.

The top-level package intentionally exposes the small set of classes most users
need for ordinary experiments. Deeper ``naskit.src`` imports remain available
for development, but should be treated as lower-level implementation modules.
"""

from importlib import import_module

__version__ = "0.1.1"

_CLASS_EXPORTS = {
    # First-class release surface.
    'NASController':
        'naskit.src.neural_architecture_search.nas_controller',
    'RandomSearch':
        'naskit.src.search_algorithms.optimizers.random_search',
    'MacroSearchSpace':
        'naskit.src.search_space.search_spaces.macro_search_space',
    'NASBenchSearchSpace':
        'naskit.src.search_space.search_spaces.nasbench_search_space',
    'ImageClassificationEvaluator':
        'naskit.src.evaluation_strategy.image_classification_evaluator',
    'QueryableBenchmarkEvaluator':
        'naskit.src.evaluation_strategy.queryable_benchmark_evaluator',
    'ZeroCostEvaluator':
        'naskit.src.evaluation_strategy.zero_cost_evaluator',
    'VisionTask':
        'naskit.src.task.vision_task',
    'VisionDataSource':
        'naskit.src.preprocessing.vision_datasource',
    'NASBenchDataSource':
        'naskit.src.preprocessing.nasbench_datasource',
    # Pipeline hooks.
    'Hook':
        'naskit.src.utilities.hooks',
    # Extension base classes.
    'BaseSearchSpace':
        'naskit.src.search_space.search_spaces.base_search_space',
    'BaseOptimizer':
        'naskit.src.search_algorithms.optimizers.base_optimizer',
    'BaseEvaluator':
        'naskit.src.evaluation_strategy.base_evaluator',
    'Candidate':
        'naskit.src.search_algorithms.candidate',
    # Experimental but intentionally reachable.
    'CellSearchSpace':
        'naskit.src.search_space.search_spaces.cell_search_space',
    'GeneticAlgorithms':
        'naskit.src.search_algorithms.optimizers.genetic_algorithms',
    'ReinforcementLearning':
        'naskit.src.search_algorithms.optimizers.reinforcement_learning',
}

_MODULE_EXPORTS = {
    'activation_ops':
        'naskit.src.search_space.operations.activation_ops',
    'composite_ops':
        'naskit.src.search_space.operations.composite_ops',
    'reduction_ops':
        'naskit.src.search_space.operations.reduction_ops',
    'norm_ops':
        'naskit.src.search_space.operations.norm_ops',
    'fe_operations':
        'naskit.src.search_space.operations.fe_operations',
}

_OPTIONAL_EXPORTS = {
    'NASBenchSearchSpace',
    'QueryableBenchmarkEvaluator',
}

__stable__ = [
    'NASController',
    'RandomSearch',
    'MacroSearchSpace',
    'NASBenchSearchSpace',
    'ImageClassificationEvaluator',
    'QueryableBenchmarkEvaluator',
    'ZeroCostEvaluator',
    'VisionTask',
    'VisionDataSource',
    'NASBenchDataSource',
    'BaseSearchSpace',
    'BaseOptimizer',
    'BaseEvaluator',
    'Candidate',
    'Hook',
    'activation_ops',
    'composite_ops',
    'reduction_ops',
]

__experimental__ = [
    'CellSearchSpace',
    'GeneticAlgorithms',
    'ReinforcementLearning',
    'norm_ops',
    'fe_operations',
]

__all__ = __stable__ + __experimental__


def __getattr__(name):
    """Lazily resolve public API symbols."""
    if name in _MODULE_EXPORTS:
        module = import_module(_MODULE_EXPORTS[name])
        globals()[name] = module
        return module

    if name not in _CLASS_EXPORTS:
        raise AttributeError(f'module {__name__!r} has no attribute {name!r}')

    try:
        module = import_module(_CLASS_EXPORTS[name])
    except ImportError as exc:
        if name in _OPTIONAL_EXPORTS:
            raise ImportError(
                f'{name} requires optional NASBench dependencies. '
                'Install with `pip install "naskit-torch[nasbench]"`.'
            ) from exc
        raise

    value = getattr(module, name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(list(globals().keys()) + __all__)
