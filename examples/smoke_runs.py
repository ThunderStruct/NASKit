"""
Lightweight smoke runs to exercise NASKit components.
"""
import sys
import os
import torchvision.transforms as transforms
import torch

sys.path.insert(0, os.path.abspath(
    os.path.join(os.path.dirname(__file__), '..')
))

from naskit.src.neural_architecture_search.nas_controller import NASController
from naskit.src.search_algorithms.optimizers.random_search import RandomSearch
from naskit.src.evaluation_strategy.image_classification_evaluator import \
    ImageClassificationEvaluator
from naskit.src.evaluation_strategy.queryable_benchmark_evaluator import \
    QueryableBenchmarkEvaluator
from naskit.src.search_space.search_spaces.macro_search_space import \
    MacroSearchSpace
from naskit.src.search_space.search_spaces.cell_search_space import \
    CellSearchSpace
from naskit.src.search_space.search_spaces.nasbench_search_space import \
    NASBenchSearchSpace
from naskit.src.search_space.operations import reduction_ops
from naskit.src.search_space.operations import composite_ops
from naskit.src.search_space.operations import activation_ops
from naskit.src.task.vision_task import VisionTask
from naskit.src.preprocessing.vision_datasource import VisionDataSource
from naskit.src.preprocessing.nasbench_datasource import NASBenchDataSource


def run_macro_cifar10(device=None):
    device = device or torch.device(
        'cuda' if torch.cuda.is_available() else 'cpu'
    )
    operations = [
        reduction_ops.MaxPool2d,
        reduction_ops.AvgPool2d,
        composite_ops.ConvBnReLUBlock,
        activation_ops.ReLU
    ]
    search_space = MacroSearchSpace(num_vertices=5, operations=operations)

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2470, 0.2435, 0.2616))
    ])
    datasource = VisionDataSource(path='../data',
                                  dataset=VisionDataSource.Dataset.CIFAR10,
                                  autoload=True,
                                  transform=transform)

    task = VisionTask(id=101, version=1, name='cifar10-smoke',
                      datasource=datasource, search_space=search_space,
                      nas_epochs=1, candidate_epochs=1, train_batch_size=64,
                      val_batch_size=64, learning_rate=0.001)

    evaluator = ImageClassificationEvaluator(device=device,
                                             save_training_logs=False,
                                             verbose=False)
    optimizer = RandomSearch(invalid_arch_tolerance=5)
    controller = NASController(search_algorithm=optimizer,
                               evaluation_strategy=evaluator,
                               visualize_candidates=False)
    controller.run(task)


def run_nasbench_query():
    search_space = NASBenchSearchSpace()
    datasource = NASBenchDataSource(
        path='./data',
        dataset=NASBenchDataSource.Dataset.NASBENCH_101,
        autoload=True
    )
    task = VisionTask(id=201, version=1, name='nasbench101-smoke',
                      datasource=datasource,
                      search_space=search_space,
                      nas_epochs=1)

    evaluator = QueryableBenchmarkEvaluator()
    optimizer = RandomSearch(invalid_arch_tolerance=5)
    controller = NASController(search_algorithm=optimizer,
                               evaluation_strategy=evaluator,
                               visualize_candidates=False)
    controller.run(task)


def run_cell_sampling():
    operations = [
        composite_ops.ConvBnReLUBlock,
        reduction_ops.MaxPool2d,
        activation_ops.ReLU
    ]
    search_space = CellSearchSpace(operations=operations,
                                   num_cells=3,
                                   nodes_per_cell=3)
    parent = search_space.sample(in_shape=(1, 3, 32, 32),
                                 out_shape=(1, 10))
    child = search_space.mutate(parent=parent,
                                in_shape=(1, 3, 32, 32),
                                out_shape=(1, 10))

    # stems + 3 cells of 2 inputs and 3 nodes each
    assert len(parent[1]) == len(child[1]) == 17


if __name__ == '__main__':
    run_macro_cifar10()
    run_nasbench_query()
    run_cell_sampling()
