"""
Tutorial 03: cell search on CIFAR-10 using a zero-cost proxy (no training).
"""
import torch
import torchvision.transforms as transforms

from naskit import NASController
from naskit import GeneticAlgorithms
from naskit import CellSearchSpace
from naskit import ZeroCostEvaluator
from naskit import VisionTask
from naskit import VisionDataSource
from naskit.src.objective.image_classification_objective import ICObjective
from naskit.src.search_space.operations import reduction_ops
from naskit.src.search_space.operations import composite_ops
from naskit.src.search_space.operations import activation_ops


def build_search_space():
    operations = [
        composite_ops.ConvBnReLUBlock,
        reduction_ops.MaxPool2d,
        activation_ops.ReLU
    ]
    search_space = CellSearchSpace(operations=operations,
                                   num_cells=5,
                                   reduction_cell_indices=[1, 3],
                                   nodes_per_cell=3)
    return search_space


def print_sample(search_space):
    _, operations, cells = search_space.sample(in_shape=(1, 3, 32, 32),
                                               out_shape=(1, 10))

    print(f'Network with {len(operations)} operations, stacked from:')
    for cell_type, (adj_matrix, cell_operations) in cells.items():
        print(f'\n{cell_type.value} cell')
        print(adj_matrix)
        for operation in cell_operations:
            print(' ', operation.func.__name__, operation.keywords)


def build_components(search_space):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2470, 0.2435, 0.2616))
    ])
    datasource = VisionDataSource(path='./data',
                                  dataset=VisionDataSource.Dataset.CIFAR10,
                                  autoload=True,
                                  transform=transform)

    objective = ICObjective()
    objective.add_criterion(metric=ICObjective.Metric.SYNFLOW)

    task = VisionTask(id=31, version=1, name='tutorial-cell-cifar10',
                      datasource=datasource, search_space=search_space,
                      objective=objective, nas_epochs=3)

    evaluator = ZeroCostEvaluator(
        device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    )
    optimizer = GeneticAlgorithms(population_size=4)
    controller = NASController(search_algorithm=optimizer,
                               evaluation_strategy=evaluator,
                               visualize_candidates=False)
    return controller, task


def main():
    search_space = build_search_space()
    print_sample(search_space)

    controller, task = build_components(search_space)
    controller.run(task)


if __name__ == '__main__':
    main()
