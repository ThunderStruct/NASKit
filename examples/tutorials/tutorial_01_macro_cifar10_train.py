"""
Tutorial 01: macro search on CIFAR-10 with training from scratch.
"""
import torch
import torchvision.transforms as transforms

from naskit import NASController
from naskit import RandomSearch
from naskit import MacroSearchSpace
from naskit import ImageClassificationEvaluator
from naskit import VisionTask
from naskit import VisionDataSource
from naskit.src.search_space.operations import reduction_ops
from naskit.src.search_space.operations import composite_ops
from naskit.src.search_space.operations import activation_ops


def build_components():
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
    datasource = VisionDataSource(path='./data',
                                  dataset=VisionDataSource.Dataset.CIFAR10,
                                  autoload=True,
                                  transform=transform)

    task = VisionTask(id=11, version=1, name='tutorial-macro-cifar10',
                      datasource=datasource, search_space=search_space,
                      nas_epochs=1, candidate_epochs=1,
                      train_batch_size=64, val_batch_size=64,
                      learning_rate=0.001)

    evaluator = ImageClassificationEvaluator(
        device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'),
        save_training_logs=False,
        verbose=False
    )
    optimizer = RandomSearch(invalid_arch_tolerance=5)
    controller = NASController(search_algorithm=optimizer,
                               evaluation_strategy=evaluator,
                               visualize_candidates=False)
    return controller, task


def main():
    controller, task = build_components()
    controller.run(task)


if __name__ == '__main__':
    main()

