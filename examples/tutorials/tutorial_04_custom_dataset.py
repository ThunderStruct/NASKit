"""
Tutorial 04: custom dataset workflow using the built-in vision datasource.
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


def build_components(data_path='./data/custom_dataset'):
    operations = [
        reduction_ops.MaxPool2d,
        composite_ops.ConvBnReLUBlock,
        activation_ops.ReLU
    ]
    search_space = MacroSearchSpace(num_vertices=5, operations=operations)

    transform = transforms.Compose([
        transforms.ToTensor()
    ])
    datasource = VisionDataSource(path=data_path,
                                  dataset=VisionDataSource.Dataset.CUSTOM,
                                  autoload=True,
                                  transform=transform)

    task = VisionTask(id=14, version=1, name='tutorial-custom-dataset',
                      datasource=datasource, search_space=search_space,
                      nas_epochs=1, candidate_epochs=1,
                      train_batch_size=32, val_batch_size=32,
                      learning_rate=0.001)

    evaluator = ImageClassificationEvaluator(device=torch.device('cpu'),
                                             save_training_logs=False,
                                             verbose=False)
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

