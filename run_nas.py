import torch
import torchvision.transforms as transforms
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '.')))

from naskit.src.neural_architecture_search.nas_controller import NASController
from naskit.src.search_algorithms.optimizers.random_search import RandomSearch
from naskit.src.evaluation_strategy.image_classification_evaluator import ImageClassificationEvaluator
from naskit.src.search_space.search_spaces.macro_search_space import MacroSearchSpace
from naskit.src.search_space.operations import reduction_ops, composite_ops, activation_ops
from naskit.src.task.vision_task import VisionTask
from naskit.src.preprocessing.vision_datasource import VisionDataSource

def main():
    # 1. Define the search space
    operations = [
        reduction_ops.MaxPool2d,
        reduction_ops.AvgPool2d,
        composite_ops.ConvBnReLUBlock,
        activation_ops.ReLU
    ]
    search_space = MacroSearchSpace(num_vertices=5, operations=operations)

    # 2. Define the datasource
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])
    datasource = VisionDataSource(path='./data', dataset=VisionDataSource.Dataset.CIFAR10, autoload=True, transform=transform)

    # 3. Define the task
    task = VisionTask(id=1, version=1, name='CIFAR10-test', datasource=datasource, search_space=search_space, nas_epochs=2, candidate_epochs=1)

    # 4. Define the evaluation strategy
    evaluator = ImageClassificationEvaluator(
        torch.device('cuda' if torch.cuda.is_available() else 'cpu'),
        save_training_logs=True,
        verbose=True
    )

    # 5. Define the search algorithm
    optimizer = RandomSearch()

    # 6. Setup the NAS controller
    controller = NASController(search_algorithm=optimizer, evaluation_strategy=evaluator)

    # 7. Run the NAS
    controller.run(task)

if __name__ == '__main__':
    main() 
