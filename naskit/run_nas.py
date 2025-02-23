from src.task.vision_task import VisionTask
from src.search_space.operations.reduction_ops import StridedSepConv
from src.search_space.operations.reduction_ops import TransformChannels
from src.search_algorithms.optimizers.random_search import RandomSearch
from src.evaluation_strategy.evaluation_callbacks.act import AdaptiveCutoffThreshold
from src.search_space.operations.activation_ops import HSwish
from src.utilities.reproducibility import set_reproducible
from src.search_space.operations.reduction_ops import MaxPool2d
from src.search_space.operations.reduction_ops import AvgPool2d
from src.evaluation_strategy.image_classification_evaluator import ImageClassificationEvaluator
from src.search_space.operations.norm_ops import Dropout
from src.preprocessing.transforms import cifar10_transforms
from src.utilities.params import Params
from src.preprocessing.transforms import mnist_transforms
from src.search_space.operations.fe_operations import DilatedConv2d
from src.neural_architecture_search.nas import NAS
from src.search_space.operations.reduction_ops import ReduceResolution
from src.search_space.operations.norm_ops import InstanceNormalization
from src.search_space.operations.norm_ops import LayerNormalization
from src.search_space.operations.norm_ops import GroupNormalization
from src.search_space.operations.activation_ops import Swish
from src.search_space.operations.fe_operations import Identity
from src.search_space.operations.activation_ops import LeakyReLU
from src.search_space.operations.activation_ops import ReLU
from src.utilities.logger import Logger
from src.preprocessing.vision_datasource import VisionDataSource
from src.search_space.operations.fe_operations import SepConv2d
from src.search_space.operations.reduction_ops import StridedConv2d
from src.evaluation_strategy.xai_interpreters.dtd import DeepTaylorDecomposition
from src.search_space.operations.norm_ops import BatchNormalization
from src.objective.image_classification_objective import ICObjective
from src.search_space.operations.fe_operations import Conv2d
from src.search_space.search_spaces.macro_search_space import MacroSearchSpace

import torch

OPERATIONS = [
    Conv2d,
    SepConv2d,
    DilatedConv2d,
    Identity,

    MaxPool2d,
    AvgPool2d,
    # GlobalAvgPool2d, # flattens the spatial dimensions (keeps the channel
                       # dim), hence invalidating most operations it precedes
    TransformChannels,
    ReduceResolution,
    StridedConv2d,
    StridedSepConv,

    BatchNormalization,
    LayerNormalization,
    GroupNormalization,
    InstanceNormalization,
    Dropout,

    ReLU,
    Swish,
    HSwish,
    LeakyReLU,

    # ConvBnReluBlock,
    # ResidualBlock,
    # InceptionBlock
]

config = Params.get_args()

set_reproducible(random_seed=42)


# Dataset
cifar10_dataset = VisionDataSource(
    path='./cifar10',
    dataset=VisionDataSource.Dataset.CIFAR10,
    transform=cifar10_transforms()
)
cifar10_dataset.load()

mnist_dataset = VisionDataSource(
    path='./mnist',
    dataset=VisionDataSource.Dataset.MNIST,
    transform=mnist_transforms()
)
mnist_dataset.load()


# Search Space
ss = MacroSearchSpace(
    num_vertices=7,
    operations=OPERATIONS,
    encoding='graph'
)


# Tasks
cifar10_task = VisionTask(
    id=0,
    version=0,
    name='cifar10',
    datasource=cifar10_dataset,
    candidate_epochs=5,
    nas_epochs=3,
    search_space=ss
)

mnist_obj = ICObjective()
mnist_obj.add_criterion(metric=ICObjective.Metric.VAL_ACC,
                        min_threshold=0.6,
                        target_threshold=0.9,
                        thresholds_enabled=True)
mnist_task = VisionTask(
    id=1,
    version=0,
    name='mnist',
    datasource=mnist_dataset,
    candidate_epochs=3,
    nas_epochs=10,
    search_space=ss,
    objective=mnist_obj,
    callbacks=[
        AdaptiveCutoffThreshold()
    ]
)
input_shape, output_shape = cifar10_task.shapes
Logger.info(f'Shapes: {input_shape} | {output_shape}')

# Optimizer
search_algorithm = RandomSearch()


# XAI Interpreter
xai_interpreter = DeepTaylorDecomposition(false_pred_count=32,
                                          true_pred_count=32)


# Evaluation Strategy
evaluation_strategy = ImageClassificationEvaluator(
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'),
    save_training_logs=True,
    verbose=True,
    xai_interpreter=xai_interpreter
)


# Neural Architecture Search
nas = NAS(search_algorithm=search_algorithm,
          evaluation_strategy=evaluation_strategy)

try:
    nas.run(task=mnist_task)
except Exception as e:
    print(e)
    raise e
