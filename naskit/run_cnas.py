from ..task.vision_task import VisionTask
from ..search_space.operations.reduction_ops import StridedSepConv
from ..search_space.operations.reduction_ops import TransformChannels
from ..search_algorithms.optimizers.random_search import RandomSearch
from ..task.task_manager import TaskManager
from ..search_space.operations.activation_ops import HSwish
from ..utilities.functional.search_space_utils import spatial_ops_boost_hook
import torch
from ..search_space.operations.reduction_ops import MaxPool2d
from ..search_space.operations.reduction_ops import AvgPool2d
from ..evaluation_strategy.base_evaluator.image_cassification_evaluator import ImageClassificationEvaluator
from ..search_space.operations.norm_ops import Dropout
from ..preprocessing.transforms import cifar10_transforms
from ..neural_architecture_search.cnas import ContinualNAS
from ..utilities.params import Params
from ..preprocessing.transforms import mnist_transforms
from ..search_space.operations.fe_operations import DilatedConv2d
from ..search_space.operations.reduction_ops import ReduceResolution
from ..search_space.operations.norm_ops import InstanceNormalization
from ..search_space.operations.norm_ops import LayerNormalization
from ..search_space.operations.norm_ops import GroupNormalization
from ..search_space.operations.activation_ops import Swish
from ..search_space.operations.fe_operations import Identity
from ..search_space.operations.activation_ops import LeakyReLU
from ..search_space.operations.activation_ops import ReLU
from ..utilities.logger import Logger
from ..preprocessing.vision_datasource import VisionDataSource
from ..preprocessing.transforms import cifar100_transforms
from ..search_space.operations.fe_operations import SepConv2d
from ..search_space.operations.reduction_ops import StridedConv2d
from ..evaluation_strategy.xai_interpreters.dtd import DeepTaylorDecomposition
from ..search_space.operations.norm_ops import BatchNormalization
from ..objective.image_classification_objective import ICObjective
from ..search_space.operations.fe_operations import Conv2d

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

# set_reproducible(random_seed=42)

# Datasets
mnist_dataset = VisionDataSource(path='./mnist/',
                                 dataset=VisionDataSource.Dataset.MNIST,
                                 transform=mnist_transforms(),
                                 autoload=True)
mnist_obj = ICObjective()
mnist_obj.add_criterion(metric=ICObjective.Metric.VAL_ACC,
                        min_threshold=0.6,
                        target_threshold=0.9,
                        thresholds_enabled=False,
                        score_weight=0.7)   # score weights will be normalized;
                                            # they are just relative to each
                                            # other
mnist_obj.add_criterion(metric=ICObjective.Metric.MODEL_SIZE,
                        score_weight=0.1)
mnist_obj.add_criterion(metric=ICObjective.Metric.TRAIN_ACC_CONV,
                        score_weight=0.2)

cifar10_dataset = VisionDataSource(path='./cifar10/',
                                   dataset=VisionDataSource.Dataset.CIFAR10,
                                   transform=cifar10_transforms(),
                                   autoload=True)
cifar10_obj = ICObjective()
cifar10_obj.add_criterion(metric=ICObjective.Metric.VAL_ACC,
                          min_threshold=0.6,
                          target_threshold=0.9,
                          thresholds_enabled=False,
                          score_weight=0.8)
cifar10_obj.add_criterion(metric=ICObjective.Metric.TRAIN_ACC_CONV,
                          score_weight=0.2,
                          thresholds_enabled=False)

VisionDataSource.download_cifar100(path='./cifar100/',
                                   force_overwrite=False,
                                   allow_segmentation=True)

# Search Space
ss = LWSearchSpace(
    num_vertices=6,
    operations=OPERATIONS,
    encoding='graph',
)

ss.register_sampling_hook('spatial_ops_boost', spatial_ops_boost_hook)

# Tasks
def visiontaskfactory(id, version, name, datasource, obj=None):
    task = VisionTask(id=id, version=version, name=name, datasource=datasource,
                      search_space=ss,
                      nas_epochs=3, candidate_epochs=2, objective=obj,
                      callbacks=[])
    input_shape, output_shape = task.shapes

    Logger.info(f'Task ({id}; {name}) - Shapes: {input_shape} | {output_shape}')

    return task


task_manager = TaskManager()
task_manager.add_task(visiontaskfactory(0, 0, 'cifar10', cifar10_dataset,
                                        cifar10_obj))
task_manager.add_task(visiontaskfactory(1, 0, 'mnist', mnist_dataset,
                                        mnist_obj))


c100_ds = VisionDataSource.Dataset.CIFAR100
for seg_idx in range(10):
    # segment_size = 10
    tns = cifar100_transforms()
    seg_task = VisionDataSource.class_segmentation_factory('./cifar100',
                                                           dataset=c100_ds,
                                                           segment_size=10,
                                                           segment_idx=seg_idx,
                                                           transform=tns)

    cifar100_obj = ICObjective()
    cifar100_obj.add_criterion(metric=ICObjective.Metric.VAL_ACC,
                               min_threshold=0.15,
                               target_threshold=0.9,
                               thresholds_enabled=True,
                               score_weight=0.8)
    cifar100_obj.add_criterion(metric=ICObjective.Metric.TRAIN_ACC_CONV,
                               score_weight=0.1)
    cifar100_obj.add_criterion(metric=ICObjective.Metric.COMP_PERF,
                               score_weight=0.1)
    task_manager.add_task(visiontaskfactory(2, seg_idx,
                                            f'cifar100_{seg_idx}', seg_task,
                                            cifar100_obj))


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
nas = ContinualNAS(search_algorithm=search_algorithm,
                   evaluation_strategy=evaluation_strategy)

try:
    nas.run(task_manager=task_manager)
except Exception as e:
    print(e)
    raise e
#finally:
    # runtime.unassign()


