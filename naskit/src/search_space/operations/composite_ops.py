from copy import deepcopy
from .activation_ops import Swish
from .searchable_operation import AbstractOperation
from .activation_ops import ReLU
from .activation_ops import LeakyReLU
from ...utilities.functional.flops_estimation import calculate_conv_flops
from .activation_ops import HSwish
from ...utilities.functional.flops_estimation import calculate_norm_flops
from .base_operation import OperationType
from ...utilities.functional.module_utils import kernel_based_outshape
from ...utilities.functional.module_utils import kernel_based_validation
from ...utilities.functional.flops_estimation import calculate_pool_flops
import torch.nn as nn
import torch

#=================================================================
# COMPOSITE OPS
#=================================================================


class ActivatedConv(AbstractOperation):

    OPERATION_TYPE = OperationType.COMPOSITE_OP
    HYPERPARAMS = {
        'filter_count': [8, 16, 32, 64, 128],
        'kernel_size': [1, 3, 5, 7, 9],
        'stride': [1, 2, 3],
        'dilation': [1, 2, 3],
        'activation': [ReLU, Swish, HSwish, LeakyReLU],
        'separable': [True, False]
    }

    def __init__(self, in_shape, out_shape, filter_count,
                 kernel_size, activation, stride, dilation, separable,
                 **kwargs):
        super(ActivatedConv, self).__init__(in_shape, out_shape, **kwargs)

        self.kernel_size = kernel_size
        self.filter_count = filter_count
        self.padding = (kernel_size - 1) // 2
        self.separable = separable
        self.stride = stride
        self.dilation = dilation

        if separable:
            self.depthwise = nn.Conv2d(in_shape[1],
                                       in_shape[1],
                                       kernel_size,
                                       padding=self.padding,
                                       groups=in_shape[1])
            self.pointwise = nn.Conv2d(in_shape[1], filter_count, 1)
        else:
            self.conv = nn.Conv2d(in_shape[1],
                                  filter_count,
                                  kernel_size,
                                  stride=stride,
                                  padding=self.padding,
                                  dilation=dilation)

        self.activation = activation(id=-1,
                                     in_shape=out_shape, out_shape=out_shape)

    def forward(self, x):
        """
        Perform a forward pass through the operation

        Args:
            x (:class:`torch.Tensor`): the operation's input data

        Returns:
            :class:`torch.Tensor`: the operation's output data
        """

        if separable:
            x = self.depthwise(x)
            x = self.pointwise(x)
        else:
            x = self.conv()

        x = self.activation(x)

        return x

    @property
    def flops(self):
        """
        Calculates the FLOPs used for this operation

        Returns:
            :obj:`float`: the operation's FLOPs
        """

        return calculate_conv_flops(in_shape=self.in_shape,
                                    out_shape=self.out_shape,
                                    kernel_size=self.kernel_size,
                                    separable=self.separable)



    @staticmethod
    def get_partials(in_shape):
        """
        Gets partial functions with all valid hyperparameter combinations
        given the input shape.

        Uses lazy initialization over :func:`~BaseOperation.get_all_partials`
        for faster performance (the cache uses minimal memory as these are
        uninitialized partials)

        Args:
            in_shape (:class:`torch.Tensor`) the 4-dim shape of the input \
            feature map (NxCxHxW)
        Returns:
            list: a list of partial functions with initialized valid \
            hyperparameters
        """
        # deepcopy the memoized partials list
        partials = deepcopy(ActivatedConv.get_all_partials())

        for idx, p_op in enumerate(partials):
            k_size = p_op.keywords['kernel_size']
            fc = p_op.keywords['filter_count']
            out_shape = kernel_based_outshape(in_shape=in_shape,
                                              kernel_size=k_size,
                                              filter_count=fc,
                                              stride=1,
                                              padding='same',
                                              dilation=1)

            partials[idx].keywords['in_shape'] = in_shape
            partials[idx].keywords['out_shape'] = out_shape
            partials[idx].keywords['padding'] = 'same'

        # validate operation
        partials = list(filter(lambda p: kernel_based_validation(**p.keywords),
                               partials))

        return partials


class ConvBnReLUBlock(AbstractOperation):

    OPERATION_TYPE = OperationType.COMPOSITE_OP
    HYPERPARAMS = {
        'filter_count': [8, 16, 32, 64, 128],
        'kernel_size': [1, 3, 5]
    }

    def __init__(self, in_shape, out_shape, filter_count,
                 kernel_size, **kwargs):
        super(ConvBnReLUBlock, self).__init__(in_shape, out_shape, **kwargs)

        self.kernel_size = kernel_size
        self.filter_count = filter_count
        self.padding = (kernel_size - 1) // 2

        self.conv = nn.Conv2d(in_shape[1],
                              filter_count,
                              kernel_size,
                              stride=1,
                              padding=self.padding)
        self.bn = nn.BatchNorm2d(filter_count)
        self.relu = nn.ReLU()

    def forward(self, x):
        """
        Perform a forward pass through the operation

        Args:
            x (:class:`torch.Tensor`): the operation's input data

        Returns:
            :class:`torch.Tensor`: the operation's output data
        """

        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        return x

    @property
    def flops(self):
        """
        Calculates the FLOPs used for this operation

        Returns:
            :obj:`float`: the operation's FLOPs
        """

        c_flops = calculate_conv_flops(in_shape=self.in_shape,
                                       out_shape=self.out_shape,
                                       kernel_size=self.kernel_size)
        bn_flops = calculate_norm_flops(in_shape=self.in_shape)

        return c_flops + bn_flops

    @staticmethod
    def get_partials(in_shape):
        """
        Gets partial functions with all valid hyperparameter combinations
        given the input shape.

        Uses lazy initialization over :func:`~BaseOperation.get_all_partials`
        for faster performance (the cache uses minimal memory as these are
        uninitialized partials)

        Args:
            in_shape (:class:`torch.Tensor`) the 4-dim shape of the input \
            feature map (NxCxHxW)
        Returns:
            list: a list of partial functions with initialized valid \
            hyperparameters
        """
        # deepcopy the memoized partials list
        partials = deepcopy(ConvBnReLUBlock.get_all_partials())

        for idx, p_op in enumerate(partials):
            k_size = p_op.keywords['kernel_size']
            fc = p_op.keywords['filter_count']
            out_shape = kernel_based_outshape(in_shape=in_shape,
                                              kernel_size=k_size,
                                              filter_count=fc,
                                              stride=1,
                                              padding='same',
                                              dilation=1)

            partials[idx].keywords['in_shape'] = in_shape
            partials[idx].keywords['out_shape'] = out_shape
            partials[idx].keywords['stride'] = 1
            partials[idx].keywords['dilation'] = 1
            partials[idx].keywords['padding'] = 'same'

        # validate operation
        partials = list(filter(lambda p: kernel_based_validation(**p.keywords),
                               partials))

        return partials


class ResidualBlock(AbstractOperation):

    OPERATION_TYPE = OperationType.COMPOSITE_OP
    HYPERPARAMS = {
        'filter_count': [ 16, 32, 64 ]
    }

    def __init__(self, in_shape, out_shape, filter_count,
                 stride=1, **kwargs):
        super(ResidualBlock, self).__init__(in_shape, out_shape, **kwargs)

        self.stride = stride
        self.filter_count = filter_count

        self.conv1 = nn.Conv2d(in_shape[1], filter_count, kernel_size=3,
                               stride=stride, padding=1)
        self.bn1 = nn.BatchNorm2d(filter_count)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv2d(filter_count, filter_count, kernel_size=3,
                               stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(filter_count)
        self.downsample = nn.Sequential(
            nn.Conv2d(in_shape[1], filter_count, kernel_size=1, stride=stride),
            nn.BatchNorm2d(filter_count)
        )

    def forward(self, x):
        """
        Perform a forward pass through the operation

        Args:
            x (:class:`torch.Tensor`): the operation's input data

        Returns:
            :class:`torch.Tensor`: the operation's output data
        """

        identity = x

        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.conv2(x)
        x = self.bn2(x)

        if self.downsample is not None:
            identity = self.downsample(identity)

        x += identity
        x = self.relu(x)
        return x

    @property
    def flops(self):
        """
        Calculates the FLOPs used for this operation

        Returns:
            :obj:`float`: the operation's FLOPs
        """

        c1_flops = calculate_conv_flops(in_shape=self.in_shape,
                                        out_shape=self.in_shape, # padding:same
                                        kernel_size=3)
        bn_flops = calculate_norm_flops(in_shape=self.in_shape)

        c2_flops = calculate_conv_flops(in_shape=self.in_shape,
                                        out_shape=self.out_shape,
                                        kernel_size=3)


        ds_flops = calculate_conv_flops(in_shape=self.in_shape,
                                        out_shape=self.out_shape,
                                        kernel_size=1)

        return c1_flops + bn_flops * 3 + c2_flops + ds_flops

    @staticmethod
    def get_partials(in_shape):
        """
        Gets partial functions with all valid hyperparameter combinations
        given the input shape.

        Uses lazy initialization over :func:`~BaseOperation.get_all_partials`
        for faster performance (the cache uses minimal memory as these are
        uninitialized partials)

        Args:
            in_shape (:class:`torch.Tensor`) the 4-dim shape of the input \
            feature map (NxCxHxW)
        Returns:
            list: a list of partial functions with initialized valid \
            hyperparameters
        """
        # deepcopy the memoized partials list
        partials = deepcopy(ResidualBlock.get_all_partials())

        for idx, p_op in enumerate(partials):
            fc = p_op.keywords['filter_count']
            out_shape = kernel_based_outshape(in_shape=in_shape,
                                              kernel_size=3,
                                              filter_count=fc,
                                              stride=1,
                                              padding=1,
                                              dilation=1)
            out_shape = kernel_based_outshape(in_shape=out_shape,
                                              kernel_size=3,
                                              filter_count=fc,
                                              stride=1,
                                              padding=1,
                                              dilation=1)
            out_shape = (
                out_shape[0],
                max(out_shape[1], in_shape[1]),
                out_shape[2],
                out_shape[3]
            )       # all dimensions remain the same,
                    # the larger of the 2 channels (residual block / identity)
                    # is used

            partials[idx].keywords['in_shape'] = in_shape
            partials[idx].keywords['out_shape'] = out_shape

        return partials


class InceptionBlock(AbstractOperation):

    OPERATION_TYPE = OperationType.COMPOSITE_OP
    HYPERPARAMS = {
        'filter_count_1': [ 16, 32 ],
        'filter_count_3': [ 16, 32, 64 ],
        'filter_count_5': [ 32, 64 ],
        'filter_count': [ 32, 64 ]
    }

    def __init__(self, in_shape, out_shape, filter_count_1, filter_count_3,
                 filter_count_5, filter_count, **kwargs):
        super(InceptionBlock, self).__init__(in_shape, out_shape, **kwargs)

        self.filter_count = filter_count
        self.filter_count_1 = filter_count_1
        self.filter_count_3 = filter_count_3
        self.filter_count_5 = filter_count_5

        self.branch1 = nn.Conv2d(in_shape[1], filter_count_1, kernel_size=1)
        self.branch2 = nn.Sequential(
            nn.Conv2d(in_shape[1], filter_count_3, kernel_size=1),
            nn.Conv2d(filter_count_3, filter_count_3, kernel_size=3, padding=1)
        )
        self.branch3 = nn.Sequential(
            nn.Conv2d(in_shape[1], filter_count_5, kernel_size=1),
            nn.Conv2d(filter_count_5, filter_count_5, kernel_size=5, padding=2)
        )
        self.branch4 = nn.Sequential(
            nn.MaxPool2d(kernel_size=3, stride=1, padding=1),
            nn.Conv2d(in_shape[1], filter_count, kernel_size=1)
        )

    def forward(self, x):
        """
        Perform a forward pass through the operation

        Args:
            x (:class:`torch.Tensor`): the operation's input data

        Returns:
            :class:`torch.Tensor`: the operation's output data
        """

        out1 = self.branch1(x)
        out2 = self.branch2(x)
        out3 = self.branch3(x)
        out4 = self.branch4(x)
        out = torch.cat((out1, out2, out3, out4), 1)

        return out

    @property
    def flops(self):
        """
        Calculates the FLOPs used for this operation

        Returns:
            :obj:`float`: the operation's FLOPs
        """

        c_flops = calculate_conv_flops(in_shape=self.in_shape,
                                       out_shape=self.in_shape,
                                       kernel_size=1)
        c_flops += calculate_conv_flops(in_shape=self.in_shape,
                                        out_shape=self.in_shape,
                                        kernel_size=1)
        c_flops += calculate_conv_flops(in_shape=self.in_shape,
                                        out_shape=self.in_shape,
                                        kernel_size=3)
        c_flops += calculate_conv_flops(in_shape=self.in_shape,
                                        out_shape=self.in_shape,
                                        kernel_size=1)
        c_flops += calculate_conv_flops(in_shape=self.in_shape,
                                        out_shape=self.in_shape,
                                        kernel_size=5)
        c_flops += calculate_conv_flops(in_shape=self.in_shape,
                                        out_shape=self.out_shape,
                                        kernel_size=1)
        m_flops = calculate_pool_flops(out_shape=self.out_shape,
                                       flops_per_element=1)

        return c_flops + m_flops

    @staticmethod
    def get_partials(in_shape):
        """
        Gets partial functions with all valid hyperparameter combinations
        given the input shape.

        Uses lazy initialization over :func:`~BaseOperation.get_all_partials`
        for faster performance (the cache uses minimal memory as these are
        uninitialized partials)

        Args:
            in_shape (:class:`torch.Tensor`) the 4-dim shape of the input \
            feature map (NxCxHxW)
        Returns:
            list: a list of partial functions with initialized valid \
            hyperparameters
        """
        # deepcopy the memoized partials list
        partials = deepcopy(InceptionBlock.get_all_partials())

        for idx, p_op in enumerate(partials):

            countof = lambda kw: p_op.keywords[kw]
            out_shape = (
                in_shape[0],
                sum([countof('filter_count_1'),  # channel-wise concat
                    countof('filter_count_3'),
                    countof('filter_count_5'),
                    countof('filter_count')]),
                in_shape[2],
                in_shape[3]
            )
            partials[idx].keywords['in_shape'] = in_shape
            partials[idx].keywords['out_shape'] = out_shape

        return partials


