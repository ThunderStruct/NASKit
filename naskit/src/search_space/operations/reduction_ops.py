from copy import deepcopy
from .searchable_operation import AbstractOperation
from ...utilities.functional.flops_estimation import calculate_conv_flops
from .base_operation import OperationType
from ...utilities.functional.module_utils import kernel_based_outshape
from ...utilities.functional.module_utils import kernel_based_validation
from ...utilities.functional.flops_estimation import calculate_pool_flops
import torch.nn as nn
import torch

#=================================================================
# REDUCTION OPS
#=================================================================


class MaxPool2d(AbstractOperation):

    OPERATION_TYPE = OperationType.REDUCTION_OP
    HYPERPARAMS = {
        'kernel_size': [2, 3],
        'stride': [1, 2],
        'padding': [0, 1, 2]
    }

    def __init__(self, in_shape, out_shape, kernel_size, stride, padding,
                 **kwargs):
        super(MaxPool2d, self).__init__(in_shape, out_shape, **kwargs)

        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

        self.maxpool = nn.MaxPool2d(kernel_size, stride=stride, padding=padding)

    def forward(self, x):
        """
        Perform a forward pass through the operation

        Args:
            x (:class:`torch.Tensor`): the operation's input data

        Returns:
            :class:`torch.Tensor`: the operation's output data
        """

        return self.maxpool(x)

    @property
    def flops(self):
        """
        Calculates the FLOPs used for this operation

        Returns:
            :obj:`float`: the operation's FLOPs
        """

        return calculate_pool_flops(out_shape=self.out_shape,
                                    flops_per_element=1)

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
        partials = deepcopy(MaxPool2d.get_all_partials())

        for idx, p_op in enumerate(partials):
            k_size = p_op.keywords['kernel_size']
            out_shape = kernel_based_outshape(in_shape=in_shape,
                                              kernel_size=k_size,
                                              filter_count=in_shape[1],
                                              stride=p_op.keywords['stride'],
                                              padding=p_op.keywords['padding'],
                                              dilation=1)

            partials[idx].keywords['in_shape'] = in_shape
            partials[idx].keywords['out_shape'] = out_shape
            partials[idx].keywords['dilation'] = 1
            partials[idx].keywords['filter_count'] = in_shape[1]

        # validate operation
        partials = list(filter(lambda p: kernel_based_validation(**p.keywords),
                               partials))

        return partials


class AvgPool2d(AbstractOperation):

    OPERATION_TYPE = OperationType.REDUCTION_OP
    HYPERPARAMS = {
        'kernel_size': [2, 3],
        'stride': [1, 2],
        'padding': [0, 1, 2]
    }

    def __init__(self, in_shape, out_shape, kernel_size, stride, padding,
                 **kwargs):
        super(AvgPool2d, self).__init__(in_shape, out_shape, **kwargs)

        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.avgpool = nn.AvgPool2d(kernel_size, stride=stride, padding=padding)

    def forward(self, x):
        """
        Perform a forward pass through the operation

        Args:
            x (:class:`torch.Tensor`): the operation's input data

        Returns:
            :class:`torch.Tensor`: the operation's output data
        """

        return self.avgpool(x)

    @property
    def flops(self):
        """
        Calculates the FLOPs used for this operation

        Returns:
            :obj:`float`: the operation's FLOPs
        """

        # additions
        fpe = (self.kernel_size**2 - 1) * self.in_shape[1] * \
        self.out_shape[2] * self.out_shape[3]

        # divisions are accounted for below
        return calculate_pool_flops(out_shape=self.out_shape,
                                    flops_per_element=fpe)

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
        partials = deepcopy(AvgPool2d.get_all_partials())

        for idx, p_op in enumerate(partials):
            k_size = p_op.keywords['kernel_size']
            out_shape = kernel_based_outshape(in_shape=in_shape,
                                              kernel_size=k_size,
                                              filter_count=in_shape[1],
                                              stride=p_op.keywords['stride'],
                                              padding=p_op.keywords['padding'],
                                              dilation=1)

            partials[idx].keywords['in_shape'] = in_shape
            partials[idx].keywords['out_shape'] = out_shape
            partials[idx].keywords['filter_count'] = in_shape[1]
            partials[idx].keywords['dilation'] = 1

        # validate operation
        partials = list(filter(lambda p: kernel_based_validation(**p.keywords),
                               partials))

        return partials


class GlobalAvgPool2d(AbstractOperation):

    OPERATION_TYPE = OperationType.REDUCTION_OP

    def __init__(self, in_shape, out_shape, **kwargs):
        super(GlobalAvgPool2d, self).__init__(in_shape, out_shape, **kwargs)

    def forward(self, x):
        """
        Perform a forward pass through the operation

        Args:
            x (:class:`torch.Tensor`): the operation's input data

        Returns:
            :class:`torch.Tensor`: the operation's output data
        """

        return torch.mean(x, dim=(2, 3), keepdim=True)


    @property
    def flops(self):
        """
        Calculates the FLOPs used for this operation

        Returns:
            :obj:`float`: the operation's FLOPs
        """

        # we use the input shape below instead of the output shape since this
        # is not a regular sliding window operation (padding-inference is not
        # required). We add +1 to account for the single div. FLOP
        return calculate_pool_flops(out_shape=self.in_shape,
                                    flops_per_element=1) + 1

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
        partials = deepcopy(GlobalAvgPool2d.get_all_partials())

        for idx, p_op in enumerate(partials):
            out_shape = (*in_shape[:2], 1, 1)

            partials[idx].keywords['in_shape'] = in_shape
            partials[idx].keywords['out_shape'] = out_shape

        return partials


class TransformChannels(AbstractOperation):
    """
    1x1 Conv used to transform the channel dimension
    """

    OPERATION_TYPE = OperationType.REDUCTION_OP
    HYPERPARAMS = {
        'filter_count': [8, 16, 32, 64]
    }

    def __init__(self, in_shape, out_shape, filter_count, **kwargs):
        super(TransformChannels, self).__init__(in_shape, out_shape,
                                                **kwargs)

        self.filter_count = filter_count
        self.conv = nn.Conv2d(in_shape[1],
                              filter_count,
                              1,
                              stride=1,
                              padding=0)

    def forward(self, x):
        """
        Perform a forward pass through the operation

        Args:
            x (:class:`torch.Tensor`): the operation's input data

        Returns:
            :class:`torch.Tensor`: the operation's output data
        """

        return self.conv(x)


    @property
    def flops(self):
        """
        Calculates the FLOPs used for this operation

        Returns:
            :obj:`float`: the operation's FLOPs
        """

        # this is a 1x1 convolution operation
        return calculate_conv_flops(in_shape=self.in_shape,
                                    out_shape=self.out_shape,
                                    kernel_size=1)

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
        partials = deepcopy(TransformChannels.get_all_partials())

        for idx, p_op in enumerate(partials):
            fc = p_op.keywords['filter_count']
            out_shape = kernel_based_outshape(in_shape=in_shape,
                                              kernel_size=1,
                                              filter_count=fc,
                                              stride=1,
                                              padding=0,
                                              dilation=1)

            partials[idx].keywords['in_shape'] = in_shape
            partials[idx].keywords['out_shape'] = out_shape
            partials[idx].keywords['kernel_size'] = 1
            partials[idx].keywords['stride'] = 1
            partials[idx].keywords['dilation'] = 1
            partials[idx].keywords['padding'] = 0

        # validate operation
        partials = list(filter(lambda p: kernel_based_validation(**p.keywords),
                               partials))

        return partials


class ReduceResolution(AbstractOperation):

    OPERATION_TYPE = OperationType.REDUCTION_OP
    HYPERPARAMS = {
        'scale_factor': [2, 3]
    }

    def __init__(self, in_shape, out_shape, scale_factor, **kwargs):
        super(ReduceResolution, self).__init__(in_shape, out_shape,
                                               **kwargs)

        self.scale_factor = scale_factor

    def forward(self, x):
        """
        Perform a forward pass through the operation

        Args:
            x (:class:`torch.Tensor`): the operation's input data

        Returns:
            :class:`torch.Tensor`: the operation's output data
        """

        return nn.functional.interpolate(x, scale_factor=1 / self.scale_factor,
                                         mode='bilinear', align_corners=False)

    @property
    def flops(self):
        """
        Calculates the FLOPs used for this operation

        Returns:
            :obj:`float`: the operation's FLOPs
        """

        # as per torchprofile's implementation for bilinear interpolation
        # the flops_per_element is ~= 4
        return calculate_pool_flops(out_shape=self.in_shape,
                                    flops_per_element=4)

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
        partials = deepcopy(ReduceResolution.get_all_partials())

        for idx, p_op in enumerate(partials):

            out_shape = (
                in_shape[0],
                in_shape[1],
                in_shape[2] // p_op.keywords['scale_factor'],
                in_shape[3] // p_op.keywords['scale_factor']
            )
            partials[idx].keywords['in_shape'] = in_shape
            partials[idx].keywords['out_shape'] = out_shape

        # the input could be too small to be reduced any further
        partials = list(filter(lambda p: min(p.keywords['out_shape'][2:]) > 0,
                               partials))

        return partials


class StridedConv2d(AbstractOperation):

    OPERATION_TYPE = OperationType.REDUCTION_OP
    HYPERPARAMS = {
        'filter_count': [8, 16, 32, 64, 128],
        'kernel_size': [1, 3, 5, 7, 9],
        'stride': [2, 3]
    }

    def __init__(self, in_shape, out_shape, filter_count, kernel_size,
                 stride, **kwargs):
        super(StridedConv2d, self).__init__(in_shape, out_shape, **kwargs)

        self.kernel_size = kernel_size
        self.filter_count = filter_count
        self.stride = stride
        self.conv = nn.Conv2d(in_shape[1],
                              filter_count,
                              kernel_size,
                              stride=stride,
                              padding=0)

    def forward(self, x):
        """
        Perform a forward pass through the operation

        Args:
            x (:class:`torch.Tensor`): the operation's input data

        Returns:
            :class:`torch.Tensor`: the operation's output data
        """

        return self.conv(x)

    @property
    def flops(self):
        """
        Calculates the FLOPs used for this operation

        Returns:
            :obj:`float`: the operation's FLOPs
        """

        return calculate_conv_flops(in_shape=self.in_shape,
                                    out_shape=self.out_shape,
                                    kernel_size=self.kernel_size)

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
        partials = deepcopy(StridedConv2d.get_all_partials())

        for idx, p_op in enumerate(partials):
            k_size = p_op.keywords['kernel_size']
            fc = p_op.keywords['filter_count']
            out_shape = kernel_based_outshape(in_shape=in_shape,
                                              kernel_size=k_size,
                                              filter_count=fc,
                                              stride=p_op.keywords['stride'],
                                              padding=0,
                                              dilation=1)

            partials[idx].keywords['in_shape'] = in_shape
            partials[idx].keywords['out_shape'] = out_shape
            partials[idx].keywords['dilation'] = 1
            partials[idx].keywords['padding'] = 0

        # validate operation
        partials = list(filter(lambda p: kernel_based_validation(**p.keywords),
                               partials))

        return partials


class StridedSepConv(AbstractOperation):

    OPERATION_TYPE = OperationType.REDUCTION_OP
    HYPERPARAMS = {
        'filter_count': [8, 16, 32, 64, 128],
        'kernel_size': [1, 3, 5, 7, 9],
        'stride': [2, 3]
    }

    def __init__(self, in_shape, out_shape, filter_count, kernel_size,
                 stride, **kwargs):
        super(StridedSepConv, self).__init__(in_shape, out_shape, **kwargs)

        self.kernel_size = kernel_size
        self.filter_count = filter_count
        self.stride = stride
        self.depthwise = nn.Conv2d(in_shape[1],
                                   in_shape[1],
                                   kernel_size,
                                   stride=stride,
                                   padding=0,
                                   groups=in_shape[1])
        self.pointwise = nn.Conv2d(in_shape[1], filter_count, 1)

    def forward(self, x):
        """
        Perform a forward pass through the operation

        Args:
            x (:class:`torch.Tensor`): the operation's input data

        Returns:
            :class:`torch.Tensor`: the operation's output data
        """

        out = self.depthwise(x)
        out = self.pointwise(out)
        return out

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
                                    separable=True)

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
        partials = deepcopy(StridedSepConv.get_all_partials())

        for idx, p_op in enumerate(partials):
            k_size = p_op.keywords['kernel_size']
            fc = p_op.keywords['filter_count']
            out_shape = kernel_based_outshape(in_shape=in_shape,
                                              kernel_size=k_size,
                                              filter_count=fc,
                                              stride=p_op.keywords['stride'],
                                              padding=0,
                                              dilation=1)

            partials[idx].keywords['in_shape'] = in_shape
            partials[idx].keywords['out_shape'] = out_shape
            partials[idx].keywords['dilation'] = 1
            partials[idx].keywords['padding'] = 0

        # validate operation
        partials = list(filter(lambda p: kernel_based_validation(**p.keywords),
                               partials))

        return partials


