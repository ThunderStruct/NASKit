from copy import deepcopy
from .base_operation import OperationType
from ...utilities.functional.module_utils import kernel_based_outshape
from .searchable_operation import AbstractOperation
from ...utilities.functional.module_utils import kernel_based_validation
from ...utilities.functional.flops_estimation import calculate_conv_flops
import torch.nn as nn


#=================================================================
# FEATURE-EXTRACTION OPS
#=================================================================


class Conv2d(AbstractOperation):

    OPERATION_TYPE = OperationType.SPATIAL_OP
    HYPERPARAMS = {
        'filter_count': [8, 16, 32, 64, 128],
        'kernel_size': [1, 3, 5, 7, 9, 11]
    }

    def __init__(self, in_shape, out_shape, filter_count,
                 kernel_size, **kwargs):
        super(Conv2d, self).__init__(in_shape, out_shape, **kwargs)

        self.kernel_size = kernel_size
        self.filter_count = filter_count
        self.padding = (kernel_size - 1) // 2   # zero-padded to maintain input
                                                # resolution
        self.conv = nn.Conv2d(in_shape[1],
                              filter_count,
                              kernel_size,
                              stride=1,
                              padding=self.padding)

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
        partials = deepcopy(Conv2d.get_all_partials())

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


class SepConv2d(AbstractOperation):

    OPERATION_TYPE = OperationType.SPATIAL_OP
    HYPERPARAMS = {
        'filter_count': [8, 16, 32, 64, 128],
        'kernel_size': [1, 3, 5, 7, 9, 11]
    }

    def __init__(self, in_shape, out_shape, filter_count, kernel_size,
                 **kwargs):
        super(SepConv2d, self).__init__(in_shape, out_shape, **kwargs)

        self.kernel_size = kernel_size
        self.filter_count = filter_count
        self.padding = (kernel_size - 1) // 2   # zero-padded to maintain input
                                                # resolution
        self.depthwise = nn.Conv2d(in_shape[1],
                                   in_shape[1],
                                   kernel_size,
                                   stride=1,
                                   padding=self.padding,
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

        x = self.depthwise(x)
        x = self.pointwise(x)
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
                                    separable=True)

    @staticmethod
    def get_partials(in_shape):
        """
        Gets partial functions with all valid hyperparameter combinations
        given the input shape.

        Uses lazy initialization over
        :func:`~BaseOperation.get_all_partials` for faster performance (the
        cache uses minimal memory as these are uninitialized partials)

        Args:
            in_shape (:class:`torch.Tensor`) the 4-dim shape of the input \
            feature map (NxCxHxW)
        Returns:
            list: a list of partial functions with initialized valid \
            hyperparameters
        """
        # deepcopy the memoized partials list
        partials = deepcopy(SepConv2d.get_all_partials())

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


class DilatedConv2d(AbstractOperation):

    OPERATION_TYPE = OperationType.SPATIAL_OP
    HYPERPARAMS = {
        'filter_count': [8, 16, 32, 64, 128],
        'kernel_size': [1, 3, 5, 7, 9, 11],
        'dilation': [2, 3]
    }

    def __init__(self, in_shape, out_shape, filter_count, kernel_size,
                 dilation, **kwargs):
        super(DilatedConv2d, self).__init__(in_shape, out_shape, **kwargs)

        self.kernel_size = kernel_size
        self.filter_count = filter_count
        # zero-padded to maintain input resolution (dilated kernels are larger,
        # hence need more padding)
        self.padding = dilation * (kernel_size - 1) // 2
        self.dilation = dilation
        self.conv = nn.Conv2d(in_shape[1],
                              filter_count,
                              kernel_size,
                              stride=1,
                              padding=self.padding,
                              dilation=dilation)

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
        partials = deepcopy(DilatedConv2d.get_all_partials())

        for idx, p_op in enumerate(partials):
            k_size = p_op.keywords['kernel_size']
            fc = p_op.keywords['filter_count']
            dilation = p_op.keywords['dilation']
            out_shape = kernel_based_outshape(in_shape=in_shape,
                                              kernel_size=k_size,
                                              filter_count=fc,
                                              stride=1,
                                              padding='same',
                                              dilation=dilation)

            partials[idx].keywords['in_shape'] = in_shape
            partials[idx].keywords['out_shape'] = out_shape
            partials[idx].keywords['stride'] = 1
            partials[idx].keywords['padding'] = 'same'

        # validate operation
        partials = list(filter(lambda p: kernel_based_validation(**p.keywords),
                               partials))

        return partials


class Identity(AbstractOperation):

    OPERATION_TYPE = OperationType.SPATIAL_OP

    def __init__(self, in_shape, out_shape, **kwargs):
        super(Identity, self).__init__(in_shape, out_shape, **kwargs)

    def forward(self, x):
        """
        Perform a forward pass through the operation

        Args:
            x (:class:`torch.Tensor`): the operation's input data

        Returns:
            :class:`torch.Tensor`: the operation's output data
        """

        return x

    @property
    def flops(self):
        """
        Calculates the FLOPs used for this operation

        Returns:
            :obj:`float`: the operation's FLOPs
        """

        return 0.0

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
        partials = deepcopy(Identity.get_all_partials())

        for idx, p_op in enumerate(partials):
            partials[idx].keywords['in_shape'] = in_shape
            partials[idx].keywords['out_shape'] = in_shape

        return partials

