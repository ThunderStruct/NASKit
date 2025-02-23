from copy import deepcopy
from .base_operation import OperationType
import torch.nn.functional as F
from .searchable_operation import AbstractOperation
import torch.nn as nn
import torch

#=================================================================
# ACTIVATION OPS
#=================================================================


class ReLU(AbstractOperation):

    OPERATION_TYPE = OperationType.ACTIVATION_OP

    def __init__(self, in_shape, out_shape, **kwargs):
        super(ReLU, self).__init__(in_shape, out_shape, **kwargs)

    def forward(self, x):
        """
        Perform a forward pass through the operation

        Args:
            x (:class:`torch.Tensor`): the operation's input data

        Returns:
            :class:`torch.Tensor`: the operation's output data
        """

        return nn.functional.relu(x)

    @property
    def flops(self):
        """
        Calculates the FLOPs used for this operation

        Returns:
            :obj:`float`: the operation's FLOPs
        """
        # activation functions are typically negligible when calculating FLOPS
        # (according to torchprofile implementation)
        return 0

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
        partials = deepcopy(ReLU.get_all_partials())

        for idx, p_op in enumerate(partials):
            partials[idx].keywords['in_shape'] = in_shape
            partials[idx].keywords['out_shape'] = in_shape

        return partials


class Swish(AbstractOperation):

    OPERATION_TYPE = OperationType.ACTIVATION_OP

    def __init__(self, in_shape, out_shape, **kwargs):
        super(Swish, self).__init__(in_shape, out_shape, **kwargs)

    def forward(self, x):
        """
        Perform a forward pass through the operation

        Args:
            x (:class:`torch.Tensor`): the operation's input data

        Returns:
            :class:`torch.Tensor`: the operation's output data
        """

        return x * torch.sigmoid(x)

    @property
    def flops(self):
        """
        Calculates the FLOPs used for this operation

        Returns:
            :obj:`float`: the operation's FLOPs
        """
        # activation functions are typically negligible when calculating FLOPS
        # (according to torchprofile implementation)
        return 0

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
        partials = deepcopy(Swish.get_all_partials())

        for idx, p_op in enumerate(partials):
            partials[idx].keywords['in_shape'] = in_shape
            partials[idx].keywords['out_shape'] = in_shape

        return partials


class HSwish(AbstractOperation):

    OPERATION_TYPE = OperationType.ACTIVATION_OP

    def __init__(self, in_shape, out_shape, **kwargs):
        super(HSwish, self).__init__(in_shape, out_shape, **kwargs)

    def forward(self, x):
        """
        Perform a forward pass through the operation

        Args:
            x (:class:`torch.Tensor`): the operation's input data

        Returns:
            :class:`torch.Tensor`: the operation's output data
        """

        return x * F.relu6(x + 3) / 6

    @property
    def flops(self):
        """
        Calculates the FLOPs used for this operation

        Returns:
            :obj:`float`: the operation's FLOPs
        """
        # activation functions are typically negligible when calculating FLOPS
        # (according to torchprofile implementation)
        return 0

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
        partials = deepcopy(HSwish.get_all_partials())

        for idx, p_op in enumerate(partials):
            partials[idx].keywords['in_shape'] = in_shape
            partials[idx].keywords['out_shape'] = in_shape

        return partials


class LeakyReLU(AbstractOperation):

    OPERATION_TYPE = OperationType.ACTIVATION_OP
    # inplace updates seem to be bugged
    # (https://github.com/pytorch/pytorch/issues/104943)
    # HYPERPARAMS = {
    #     'learnable': [True, False]
    # }

    def __init__(self, in_shape, out_shape, learnable=False,
                 negative_slope=0.01, **kwargs):
        super(LeakyReLU, self).__init__(in_shape, out_shape, **kwargs)

        self.learnable = learnable
        self.leaky_relu = nn.LeakyReLU(negative_slope=negative_slope)
                                       #, inplace=learnable)

    def forward(self, x):
        """
        Perform a forward pass through the operation

        Args:
            x (:class:`torch.Tensor`): the operation's input data

        Returns:
            :class:`torch.Tensor`: the operation's output data
        """

        return self.leaky_relu(x)

    @property
    def flops(self):
        """
        Calculates the FLOPs used for this operation

        Returns:
            :obj:`float`: the operation's FLOPs
        """
        # activation functions are typically negligible when calculating FLOPS
        # (according to torchprofile implementation)
        return 0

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
        partials = deepcopy(LeakyReLU.get_all_partials())

        for idx, p_op in enumerate(partials):
            partials[idx].keywords['in_shape'] = in_shape
            partials[idx].keywords['out_shape'] = in_shape

        return partials


# class ParametricReLU(AbstractOperation):
#     def __init__(self, num_parameters=1, **kwargs):
#         super(ParametricReLU, self).__init__()
#         self.prelu = nn.PReLU(num_parameters=num_parameters)

#     def forward(self, x):
#         return self.prelu(x)


