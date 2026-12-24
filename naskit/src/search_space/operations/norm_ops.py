from copy import deepcopy
from .base_operation import OperationType
from .searchable_operation import AbstractOperation
import torch.nn as nn
from ...utilities.functional.flops_estimation import calculate_norm_flops

#=================================================================
# NORMALIZATION OPS
#=================================================================


class BatchNormalization(AbstractOperation):

    OPERATION_TYPE = OperationType.NORMALIZATION_OP

    def __init__(self, in_shape, out_shape, **kwargs):
        super(BatchNormalization, self).__init__(in_shape,
                                                 out_shape, **kwargs)

        self.batch_norm = nn.BatchNorm2d(in_shape[1])  # channel-wise batch norm

    def forward(self, x):
        """
        Perform a forward pass through the operation

        Args:
            x (:class:`torch.Tensor`): the operation's input data

        Returns:
            :class:`torch.Tensor`: the operation's output data
        """

        return self.batch_norm(x)

    @property
    def flops(self):
        """
        Calculates the FLOPs used for this operation

        Returns:
            :obj:`float`: the operation's FLOPs
        """

        return calculate_norm_flops(in_shape=self.in_shape)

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
        partials = deepcopy(BatchNormalization.get_all_partials())

        for idx, p_op in enumerate(partials):
            partials[idx].keywords['in_shape'] = in_shape
            partials[idx].keywords['out_shape'] = in_shape

        return partials


class LayerNormalization(AbstractOperation):

    OPERATION_TYPE = OperationType.NORMALIZATION_OP

    def __init__(self, in_shape, out_shape, **kwargs):
        super(LayerNormalization, self).__init__(in_shape,
                                                 out_shape, **kwargs)

        self.layer_norm = nn.LayerNorm(in_shape[1:])

    def forward(self, x):
        """
        Perform a forward pass through the operation

        Args:
            x (:class:`torch.Tensor`): the operation's input data

        Returns:
            :class:`torch.Tensor`: the operation's output data
        """

        return self.layer_norm(x)

    @property
    def flops(self):
        """
        Calculates the FLOPs used for this operation

        Returns:
            :obj:`float`: the operation's FLOPs
        """

        return calculate_norm_flops(in_shape=self.in_shape)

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
        partials = deepcopy(LayerNormalization.get_all_partials())

        for idx, p_op in enumerate(partials):
            partials[idx].keywords['in_shape'] = in_shape
            partials[idx].keywords['out_shape'] = in_shape

        return partials


class GroupNormalization(AbstractOperation):

    OPERATION_TYPE = OperationType.NORMALIZATION_OP
    HYPERPARAMS = {
        'num_groups': [1, 4, 8, 16]
    }

    def __init__(self, in_shape, out_shape, num_groups, **kwargs):
        super(GroupNormalization, self).__init__(in_shape, out_shape,
                                                 **kwargs)

        self.num_groups = num_groups
        self.group_norm = nn.GroupNorm(num_groups, in_shape[1])

    def forward(self, x):
        """
        Perform a forward pass through the operation

        Args:
            x (:class:`torch.Tensor`): the operation's input data

        Returns:
            :class:`torch.Tensor`: the operation's output data
        """

        return self.group_norm(x)

    @property
    def flops(self):
        """
        Calculates the FLOPs used for this operation

        Returns:
            :obj:`float`: the operation's FLOPs
        """

        return calculate_norm_flops(in_shape=self.in_shape)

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
        partials = deepcopy(GroupNormalization.get_all_partials())

        for idx, p_op in enumerate(partials):
            partials[idx].keywords['in_shape'] = in_shape
            partials[idx].keywords['out_shape'] = in_shape

        # validate operation (in_shape[1] must be divisible by num_groups)
        partials = list(filter(lambda p: in_shape[1] % \
                               p.keywords['num_groups'] == 0, partials))


        return partials



class InstanceNormalization(AbstractOperation):

    OPERATION_TYPE = OperationType.NORMALIZATION_OP

    def __init__(self, in_shape, out_shape, **kwargs):
        super(InstanceNormalization, self).__init__(in_shape,
                                                    out_shape, **kwargs)

        self.instance_norm = nn.InstanceNorm2d(in_shape[1])

    def forward(self, x):
        """
        Perform a forward pass through the operation

        Args:
            x (:class:`torch.Tensor`): the operation's input data

        Returns:
            :class:`torch.Tensor`: the operation's output data
        """

        return self.instance_norm(x)

    @property
    def flops(self):
        """
        Calculates the FLOPs used for this operation

        Returns:
            :obj:`float`: the operation's FLOPs
        """

        return calculate_norm_flops(in_shape=self.in_shape)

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
        if in_shape[2] * in_shape[3] == 1:
            # each channel is normalized across its spatial elements, so there
            # has to be more than 1 (PyTorch raises an exception otherwise)
            return []

        partials = deepcopy(InstanceNormalization.get_all_partials())

        for idx, p_op in enumerate(partials):
            partials[idx].keywords['in_shape'] = in_shape
            partials[idx].keywords['out_shape'] = in_shape

        return partials


class Dropout(AbstractOperation):
    OPERATION_TYPE = OperationType.NORMALIZATION_OP
    HYPERPARAMS = {
        'p': [0.25, 0.5]
    }

    def __init__(self, in_shape, out_shape, p, **kwargs):
        super(Dropout, self).__init__(in_shape, out_shape, **kwargs)

        self.p = p
        self.dropout = nn.Dropout(p)

    def forward(self, x):
        """
        Perform a forward pass through the operation

        Args:
            x (:class:`torch.Tensor`): the operation's input data

        Returns:
            :class:`torch.Tensor`: the operation's output data
        """

        # if self.training:
        #     mask = torch.bernoulli(torch.full(x.size(), 1 - self.p))
        #     x = x * mask / (1 - self.p)

        return self.dropout(x)

    @property
    def flops(self):
        """
        Calculates the FLOPs used for this operation

        Returns:
            :obj:`float`: the operation's FLOPs
        """

        # dropout is typically negligible when calculating FLOPS (according to
        # torchprofile implementation)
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
        partials = deepcopy(Dropout.get_all_partials())

        for idx, p_op in enumerate(partials):
            partials[idx].keywords['in_shape'] = in_shape
            partials[idx].keywords['out_shape'] = in_shape

        return partials


