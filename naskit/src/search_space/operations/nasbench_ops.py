from copy import deepcopy
from .composite_ops import ConvBnReLUBlock
from .reduction_ops import MaxPool2d
from ...utilities.functional.module_utils import kernel_based_outshape
from ...utilities.functional.module_utils import kernel_based_validation
from ...utilities.functional.flops_estimation import calculate_pool_flops
from ...utilities.partial_wrapper import PartialWrapper


class NASBenchConv1x1(ConvBnReLUBlock):
    """
    Fixed 1x1 Conv-BN-ReLU block for NASBench search spaces.
    """

    HYPERPARAMS = {
        'filter_count': [8, 16, 32, 64, 128]
    }

    @staticmethod
    def get_partials(in_shape):
        partials = deepcopy(NASBenchConv1x1.get_all_partials())

        for idx, p_op in enumerate(partials):
            fc = p_op.keywords['filter_count']
            out_shape = kernel_based_outshape(in_shape=in_shape,
                                              kernel_size=1,
                                              filter_count=fc,
                                              stride=1,
                                              padding='same',
                                              dilation=1)

            partials[idx].keywords['in_shape'] = in_shape
            partials[idx].keywords['out_shape'] = out_shape
            partials[idx].keywords['kernel_size'] = 1
            partials[idx].keywords['stride'] = 1
            partials[idx].keywords['dilation'] = 1
            partials[idx].keywords['padding'] = 'same'

        partials = list(filter(lambda p: kernel_based_validation(**p.keywords),
                               partials))

        return partials


class NASBenchConv3x3(ConvBnReLUBlock):
    """
    Fixed 3x3 Conv-BN-ReLU block for NASBench search spaces.
    """

    HYPERPARAMS = {
        'filter_count': [8, 16, 32, 64, 128]
    }

    @staticmethod
    def get_partials(in_shape):
        partials = deepcopy(NASBenchConv3x3.get_all_partials())

        for idx, p_op in enumerate(partials):
            fc = p_op.keywords['filter_count']
            out_shape = kernel_based_outshape(in_shape=in_shape,
                                              kernel_size=3,
                                              filter_count=fc,
                                              stride=1,
                                              padding='same',
                                              dilation=1)

            partials[idx].keywords['in_shape'] = in_shape
            partials[idx].keywords['out_shape'] = out_shape
            partials[idx].keywords['kernel_size'] = 3
            partials[idx].keywords['stride'] = 1
            partials[idx].keywords['dilation'] = 1
            partials[idx].keywords['padding'] = 'same'

        partials = list(filter(lambda p: kernel_based_validation(**p.keywords),
                               partials))

        return partials


class NASBenchMaxPool3x3(MaxPool2d):
    """
    Fixed 3x3 MaxPool for NASBench search spaces.
    """

    HYPERPARAMS = {}

    @staticmethod
    def get_partials(in_shape):
        out_shape = kernel_based_outshape(in_shape=in_shape,
                                          kernel_size=3,
                                          filter_count=in_shape[1],
                                          stride=1,
                                          padding=1,
                                          dilation=1)

        return [PartialWrapper(NASBenchMaxPool3x3,
                               in_shape=in_shape,
                               out_shape=out_shape,
                               kernel_size=3,
                               stride=1,
                               padding=1,
                               dilation=1,
                               filter_count=in_shape[1])]

    @property
    def flops(self):
        return calculate_pool_flops(out_shape=self.out_shape,
                                    flops_per_element=1)
