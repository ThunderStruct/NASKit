import abc
import numpy as np
from ...utilities.metadata.search_space_metadata import SearchSpaceMetadata
from ...utilities.ordered_set import OrderedSet
from ...utilities.partial_wrapper import PartialWrapper
from ...utilities.hooks import Hook, PipelineHooks
from ..operations.base_operation import BaseOperation
from ...utilities.functional.search_space_utils import \
    uniform_operation_weights
from ...utilities.metadata.operational_metadata import OperationMetadata
class BaseSearchSpace(abc.ABC):

    def __init__(self,
                 num_vertices,
                 operations,
                 encoding=None,
                 embed_operations_in_metadata=False):
        """
        """
        assert num_vertices > 2, (
            'The given number of vertices is not sufficient'
        )
        assert not encoding or encoding in [
            'single-branch', 'graph', 'cell', 'hierarchical'
        ], (
            'Invalid encoding type'
        )

        self.num_vertices = num_vertices
        self.encoding = encoding
        self.embed_operations_in_metadata = embed_operations_in_metadata

        self._operation_weight_hooks = []

        # pipeline-level hooks; replaced by the controller's on every run
        self.hooks = PipelineHooks()

        # ordered, so that seeded sampling is reproducible across processes
        self.operations = OrderedSet()

        for op in operations:
            if isinstance(op, PartialWrapper) or issubclass(op, BaseOperation):
                self.operations.add(op)
            else:
                raise ValueError(f'Invalid operation type {type(op)}. ' +
                                 'Allowed types are `BaseOperation` ' +
                                 'subclasses or `PartialWrapper` ' +
                                 'encapsulating an `BaseOperation`')

        # default op sampling hook (uniform)
        self.register_operation_weight_hook(
            hook_id=0,
            hook_func=uniform_operation_weights
        )

        ## [deprecated] - Normalization occurs during the operation assignment
        ## as the chosen partials will likely be a subset of all partials

        # if len(self.operation_weights) != len(self.operations):
        #     raise ValueError('The provided operation weights are not of ' +
        #                      'the same length as the provided operations')

        # if not math.isclose(sum(self.operation_weights.values()), 1.0):
        #     # float comparison, sum of probs is not 1.0
        #     total = sum(self.operation_weights.values())

        #     # edge case where sum is 0; avoid division by 0
        #     if total != 0:
        #         # normalize weights
        #         self.operation_weights = {key: value / total \
        #                                   for key, value \
        #                                   in self.operation_weights.items()}
        #     else:
        #         # will default to uniform probability
        #         self.operation_weights = None

    def register_operation_weight_hook(self, hook_id, hook_func):
        """
        Registers a new operation-sampling weight calculation hook. Each hook
        function feeds the next (as a stack; in the order they were
        registered).

        Hook functions take the following arguments:

            weights (:obj:`dict`): the valid operations' partials mapped to \
            their weights, as calculated by the previous hooks
            topological_order (:obj:`int`): node's depth in the graph. Could \
            be used to add weight for certain operations in deeper sections \
            of the architecture
            max_depth (:obj:`int`): max depth of the given graph
            prev_ops (:obj:`list`): list of the current node's direct \
            predecessor(s)
            all_sampled_ops (:obj:`list`): tuples of all operations sampled \
            so far and their depths
            in_shape (:obj:`tuple`): the expected input shape to this node

        and return a dict of the same partials mapped to their new weights.

        These hooks belong to the search space, and so they apply wherever it
        is used. To only affect a specific pipeline, use
        :func:`~NASController.register_hook` with `Hook.OPERATION_WEIGHTS`
        instead (called after the ones registered here).

        Args:
            hook_id (:obj:`hashable`): a hashable ID for the hook (can be \
            used \
            to :func:`~remove_operation_weight_hook`)
            hook_func (:obj:`callable`): the hook function
        """
        assert not any(h[0] == hook_id \
                       for h in self._operation_weight_hooks), (
                           'The given hook ID is already in use'
                           )

        self._operation_weight_hooks.append((hook_id, hook_func))

    def remove_operation_weight_hook(self, hook_id):
        """
        Removes a previously registered operation-sampling hook function.

        Args:
            hook_id (:obj:`hashable`): a hashable ID for the hook to be removed
        """
        for i, (h_id, hook_func) in enumerate(self._operation_weight_hooks):
            if h_id == hook_id:
                self._operation_weight_hooks.pop(i)
                return

    @property
    def operation_weight_hooks(self):
        """
        All the applicable weight hooks, in the order they should be called
        (the search space's own hooks, then the pipeline's)
        """
        return self._operation_weight_hooks + \
            self.hooks.get(Hook.OPERATION_WEIGHTS)

    def _resolve_selector(self, selector):
        """
        Defaults to the pipeline's selector if none is given. An optimizer that
        passes its own selector (e.g. a learned policy) takes precedence.
        """
        if selector is not None:
            return selector

        for _, hook_func in self.hooks.get(Hook.SELECTOR):
            return hook_func

        return None

    def _select_choice(self, choice_id, choices, weights=None,
                       context=None, selector=None):
        """
        Select one of the valid local choices exposed by the search space.

        When no selector is supplied, the existing weighted-random behavior
        is used. Optimizers may supply a selector to guide this terminal
        decision without constructing or modifying architectures themselves.
        """
        selector = self._resolve_selector(selector)

        choices = list(choices)
        if len(choices) == 0:
            raise ValueError('Cannot select from an empty set of choices')

        if weights is None:
            weights = [1.0 for _ in choices]
        elif isinstance(weights, dict):
            weights = [weights[choice] for choice in choices]
        else:
            weights = list(weights)

        if len(weights) != len(choices):
            raise ValueError('Choices and weights must have the same length')

        valid_choices = []
        valid_weights = []
        for choice, weight in zip(choices, weights):
            if not np.isfinite(weight) or weight < 0:
                raise ValueError(
                    'Choice weights must be finite and non-negative'
                )
            if weight > 0:
                valid_choices.append(choice)
                valid_weights.append(weight)

        weights_sum = sum(valid_weights)
        if weights_sum == 0:
            raise ValueError('At least one choice must have a positive weight')

        valid_weights = [weight / weights_sum for weight in valid_weights]

        if selector is None:
            choice_idx = np.random.choice(len(valid_choices),
                                          p=valid_weights)
            return valid_choices[choice_idx]

        selected = selector(choice_id=choice_id,
                            choices=valid_choices,
                            weights=valid_weights,
                            context=context or {})

        for choice in valid_choices:
            if selected is choice or selected == choice:
                return choice

        raise ValueError('The selector returned an unavailable choice')

    @staticmethod
    def _strip_shapes(partial):
        """
        Leaves only the operation and its hyperparameters. The rest (ID, input
        and output shapes, etc.) depend on where it is in the graph, e.g. the
        pooling operations' `filter_count` is their number of input channels
        """
        return PartialWrapper(partial.func, *partial.args, **{
            key: value for key, value in partial.keywords.items()
            if key in partial.func.HYPERPARAMS
        })

    @staticmethod
    def _partials_match(first, second):
        """
        Whether or not 2 partials are of the same operation and
        hyperparameters, regardless of where they are in the graph
        """
        return BaseSearchSpace._strip_shapes(first) == \
            BaseSearchSpace._strip_shapes(second)

    def _get_valid_partials(self, in_shape):
        """
        Filters the search space's operations (and their hyperparameters) for
        the ones that are valid for the given input shape

        Returns:
            :obj:`list`: list of valid :class:`~PartialWrapper` operations
        """
        valid_partials = []

        for operation in self.operations:
            if isinstance(operation, PartialWrapper):
                operation_partials = operation.func.get_partials(in_shape)
                operation_partials = [
                    partial for partial in operation_partials
                    if partial.intersect_equals(operation)
                ]
            else:
                operation_partials = operation.get_partials(in_shape)

            valid_partials.extend(operation_partials)

        return valid_partials

    def _weigh_operations(self, valid_partials, topological_order, max_depth,
                          prev_ops, all_sampled_ops, in_shape):
        """
        Calculates how likely each of the valid operations is to be sampled by
        going through the weight hooks (see
        :func:`~register_operation_weight_hook` for the arguments)

        Returns:
            :obj:`dict`: the partials mapped to their normalized weights
        """
        # uniform weight of 1.0 as a default
        weights_dict = {op: 1.0 for op in valid_partials}

        for hook_id, weight_hook in self.operation_weight_hooks:
            weights_dict = weight_hook(weights_dict,
                                       topological_order,
                                       max_depth,
                                       prev_ops,
                                       all_sampled_ops,
                                       in_shape)

            # normalize between hook calls to ensure uniformity
            weights_sum = sum(weights_dict.values())
            if weights_sum == 0:
                raise InvalidArchitectureException(
                    code=2,
                    msg='Operation weights cannot all be zero'
                )
            weights_dict = {key: value / weights_sum \
                            for key, value in weights_dict.items()}

        return weights_dict

    def _select_operation(self, choice_id, weights_dict, context,
                          selector=None, parent_partial=None,
                          is_mutated=False):
        """
        Selects one of the valid operations for a node.

        If the node has a parent (i.e. it is inherited through mutation or
        crossover), its operation is kept as long as it is still valid. The
        exception is the node being mutated, which has to be different.
        """
        if parent_partial is not None:
            if is_mutated:
                weights_dict = {
                    partial: weight
                    for partial, weight in weights_dict.items()
                    if not self._partials_match(partial, parent_partial)
                }
            else:
                for partial in weights_dict:
                    if self._partials_match(partial, parent_partial):
                        return partial

        if not weights_dict:
            raise InvalidArchitectureException(
                code=2,
                msg='No alternative operation is available'
            )

        return self._select_choice(choice_id=choice_id,
                                   choices=weights_dict.keys(),
                                   weights=weights_dict,
                                   context=context,
                                   selector=selector)

    @property
    def metadata(self):
        ops_metadata = None
        if self.embed_operations_in_metadata:
            # do not embed op_metadata unless explicitly needed as it bloats
            # the results
            operation_partials = []
            for operation in self.operations:
                if isinstance(operation, PartialWrapper):
                    operation_partials.append(operation)
                else:
                    operation_partials.extend(
                        operation.get_all_partials()
                    )

            ops_metadata = [
                OperationMetadata.init_from_partial(op)
                for op in operation_partials
            ]

        return SearchSpaceMetadata(type=type(self).__name__,
                                   num_vertices=self.num_vertices,
                                   encoding=self.encoding,
                                   operations_metadata=ops_metadata)

    def __str__(self):
        return str(self.metadata)

    def __repr__(self):
        return str(self)

    def __hash__(self):
        return hash(self.metadata)

    def __eq__(self, other):
        if not isinstance(other, self.__class__):
            return False

        # if self.num_vertices != other.num_vertices:
        #     return False

        # if self.encoding != other.encoding:
        #     return False

        # if len(self.operations) != len(other.operations):
        #     return False

        # if self.operations != other.operations:
        #     # set comparison
        #     return False

        # return True

        # chances of collision are minimal
        return self.metadata == other.metadata

    # --------------------------------------------------------------------------
    #   Abstract Methods (implement to conform to this base class)
    # --------------------------------------------------------------------------

    @abc.abstractmethod
    def sample(self, in_shape, out_shape, max_attempts=10,
               initial_op_id=0, selector=None):
        """
        Sample a valid architecture in the search space's native
        representation.

        Args:
            in_shape (:obj:`tuple`): expected task input shape
            out_shape (:obj:`tuple`): expected task output shape
            max_attempts (:obj:`int`, optional): maximum number of attempts \
            to sample a valid architecture
            initial_op_id (:obj:`int`, optional): the starting operation ID \
            assigned by search spaces that identify individual operations

        Returns:
            Search-space-owned architecture specification.
        """
        raise NotImplementedError('Abstract method was not implemented')

    @abc.abstractmethod
    def mutate(self, parent, in_shape, out_shape, max_attempts=10,
               initial_op_id=0, selector=None):
        """
        Sample a valid neighboring architecture from a parent specification.

        The parent uses the same lightweight representation returned by
        :func:`~sample`. Mutation remains search-space-owned so optimizers do
        not need to understand or modify architecture internals.
        """
        raise NotImplementedError('Abstract method was not implemented')

    def crossover(self, parents, in_shape, out_shape, max_attempts=10,
                  initial_op_id=0, selector=None):
        """
        Combine 2 parent specifications into a valid child architecture.

        Same as :func:`~mutate`, this is owned by the search space so that the
        optimizers do not need to understand the architecture's internals. It
        is optional; only needed for optimizers that rely on it (e.g.
        :class:`~GeneticAlgorithms`, unless its `crossover_rate` is 0).

        Args:
            parents (:obj:`tuple`): the 2 parents, in the same representation \
            returned by :func:`~sample`

        Returns:
            Search-space-owned architecture specification.
        """
        raise NotImplementedError(
            f'{type(self).__name__} does not implement crossover'
        )

    def compile(self, architecture, task_metadata):
        """Compile a native architecture specification for evaluation."""
        raise NotImplementedError(
            f'{type(self).__name__} does not implement model compilation'
        )



class InvalidArchitectureException(Exception):
    def __init__(self, code, msg):
        super().__init__(msg)

        self.code = code
