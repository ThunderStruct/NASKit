from enum import Enum
from enum import auto


class Hook(Enum):
    """
    The points of the NAS pipeline that can be hooked into.

    The hooks marked with a `*` are *policies*; the pipeline acts on whatever
    they return. The rest are *events*; they are only there to observe, so
    their return values are ignored::

        1. SAMPLE an architecture
            |-- OPERATION_WEIGHTS *     how likely is each operation?
            |-- SELECTOR *              which of the valid choices is picked?
        2. COMPILE it into a candidate
            |-- CANDIDATE_FILTER *      is it worth evaluating?
            |-- POST_SAMPLE
        3. EVALUATE the candidate
            |-- TRAINING_BUDGET *       how many epochs does it get?
            |-- POST_EPOCH              (evaluators that train only)
            |-- EARLY_STOP *            (evaluators that train only)
            |-- POST_CANDIDATE
        4. Feed the results back to the optimizer and REPEAT
            |-- POST_SEARCH             (once, when the search is over)

    The hook functions take the following arguments:

        - OPERATION_WEIGHTS: same as the functions given to \
        :func:`~BaseSearchSpace.register_operation_weight_hook`
        - SELECTOR: `(choice_id, choices, weights, context)`; returns one of \
        the given `choices`
        - CANDIDATE_FILTER: `(model, task)`; returns `False` to reject the \
        candidate prior to its evaluation
        - POST_SAMPLE: `(model, task)`
        - TRAINING_BUDGET: `(model, task, epochs)`; returns the number of \
        epochs to train the candidate for
        - POST_EPOCH: `(model, task, metrics, epoch)`
        - EARLY_STOP: `(model, task, metrics, epoch)`; returns `True` to stop \
        training the candidate
        - POST_CANDIDATE: `(model, task)`
        - POST_SEARCH: `(optimizer, task)`
    """

    # Policies
    OPERATION_WEIGHTS       = auto()
    SELECTOR                = auto()
    CANDIDATE_FILTER        = auto()
    TRAINING_BUDGET         = auto()
    EARLY_STOP              = auto()

    # Events
    POST_SAMPLE             = auto()
    POST_EPOCH              = auto()
    POST_CANDIDATE          = auto()
    POST_SEARCH             = auto()



class PipelineHooks:
    """
    The registered hooks of a NAS pipeline (see :class:`~Hook` for the full
    list of what could be hooked into, and when each hook is called).

    This is owned by :class:`~NASController`, which shares it with the search
    space and the evaluator, as some of the hooks fall within their steps.
    """

    def __init__(self):
        self._hooks = {point: [] for point in Hook}


    def register(self, point, hook_id, hook_func):
        """
        Registers a new hook. Hooks of the same point are called in the order
        they were registered.

        Args:
            point (:class:`~Hook`): the point of the pipeline to hook into
            hook_id (:obj:`hashable`): a hashable ID for the hook (can be \
            used to :func:`~remove`)
            hook_func (:obj:`callable`): the hook function
        """
        assert isinstance(point, Hook), (
            f'`point` must be of type `Hook`. Type {type(point)} was given '
            'instead.'
        )
        assert callable(hook_func), 'The given hook function is not callable'
        assert not any(h[0] == hook_id for h in self._hooks[point]), (
            'The given hook ID is already in use'
        )
        # selectors make the final decision, so they cannot be stacked
        assert point != Hook.SELECTOR or not self._hooks[point], (
            'Only one selector can be registered at a time'
        )

        self._hooks[point].append((hook_id, hook_func))


    def remove(self, point, hook_id):
        """
        Removes a previously registered hook.

        Args:
            point (:class:`~Hook`): the point the hook was registered to
            hook_id (:obj:`hashable`): the ID of the hook to be removed
        """
        self._hooks[point] = [h for h in self._hooks[point] if h[0] != hook_id]


    def get(self, point):
        """
        Gets the hooks that are registered to the given point.

        Returns:
            :obj:`list`: list of (`hook_id`, `hook_func`) tuples
        """
        return list(self._hooks[point])


    def fire(self, point, *args):
        """
        Calls all the hooks that are registered to the given point.

        Returns:
            :obj:`list`: the hooks' return values, in order
        """
        return [hook_func(*args) for _, hook_func in self._hooks[point]]


