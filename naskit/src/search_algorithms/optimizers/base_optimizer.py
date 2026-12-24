import abc
from ...utilities.logger import Logger
from ...performance_metrics.optimizer_metrics import OptimizerMetrics
from ...search_space.search_spaces.base_search_space import BaseSearchSpace
from ...task.base_task import BaseTask
from ..candidate import Candidate

class BaseOptimizer(abc.ABC):

    def __init__(self, invalid_arch_tolerance, cache_top_n_candidates):
        super().__init__()

        self._current_task = None
        self._best_candidate = None
        self._candidate_cache = []

        self._cache_top_n_candidates = cache_top_n_candidates

        self._invalid_arch_tolerance = invalid_arch_tolerance

        self.metrics = OptimizerMetrics()


    def _candidate_scoring(self, models, tasks):
        """
        Calculate scalar scores for all encountered tasks and gets 1 mean score
        per model (weighted average of all tasks based on
        :func:`~BaseTask.importance_weight`)

        Scoring is a relative function that requires more than 1 model

        Returns:
            :obj:`list`: list of scalar scores per model across given tasks. \
            The returned scores' list preserves the order of the passed
            `models`
        """

        scores_per_model = [0.0 for _ in models]    # init with 0.0 scores
        for task in tasks:
            # each task is scored individually as:
            # a) tasks could have different scoring functions,
            # b) the accuracy obtained on - for instance - ImageNet cannot be
            # compared with CIFAR10 (number of classes + complexity) and
            # c) to support multi-modality in the future

            t_scores = task.scoring_func(models, task)
            # [1 scalar score per model]
            for m_idx, score in enumerate(t_scores):
                scores_per_model[m_idx] += score

        # return score mean (across tasks)

        # TODO: rethink the logic here. Do we really need to divide by a
        # constant value when the scores are relative to one another?
        return [score / len(tasks) for score in scores_per_model]


    def candidate_selection(self, models, tasks):
        """
        Default candidate selection across all optimizers (we keep track of the
        best candidate in all cases; storing additional models for population-
        based optimizers can be done on the sub-class level along with their
        memory-management).

        This method uses the internal scoring functions within each given task
        and the training metrics stored on the model level. These scalar scores
        are then used to rank the highest performing model from the given set
        of models and caching it to `self._best_candidate`.

        Args:
            models (:obj:`list`): list of :class:`~Network` objects; all \
            selectable models (newly evaluated model + cached best-performing \
            model in most cases)
            tasks (:obj:`list`): list of all encountered tasks
        """
        assert models and len(models) > 0, 'No models were passed to selection'

        # relative scoring between given model(s) and cached candidates
        old_best_candidate = self._best_candidate
        all_candidates = list(self._candidate_cache)
        all_candidates.extend(models)

        scores = self._candidate_scoring(all_candidates, tasks)
        sorted_indices = sorted(
            range(len(scores)),
            key=lambda idx: scores[idx],
            reverse=True
        )
        cache_size = max(self._cache_top_n_candidates, 1)
        self._candidate_cache = [
            all_candidates[idx] for idx in sorted_indices[:cache_size]
        ]
        self._best_candidate = self._candidate_cache[0]

        if old_best_candidate is not None and \
        self._best_candidate is not old_best_candidate:
            # new best candidate was selected
            old_id = old_best_candidate.id
            old_v = old_best_candidate.version
            new_id = self._best_candidate.id
            new_v = self._best_candidate.version

            Logger.critical((
                f'A new top candidate has been selected '
                f'(Model ({old_id} v{old_v}) -> Model ({new_id} v{new_v})'
            ))

    def add_results(self, model_metrics):
        """
        Append aggregated model metrics
        """

        # commit new results to optimizer records
        self.metrics.add_results(model_metrics)


    def ask(self):
        """
        Proposes the next candidate(s) to be evaluated.

        By default, this gives every model from :func:`~sample` the task's
        `candidate_epochs`. Override it if the optimizer also decides on the
        training budget (e.g. Successive Halving/Hyperband); the same model
        can be asked for more than once to continue training it.

        Returns:
            :obj:`list`: a list of :class:`~Candidate` objects. An empty list \
            or `None` is returned if the optimizer failed to find any
        """
        models = self.sample()

        if models is None:
            return None

        return [Candidate(model, self._current_task.candidate_epochs) \
                for model in models]


    def tell(self, candidates, tasks=None):
        """
        Feeds the evaluated candidate(s) back to the optimizer.

        Args:
            candidates (:obj:`list`): the evaluated :class:`~Candidate` \
            objects
            tasks (:obj:`list`, optional): list of all encountered tasks; \
            defaults to the currently assigned task
        """
        for candidate in candidates:
            self.add_results(candidate.results)

        self.candidate_selection(
            models=[candidate.model for candidate in candidates],
            tasks=[self._current_task] if tasks is None else tasks
        )


    def reject(self, candidates):
        """
        Called when candidate(s) are filtered out prior to their evaluation
        (i.e. they will not be passed to :func:`~tell`). Override this if the
        optimizer keeps track of its pending candidates.

        Args:
            candidates (:obj:`list`): the rejected :class:`~Candidate` objects
        """
        pass


    def assign_task(self, task):
        """
        Sets the current task for the optimizer

        Args:
            task (:class:`~BaseTask`): the task set to be activated
        """

        assert isinstance(task, BaseTask), (
            'Invalid task provided. '
            f'expected type {type(BaseTask)}, received '
            f'{type(task)}'
        )

        assert hasattr(task, 'search_space') and \
        isinstance(task.search_space, BaseSearchSpace), (
            'Invalid search space provided. '
            f'expected type {type(BaseSearchSpace)}, received '
            f'{type(task.search_space)}'
        )

        self._current_task = task


    @property
    def top_metrics(self):
        return self._best_candidate.metrics


    # -------------------------------------------------------------------------
    #   Abstract Methods (implement to conform to this base class)
    # -------------------------------------------------------------------------


    @abc.abstractmethod
    def sample(self):
        """
        Samples a new architecture from the assigned task's search space (
        accessible through `optimizer._current_task.search_space`)

        Returns:
            :obj:`list`: a list of :class:`~Network` (contains $> 1$ model
            for population-based optimizers, a list of 1 element otherwise).
            An empty list or `None` may be returned if the optimizer failed
            to sample an architecture.
        """

        raise NotImplementedError('Abstract method was not implemented')
