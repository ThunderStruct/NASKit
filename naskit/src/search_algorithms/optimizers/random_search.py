from ...search_space.search_spaces.base_search_space import (
    InvalidArchitectureException,
)
from .base_optimizer import BaseOptimizer
class RandomSearch(BaseOptimizer):

    def __init__(self, invalid_arch_tolerance=10, cache_top_n_candidates=1):
        super().__init__(invalid_arch_tolerance, cache_top_n_candidates)


    # -------------------------------------------------------------------------
    # Conforming to Base Optimizer
    # -------------------------------------------------------------------------


    def sample(self):
        """
        Samples a new architecture from the assigned task's search space.

        Returns:
            :obj:`list`: a list of :class:`~Network` objects, containing the \
            sampled model
        """
        assert self._current_task is not None, (
            'A task must be set prior to sampling'
        )

        task = self._current_task
        in_shape, out_shape = task.shapes

        for tolerance_idx in range(self._invalid_arch_tolerance):
            # two types of invalid architectures: previously evaluated,
            # or dysfunctional network (couldn't find a valid layer for
            # one or more nodes, etc.)
            try:
                # sample a random architecture from the task's search space
                architecture = task.search_space.sample(
                    in_shape=in_shape,
                    out_shape=out_shape,
                    max_attempts=self._invalid_arch_tolerance - tolerance_idx
                )
                model = task.search_space.compile(architecture,
                                                  task.metadata)

                if self.metrics.model_exists(model):
                    # model isomorphism has been evaluated
                    del model
                    continue

                # return as a list to conform with population-based optimizers
                return [model]

            except InvalidArchitectureException as e:
                if e.code == 3:
                    # failed to find a valid architecture
                    return None
                raise e
            except Exception as e:
                raise e
