import random
from ...search_space.search_spaces.base_search_space import (
    InvalidArchitectureException,
)
from .base_optimizer import BaseOptimizer


class GeneticAlgorithms(BaseOptimizer):
    """
    Evolves a population of architectures.

    The first generation is sampled randomly. Every generation after that goes
    through the following steps:

        1. Selection: parents are picked through tournaments, i.e. the fittest \
        out of a few random members of the population
        2. Crossover: 2 parents are combined into a child
        3. Mutation: the child is altered by a single step (1 operation or 1 \
        connection)
        4. Survival: the children are evaluated, then compete with the current \
        population over who makes it to the next one

    An entire generation is evaluated in each NAS epoch, i.e. the total number
    of candidates is `nas_epochs` x `population_size`.

    Crossover and mutation are owned by the search space (see
    :func:`~BaseSearchSpace.crossover` and :func:`~BaseSearchSpace.mutate`), so
    this works with any search space that implements them.
    """

    def __init__(self, population_size, tournament_size=3,
                 crossover_rate=0.5, mutation_rate=0.5,
                 invalid_arch_tolerance=10, cache_top_n_candidates=1):
        """
        Args:
            population_size (:obj:`int`): the number of candidates in each \
            generation, and how many of them survive
            tournament_size (:obj:`int`): the number of members competing to \
            become a parent. The larger it is, the greedier the search
            crossover_rate (:obj:`float`): the probability of a child having 2 \
            parents. Otherwise, it is a mutated copy of 1 parent
            mutation_rate (:obj:`float`): the probability of also mutating the \
            children that have 2 parents
            invalid_arch_tolerance (:obj:`int`): the number of attempts per \
            candidate to find a valid architecture that was not evaluated yet
            cache_top_n_candidates (:obj:`int`): the number of top candidates \
            to keep track of
        """
        super().__init__(invalid_arch_tolerance, cache_top_n_candidates)

        assert population_size > 0 and tournament_size > 0, (
            'The population and tournament sizes must be greater than 0'
        )
        assert 0 <= crossover_rate <= 1 and 0 <= mutation_rate <= 1, (
            'The crossover and mutation rates must be between 0 and 1'
        )

        self.population_size = population_size
        self.tournament_size = tournament_size
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate

        self.__population = []      # evaluated models only
        self.__fitness = {}         # model_id : score
        self.__architectures = {}   # model_id : uncompiled architecture


    def __sample_architecture(self):
        """
        Samples a random architecture (first generation)
        """
        task = self._current_task
        in_shape, out_shape = task.shapes

        return task.search_space.sample(
            in_shape=in_shape,
            out_shape=out_shape,
            max_attempts=self._invalid_arch_tolerance
        )


    def __select_parent(self):
        """
        Selects the fittest out of `tournament_size` random members of the
        population

        Returns:
            The parent's architecture, as given by the search space
        """
        tournament = random.sample(
            self.__population,
            min(self.tournament_size, len(self.__population))
        )
        winner = max(tournament, key=lambda model: self.__fitness[model.id])

        return self.__architectures[winner.id]


    def __breed_architecture(self):
        """
        Creates a child out of the current population (all generations but the
        first)
        """
        task = self._current_task
        in_shape, out_shape = task.shapes
        kwargs = {
            'in_shape': in_shape,
            'out_shape': out_shape,
            'max_attempts': self._invalid_arch_tolerance
        }

        child = self.__select_parent()
        has_crossover = random.random() < self.crossover_rate

        if has_crossover:
            child = task.search_space.crossover(
                parents=(child, self.__select_parent()),
                **kwargs
            )

        # there is no use for an exact copy of a parent as it has already been
        # evaluated, so it is always mutated if there is no crossover
        if not has_crossover or random.random() < self.mutation_rate:
            child = task.search_space.mutate(parent=child, **kwargs)

        return child


    def __create_generation(self, get_architecture):
        """
        Compiles a new generation, leaving out any duplicates.

        Args:
            get_architecture (:obj:`callable`): returns a new architecture \
            each time it is called
        Returns:
            :obj:`list`: a list of up to `population_size` :class:`~Network` \
            objects. It could fall short if the search space is almost exhausted
        """
        task = self._current_task
        generation = []
        hashes = set()

        for _ in range(self.population_size * self._invalid_arch_tolerance):
            if len(generation) == self.population_size:
                break

            try:
                architecture = get_architecture()
            except InvalidArchitectureException as e:
                if e.code == 3:
                    # failed to find a valid architecture, try again
                    continue
                raise e

            model = task.search_space.compile(architecture, task.metadata)

            if model.wl_hash in hashes or self.metrics.model_exists(model):
                # model isomorphism is in this generation or was evaluated
                del model
                continue

            hashes.add(model.wl_hash)
            generation.append(model)
            self.__architectures[model.id] = architecture

        return generation


    # -------------------------------------------------------------------------
    # Conforming to Base Optimizer
    # -------------------------------------------------------------------------


    def sample(self):
        """
        Samples the first generation randomly, and breeds the ones after it
        from the current population.

        Returns:
            :obj:`list`: a list of :class:`~Network` objects, containing the \
            new generation
        """
        assert self._current_task is not None, (
            'A task must be set prior to sampling'
        )

        if not self.__population:
            generation = self.__create_generation(self.__sample_architecture)
        else:
            generation = self.__create_generation(self.__breed_architecture)

        # failed to find any valid architectures
        return generation or None


    def candidate_selection(self, models, tasks):
        """
        In addition to the default selection of the best candidate, this
        decides on which models survive to the next generation.
        """

        # the scores are relative, so the current population has to be scored
        # again along with the new generation
        contenders = self.__population + list(models)
        scores = self._candidate_scoring(contenders, tasks)

        survivors = sorted(
            range(len(contenders)),
            key=lambda idx: scores[idx],
            reverse=True
        )[:self.population_size]

        self.__population = [contenders[idx] for idx in survivors]
        self.__fitness = {
            contenders[idx].id: scores[idx] for idx in survivors
        }

        # forget the rest (including any that were rejected by the hooks)
        self.__architectures = {
            model.id: self.__architectures[model.id] \
            for model in self.__population
        }

        super().candidate_selection(models, tasks)
