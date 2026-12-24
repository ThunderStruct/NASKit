from collections import deque
from functools import lru_cache
import zlib
import torch
import torch.nn as nn
import torch.optim as optim
from ...search_space.search_spaces.base_search_space import (
    InvalidArchitectureException,
)
from ...utilities.partial_wrapper import PartialWrapper
from .base_optimizer import BaseOptimizer
from ...utilities.logger import Logger


class PolicyNetwork(nn.Module):
    """
    The controller; an LSTM that goes through the decisions that make up an
    architecture (e.g. which operation to use for node 3) one at a time.

    The valid choices are different in each decision, so there cannot be an
    output layer with a fixed size. The choices are embedded instead, then
    scored based on how well they match the LSTM's output.

    An embedding is the sum of its parts, i.e. what the policy learns about an
    operation or a kernel size carries over to everything else that has it.
    """

    NUM_EMBEDDINGS = 4096
    MAX_LOGIT = 5.0         # keeps the policy from being too sure of itself

    def __init__(self, embedding_dim=32, hidden_dim=64):
        super(PolicyNetwork, self).__init__()

        self.embedding = nn.EmbeddingBag(PolicyNetwork.NUM_EMBEDDINGS,
                                         embedding_dim, mode='sum')
        self.lstm = nn.LSTMCell(embedding_dim, hidden_dim)
        self.query = nn.Linear(hidden_dim, embedding_dim)

        # small enough to start off as (almost) a random search
        nn.init.normal_(self.embedding.weight, std=0.1)


    @staticmethod
    @lru_cache(maxsize=None)
    def __get_index(name):
        # not using `hash()` as it is different each time python is started
        return zlib.crc32(name.encode('utf-8')) % PolicyNetwork.NUM_EMBEDDINGS


    @staticmethod
    def encode(names_list):
        """
        Converts names to the indices of their embeddings

        Args:
            names_list (:obj:`list`): a list of names for each item to embed
        Returns:
            :obj:`tuple`: the indices of all the names, and where each item \
            starts (as expected by :class:`nn.EmbeddingBag`)
        """
        indices, offsets = [], []
        for names in names_list:
            offsets.append(len(indices))
            indices.extend(PolicyNetwork.__get_index(name) for name in names)

        return torch.tensor(indices), torch.tensor(offsets)


    def forward(self, inputs, choices, state=None):
        """
        Scores the choices of a single decision

        Args:
            inputs (:obj:`tuple`): encoding of the decision to be made and the \
            choice that was made before it
            choices (:obj:`tuple`): encoding of the valid choices
            state (:obj:`tuple`, optional): the LSTM's state after the \
            previous decision
        Returns:
            :obj:`tuple`: a score for each of the choices (logits), and the \
            LSTM's new state
        """
        state = self.lstm(self.embedding(*inputs), state)
        logits = self.embedding(*choices) @ self.query(state[0]).squeeze(0)
        logits = self.MAX_LOGIT * torch.tanh(logits / self.MAX_LOGIT)

        return logits, state



class ReinforcementLearning(BaseOptimizer):
    """
    Trains a policy to sample better architectures over time (REINFORCE).

        1. The policy samples an architecture by making all of the search \
        space's choices (:func:`~BaseSearchSpace._select_choice`)
        2. The architecture is evaluated, and its score is the reward
        3. The policy is updated to make the choices that led to \
        above-average rewards more likely, and the rest less likely

    The policy only picks from the choices that the search space considers
    valid, and it takes their weights into account. This means that it works
    with any search space, and that the operation-weight hooks still apply.
    """

    def __init__(self, invalid_arch_tolerance=10, cache_top_n_candidates=1,
                 learning_rate=0.01, baseline_decay=0.9, entropy_weight=0.01,
                 batch_size=5, update_frequency=None):
        """
        Args:
            invalid_arch_tolerance (:obj:`int`): the number of attempts to \
            find a valid architecture that was not evaluated yet
            cache_top_n_candidates (:obj:`int`): the number of top candidates \
            to keep track of
            learning_rate (:obj:`float`): the policy's learning rate
            baseline_decay (:obj:`float`): how slowly the average reward \
            changes; between 0 (only the last batch counts) and 1
            entropy_weight (:obj:`float`): the higher it is, the more the \
            policy is encouraged to explore
            batch_size (:obj:`int`): the number of candidates to learn from \
            in each update (the most recent ones)
            update_frequency (:obj:`int`, optional): the number of candidates \
            to evaluate between updates. Defaults to `batch_size`, i.e. every \
            candidate is used once
        """
        super().__init__(invalid_arch_tolerance, cache_top_n_candidates)

        self.entropy_weight = entropy_weight
        self.baseline_decay = baseline_decay
        self.batch_size = batch_size
        self.update_frequency = update_frequency or batch_size

        self.policy_net = PolicyNetwork()
        self.policy_optimizer = optim.Adam(self.policy_net.parameters(),
                                           lr=learning_rate)

        self.baseline = None        # moving average of the rewards
        self.experience_buffer = deque(maxlen=batch_size)
        self.samples_since_update = 0

        self._pending_experiences = {}  # model_id : decisions
                                        # sampled, but not evaluated yet

        # the architecture that is currently being sampled
        self.__decisions = []
        self.__state = None
        self.__prev_choice = []
        self.__policy_weight = 1.0


    def __reset_policy(self, policy_weight):
        """
        Prepares the policy for a new architecture

        Args:
            policy_weight (:obj:`float`): how much of a say the policy gets; \
            0 is equivalent to a random search
        """
        self.__decisions = []
        self.__state = None
        self.__prev_choice = []
        self.__policy_weight = policy_weight


    @staticmethod
    def __get_names(choice):
        """
        Breaks a choice down to the names that are embedded by the policy.
        i.e. an operation is represented by its type and hyperparameters
        """
        if not isinstance(choice, PartialWrapper):
            return [str(choice)]

        hyperparams = [
            # some hyperparameters are classes (e.g. activation functions)
            f'{key}={getattr(value, "__name__", value)}' \
            for key, value in choice.keywords.items() \
            if key in choice.func.HYPERPARAMS
        ]
        return [choice.func.__name__, *hyperparams]


    def _selector(self, choice_id, choices, weights, context):
        """
        Makes a single decision while the search space is sampling (see
        `Hook.SELECTOR` for the arguments), and keeps a record of it
        """
        inputs = PolicyNetwork.encode([[choice_id, *self.__prev_choice]])
        encoded_choices = PolicyNetwork.encode(
            [self.__get_names(choice) for choice in choices]
        )
        log_weights = torch.tensor(weights, dtype=torch.float32).log()

        with torch.no_grad():
            logits, self.__state = self.policy_net(inputs, encoded_choices,
                                                   self.__state)
            distribution = torch.distributions.Categorical(
                logits=self.__policy_weight * logits + log_weights
            )
            selected_idx = distribution.sample()

        self.__decisions.append((inputs, encoded_choices,
                                 log_weights, selected_idx))

        choice = choices[selected_idx.item()]
        self.__prev_choice = self.__get_names(choice)

        return choice


    def __replay_decisions(self, decisions):
        """
        Goes through an architecture's decisions again, as the gradients are
        not tracked during sampling

        Returns:
            :obj:`tuple`: the mean log-probability of the decisions that were \
            made, and their mean entropy
        """
        log_probs, entropies = [], []
        state = None

        for inputs, choices, log_weights, selected_idx in decisions:
            logits, state = self.policy_net(inputs, choices, state)
            distribution = torch.distributions.Categorical(
                logits=logits + log_weights
            )
            log_probs.append(distribution.log_prob(selected_idx))
            entropies.append(distribution.entropy())

        return torch.stack(log_probs).mean(), torch.stack(entropies).mean()


    def _update_policy(self, tasks):
        """
        Performs a single REINFORCE step using the experience buffer
        """

        # the scores are relative, so the entire batch is scored at once. The
        # best candidate is there to keep the scores comparable across batches
        models = [model for model, _ in self.experience_buffer]
        scores = self._candidate_scoring([self._best_candidate, *models],
                                         tasks)
        rewards = torch.tensor(scores[1:], dtype=torch.float32)

        if self.baseline is None:
            self.baseline = rewards.mean().item()

        # how much better (or worse) than usual is each candidate?
        advantages = rewards - self.baseline
        if len(advantages) > 1 and advantages.std() > 0:
            advantages = advantages / advantages.std()

        loss = 0
        for (_, decisions), advantage in zip(self.experience_buffer,
                                             advantages):
            log_prob, entropy = self.__replay_decisions(decisions)
            loss -= advantage * log_prob + self.entropy_weight * entropy

        loss = loss / len(self.experience_buffer)

        self.policy_optimizer.zero_grad()
        loss.backward()
        self.policy_optimizer.step()

        self.baseline = self.baseline_decay * self.baseline + \
            (1 - self.baseline_decay) * rewards.mean().item()

        Logger.debug(f'Policy updated: loss={loss.item():.4f}, '
                     f'baseline={self.baseline:.4f}')


    # -------------------------------------------------------------------------
    # Conforming to Base Optimizer
    # -------------------------------------------------------------------------


    def sample(self):
        """
        Samples a new architecture from the assigned task's search space using
        the policy.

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
            # the policy could be stuck on architectures that were previously
            # evaluated, so it gets less of a say after each failed attempt
            self.__reset_policy(
                policy_weight=1 - tolerance_idx / self._invalid_arch_tolerance
            )

            try:
                # 1 attempt at a time, otherwise the policy would also learn
                # from the decisions of the attempts that were discarded
                architecture = task.search_space.sample(
                    in_shape=in_shape,
                    out_shape=out_shape,
                    max_attempts=1,
                    selector=self._selector
                )
            except InvalidArchitectureException as e:
                if e.code == 3:
                    # failed to find a valid architecture, try again
                    continue
                raise e

            model = task.search_space.compile(architecture, task.metadata)

            if self.metrics.model_exists(model):
                # model isomorphism has been evaluated
                del model
                continue

            self._pending_experiences[model.id] = self.__decisions

            # return as a list to conform with population-based optimizers
            return [model]

        # failed to find a valid architecture
        return None


    def candidate_selection(self, models, tasks):
        """
        In addition to the default selection of the best candidate, this
        updates the policy every `update_frequency` candidates.
        """
        super().candidate_selection(models, tasks)

        for model in models:
            decisions = self._pending_experiences.pop(model.id, None)
            if decisions:
                self.experience_buffer.append((model, decisions))
                self.samples_since_update += 1

        if self.samples_since_update >= self.update_frequency:
            self._update_policy(tasks)
            self.samples_since_update = 0


    def reject(self, candidates):
        """
        Rejected candidates do not get a reward, so there is nothing to learn
        from them
        """
        for candidate in candidates:
            self._pending_experiences.pop(candidate.model.id, None)
