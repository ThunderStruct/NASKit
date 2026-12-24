from .base_evaluator import BaseEvaluator
from .zero_cost_proxies import ZERO_COST_PROXIES
from ..utilities.logger import Logger
from ..performance_metrics.eval_metrics import EvaluationMetrics

import math
import time


class ZeroCostEvaluator(BaseEvaluator):
    """
    Scores the candidates at initialization using zero-cost proxies; no
    training takes place, only a forward/backward pass per proxy on a single
    batch.

    The task's objective decides which of the proxies the search optimizes for
    (e.g. `ICObjective.Metric.SYNFLOW`). The rest are still recorded, so that
    they could be compared afterwards.
    """

    def __init__(self, device, proxies=None):
        """
        Args:
            device (:class:`torch.device`): the device to run the proxies on
            proxies (:obj:`dict`, optional): the proxies to calculate, as \
            `{key: function}`. The functions take `(model, inputs, labels)` \
            and return a scalar. Defaults to all the built-in ones \
            (`ZERO_COST_PROXIES`)
        """
        super().__init__(device=device,
                         save_training_logs=False,
                         verbose=False)

        self.proxies = dict(ZERO_COST_PROXIES if proxies is None else proxies)

        self.__batch = None
        self.__batch_task = None


    def _get_batch(self, task):
        """
        Gets the batch to calculate the proxies on.

        All candidates have to be scored on the same batch, otherwise their
        scores would not be comparable
        """
        if self.__batch_task is not task:
            train_loader, _ = task.loaders()
            assert train_loader is not None, (
                'Zero-cost proxies need at least one batch of training data, '
                'but the task\'s data source does not provide any'
            )

            inputs, labels = next(iter(train_loader))
            self.__batch = inputs.to(self.device), labels.to(self.device)
            self.__batch_task = task

        return self.__batch


    def optimize(self, model, task, dir='./model_metrics/', **kwargs):
        """
        Calculates the proxies and records them as the model's metrics.

        Args:
            model (:class:`~Network`): the candidate model to be scored; its \
            weights are left untouched
            task (:class:`~BaseTask`): the task to score the model for
            kwargs: the training budget, if any. Ignored, as nothing is trained
        """

        assert any(key in self.proxies \
                   for key in task.objective.score_weights), (
            'None of the task\'s objectives are calculated by this evaluator, '
            'so there is nothing to rank the candidates by. Add one of the '
            f'following as a criterion: {list(self.proxies)}'
        )

        model.to(self.device)
        model.activate_task(task.id)

        inputs, labels = self._get_batch(task)
        start_time = time.time()

        metrics = {}
        for key, proxy in self.proxies.items():
            # proxies tend to alter the model (weights, gradients, batch norm
            # statistics, etc.), so each one gets its own copy
            score = float(proxy(model.clone(), inputs, labels))

            if not math.isfinite(score):
                Logger.warning(f'Proxy "{key}" returned {score}; using 0')
                score = 0.0

            metrics[key] = score

        eval_metrics = EvaluationMetrics(task.metadata)
        eval_metrics.add_metrics(metrics=metrics,
                                 epoch=0,
                                 start_time=start_time)

        model.metrics.add_eval_metrics(eval_metrics)
        model.metrics.save(filename=str(hash(model)) + '.csv',
                           dir=dir)

        return eval_metrics
