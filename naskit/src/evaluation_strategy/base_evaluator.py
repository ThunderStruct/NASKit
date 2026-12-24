import abc
from collections import defaultdict
from ..utilities.hooks import PipelineHooks
class BaseEvaluator(abc.ABC):

    def __init__(self,
                 device,
                 save_training_logs,
                 verbose):
        super().__init__()

        self.device = device
        self.save_training_logs = save_training_logs
        self.verbose = verbose
        self.running_metrics = defaultdict(dict)

        # replaced by the controller's hooks on every run
        self.hooks = PipelineHooks()


    def _model_size_metrics(self, model):
        """
        The metrics that do not depend on the evaluation, but could still be
        part of the objective (e.g. `ICObjective.Metric.MODEL_SIZE`). These
        have to be recorded with the rest for the objective to find them
        """
        return {
            'total_params': model.total_params,
            'mflops': model.flops / 1e6
        }


    # --------------------------------------------------------------------------
    #   Abstract Methods (implement to conform to this base class)
    # --------------------------------------------------------------------------


    @abc.abstractmethod
    def optimize(self, model, task, **kwargs):
        """
        Evaluates the given model and adds the resulting
        :class:`~EvaluationMetrics` to `model.metrics`

        Args:
            model (:class:`~Network`): the candidate model to be evaluated
            task (:class:`~BaseTask`): the task to evaluate the model for
            epochs (:obj:`int`, optional): the candidate's training budget. \
            Only passed if it differs from `task.candidate_epochs`
            resumable (:obj:`bool`, optional): whether or not the candidate \
            could be resumed later. Only passed if `True`
        """
        raise NotImplementedError('Abstract method was not implemented')
