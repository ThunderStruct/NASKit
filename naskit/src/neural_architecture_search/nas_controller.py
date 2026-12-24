"""
NAS Controller

This class wires the search space, optimizer, and evaluator to form a 
complete NAS pipeline.

It is responsible for:
- Maintaining the state and budget of the NAS pipeline
- Executing the search algorithm
- Executing the evaluator
- Executing the optimizer
- Calling the registered hooks along the way

The pipeline boils down to:

    candidates = optimizer.ask()        # sample + compile
    evaluator.optimize(...)             # for each candidate
    optimizer.tell(candidates)          # feedback

See :class:`~Hook` for what could be hooked into in each of these steps.
"""

from ..utilities.functional.env_utils import get_system_usage
from ..performance_metrics.sys_metrics import SystemMetrics
from ..utilities.logger import Logger
from ..utilities.hooks import Hook, PipelineHooks
from ..task.base_task import BaseTask

import torch
import gc

class NASController:

    def __init__(self,
                 search_space=None,
                 search_algorithm=None,
                 evaluation_strategy=None,
                 visualize_candidates=True,
                 show_plots=False,
                 max_filter_attempts=100,
                 **kwargs):
        """
        Args:
            search_algorithm (:class:`~BaseOptimizer`): proposes candidates
            evaluation_strategy (:class:`~BaseEvaluator`): scores candidates
            visualize_candidates (:obj:`bool`): save a plot of each candidate
            show_plots (:obj:`bool`): also open each plot in a window, which \
            can block the run until the window is closed
            max_filter_attempts (:obj:`int`): how many times to ask for new \
            candidates if all of them are rejected by the \
            `Hook.CANDIDATE_FILTER` hooks
        """

        self.hooks = PipelineHooks()
        self.sys_metrics = SystemMetrics()

        # SEARCH ALGORITHM INIT
        self.optimizer = search_algorithm

        # EVALUATION STRATEGY INIT
        self.evaluator = evaluation_strategy

        self.visualize_candidates = visualize_candidates
        self.show_plots = show_plots
        self.max_filter_attempts = max_filter_attempts

    
    ############################################################################
    # UTILITIES
    ############################################################################

    def free_mem(self):
        """
        This should be the only point of garbage collection as
        :func:`gc.collect` can be computationally expensive. `del` calls
        throughout the NAS runs will be freed here
        """
        gc.collect()

        if self.evaluator.device.type == 'cuda':
            torch.cuda.empty_cache()


    def _summarize_top_metrics(self, task):
        """
        Not all evaluators train the candidates (e.g. zero-cost proxies), so
        fall back to the objective's metrics if there is no accuracy to report
        """
        records = self.optimizer.top_metrics.aggregate()

        if all('train_avg_acc' in rec and 'val_avg_acc' in rec \
               for rec in records):
            top_train_acc = max(rec['train_avg_acc'] for rec in records)
            top_val_acc = max(rec['val_avg_acc'] for rec in records)
            return f'Top1 train_acc: {top_train_acc}, ' \
                   f'Top1 val_acc: {top_val_acc}'

        return ', '.join(f'Top1 {key}: {records[-1][key]}' \
                         for key in task.objective.score_weights \
                         if key in records[-1])


    ############################################################################
    # HOOKS
    ############################################################################

    def register_hook(self, point, hook_id, hook_func):
        """
        Hooks a function into the NAS pipeline. The points that could be hooked
        into, and what is passed to the hook function in each, are listed in
        :class:`~Hook`.

        Args:
            point (:class:`~Hook`): the point of the pipeline to hook into
            hook_id (:obj:`hashable`): a hashable ID for the hook (can be \
            used to :func:`~remove_hook`)
            hook_func (:obj:`callable`): the hook function
        """
        self.hooks.register(point, hook_id, hook_func)


    def remove_hook(self, point, hook_id):
        """
        Removes a previously registered hook.

        Args:
            point (:class:`~Hook`): the point the hook was registered to
            hook_id (:obj:`hashable`): the ID of the hook to be removed
        """
        self.hooks.remove(point, hook_id)


    def _share_hooks(self, task):
        """
        Some of the hooks are called from within the search space's and the
        evaluator's steps, so they need access to them
        """
        task.search_space.hooks = self.hooks
        self.evaluator.hooks = self.hooks


    ############################################################################
    # NAS LOOP
    ############################################################################

    def sample_candidates(self, task):
        """
        Asks the optimizer for the next candidate(s), leaving out the ones that
        are rejected by the `Hook.CANDIDATE_FILTER` hooks.

        Returns:
            :obj:`list`: a list of :class:`~Candidate` objects. An empty list \
            or `None` is returned if the optimizer failed to find any
        """
        for _ in range(self.max_filter_attempts):
            candidates = self.optimizer.ask()
            if not candidates:
                return candidates

            accepted, rejected = [], []
            for candidate in candidates:
                # resumed candidates were already accepted in an earlier round
                is_valid = candidate.is_resumed or \
                    all(self.hooks.fire(Hook.CANDIDATE_FILTER,
                                        candidate.model, task))
                (accepted if is_valid else rejected).append(candidate)

            if rejected:
                self.optimizer.reject(rejected)

            if accepted:
                for candidate in accepted:
                    if not candidate.is_resumed:
                        self.hooks.fire(Hook.POST_SAMPLE,
                                        candidate.model, task)
                return accepted

        raise RuntimeError(
            'All sampled candidates were rejected by the registered '
            f'`CANDIDATE_FILTER` hooks in {self.max_filter_attempts} attempts. '
            'The filter may be too strict for the given search space.'
        )


    def optimize_candidates(self, candidates, nas_epoch, task):
        for candidate in candidates:
            model = candidate.model

            # WL hash
            hash = model.wl_hash

            # visualize model pre-training (computationally expensive)
            if self.visualize_candidates:
                model.visualize(dir='./plots',
                                show_plot=self.show_plots)

            # log architecture and parameters' info pre-training
            Logger.info(f'\nEvaluating Arch {nas_epoch+1}/'
                        f'{task.nas_epochs} "{hash}"')
            Logger.info(f'\nModel: {model.metadata.pretty_print()}')
            Logger.info(f'{model.learnable_params} learnable parameters out of '
                        f'{model.total_params} total parameters')

            # the optimizer sets the budget, but the hooks get the last word
            for _, hook_func in self.hooks.get(Hook.TRAINING_BUDGET):
                candidate.epochs = hook_func(model, task, candidate.epochs)

            # only pass what differs from the task's defaults, as some
            # evaluators do not train (i.e. have no use for a budget)
            budget = {}
            if candidate.epochs != task.candidate_epochs:
                budget['epochs'] = candidate.epochs
            if candidate.resumable:
                budget['resumable'] = True

            # evaluate candidate (model training/validation)
            self.evaluator.optimize(model, task, **budget)
            self.hooks.fire(Hook.POST_CANDIDATE, model, task)

            # candidate evaluation complete
            Logger.success(f'Completed candidate "{hash}" evaluation')
            Logger.separator()


    def run(self, task, dir='./nas_results/', max_nas_epochs=None):
        """
        Run the search for the given task.

        Args:
            task (:class:`~BaseTask`): the task to optimize for
            dir (:obj:`str`): results directory, relative to \
            `Config.BASE_PATH`
            max_nas_epochs (:obj:`int`, optional): hard limit on the number \
            of NAS epochs. When a minimum threshold is enabled, the search \
            continues past `task.nas_epochs` until that threshold is met; \
            without this limit it may never stop
        """

        # ----------------------------------------------------------------------
        # Pre-run checks
        assert isinstance(task, BaseTask), (
            'Assigned task must be of type `BaseTask`. '
            f'Type {type(task)} was given instead.'
        )

        # save task details prior to runnning NAS in case of abortion
        # intermediary model data and training logs are saved during evaluation
        task.save()

        # assign given task to the optimizer
        self.optimizer.assign_task(task)

        self._share_hooks(task)

        # ----------------------------------------------------------------------
        # NAS Loop
        # if a minimum threshold is set for a task, the loop is
        # infinite until the minimum is met, otherwise stop at `nas_epochs`
        nas_epoch = 0
        while True:
            # sample candidate(s) from the search space
            candidates = self.sample_candidates(task)
            if not candidates:
                # could not find a valid architecture after a number of
                # attempts. 
                # Although the deterministic sampling approach should always 
                # return a valid architecture, the search space and solution 
                # space could be completely disjoint (i.e., the user sets 
                # a list of operations for the search space that are 
                # incompatible with the given task).
                raise RuntimeError(
                    'The optimizer exhausted its architecture-sampling '
                    'tolerance without producing a candidate. Check that the '
                    'task shapes and configured operations are compatible.'
                )

            # train sampled network
            self.optimize_candidates(candidates, nas_epoch, task)

            # pass evaluation feedback to optimizer + top candidate selection
            self.optimizer.tell(candidates)

            # housekeeping; gc triggered at the end of every NAS epoch only
            # as it is inefficient if initiated more frequently
            self.free_mem()

            # perform NAS break checks
            nas_epoch += 1

            metrics = self.optimizer.top_metrics.records[-1]    # last eval

            if nas_epoch >= task.nas_epochs \
            and task.objective.min_threshold_met(metrics):
                break

            if task.objective.target_threshold_met(metrics):
                Logger.success('Target threshold reached!')
                break

            if max_nas_epochs is not None and nas_epoch >= max_nas_epochs:
                Logger.warning(
                    f'Stopping at the limit of {max_nas_epochs} NAS epochs; '
                    f'the minimum threshold for task {task.id} '
                    f'v.{task.version} may not have been met'
                )
                break

            if nas_epoch >= task.nas_epochs:
                # NAS epochs reached but minimum not yet met; issue warning
                Logger.warning(
                    f'Minimum threshold for task {task.id} v.{task.version} is '
                    'not met! Overriding the given NAS epochs\' count'
                )

        # NAS loop complete, save results
        self.optimizer.metrics.save(filename='results.csv',
                                    dir=dir)

        self.sys_metrics.add_record(task_id=task.id,
                                    task_version=task.version,
                                    task_name=task.name,
                                    nas_epoch=nas_epoch,
                                    sys_usage=get_system_usage())

        self.sys_metrics.save(filename='sys_usage.csv')

        self.hooks.fire(Hook.POST_SEARCH, self.optimizer, task)

        # NAS optimization complete
        Logger.success(f'NAS optimization for task: {str(task.id)} '
                       f'v.{task.version} | '
                       f'{str(task.name)} is complete! '
                       f'{self._summarize_top_metrics(task)}')
        Logger.separator()
