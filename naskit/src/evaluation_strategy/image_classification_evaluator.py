from ..evaluation_strategy.base_evaluator import BaseEvaluator
from ..utilities.logger import Logger
from ..utilities.functional.misc_utils import flatten_dict
from ..utilities.logger import TrainingLogger
from ..utilities.hooks import Hook
from ..performance_metrics.eval_metrics import EvaluationMetrics

import torch
import torch.nn as nn
import torch.optim as optim
import time
from collections import defaultdict
from copy import deepcopy

class ImageClassificationEvaluator(BaseEvaluator):

    def __init__(self,
                 device,
                 save_training_logs,
                 verbose):
        super().__init__(device=device,
                         save_training_logs=save_training_logs,
                         verbose=verbose)


    def _calculate_batch_metrics(self, split, loss,
                                 outputs, labels, n_batches,
                                 top_k=None):
        """
        TODO: add hook for batch/epoch metrics calculation to allow additional
        metrics' calculations per task
        """

        top_k = [] if top_k is None else top_k

        if split not in self.running_metrics:
            # init running metrics
            self.running_metrics[split]['running_loss'] = 0.0
            self.running_metrics[split]['correct'] = 0
            self.running_metrics[split]['samples'] = 0
            self.running_metrics[split]['avg_acc'] = 0
            self.running_metrics[split]['avg_loss'] = 0
            self.running_metrics[split]['acc_conv_rates'] = []
            self.running_metrics[split]['loss_conv_rates'] = []
        if len(top_k) > 0 and \
        'top_k' not in self.running_metrics[split]:
            # `avg_acc` == `top_1_acc`
            self.running_metrics[split]['top_k'] = {
                k: (0.0, 0.0) for k in top_k
            }

        metrics = self.running_metrics[split]
        metrics['running_loss'] += loss.item()

        _, y_pred = torch.max(outputs, 1)
        prev_acc = metrics['avg_acc']
        prev_loss = metrics['avg_loss']

        metrics['correct'] += (y_pred == labels).sum().item()
        metrics['samples'] += labels.size(0)

        metrics['avg_loss'] = metrics['running_loss'] / n_batches
        metrics['avg_acc'] = metrics['correct'] / metrics['samples']

        metrics['acc_conv_rates'].append(metrics['avg_acc'] - prev_acc)
        metrics['loss_conv_rates'].append(metrics['avg_loss'] - prev_loss)

        self.running_metrics[split] = metrics

        if len(top_k) > 0:
            for k in top_k:
                # calculate top_k accuracy
                effective_k = min(k, outputs.size(1))
                _, pred = outputs.topk(effective_k, 1, True, True)
                crct, tot = metrics['top_k'][k]
                crct += torch.eq(pred, labels.view(-1, 1)).sum().item()
                tot += labels.size(0)
                self.running_metrics[split]['top_k'][k] = (crct, tot)

        return self.running_metrics[split]


    def _calculate_epoch_metrics(self, reset_running_metrics):
        res_dict = deepcopy(self.running_metrics)
        for split in self.running_metrics:
            top_k = {}
            if 'top_k' in self.running_metrics[split]:
                temp_top_k = self.running_metrics[split]['top_k']
                for k in temp_top_k:
                    top_k[k] = temp_top_k[k][0] / temp_top_k[k][1]

                res_dict[split]['top_k'] = top_k

            # acc/loss second derivatives (our custom convergence rates)
            res_dict[split]['acc_conv_rate'] = self.__convergence_derivative(
                res_dict[split]['acc_conv_rates'])
            res_dict[split]['loss_conv_rate'] = self.__convergence_derivative(
                res_dict[split]['loss_conv_rates'])

            # delete recorded rates (too many unnecessary values; were only
            # used to calculated the convergence derivative)
            del res_dict[split]['acc_conv_rates']
            del res_dict[split]['loss_conv_rates']

        if reset_running_metrics:
            self.running_metrics = defaultdict(dict)

        return res_dict


    def __convergence_derivative(self, convergence_rates):
        sec_deriv = []      # the difference of means of adjacent pairs
        for i in range(1, len(convergence_rates) - 1):
            # (i-1 and i+1 to get the central difference for numerical
            # differentiation)
            rate_change = (convergence_rates[i+1] - convergence_rates[i-1]) / 2
            sec_deriv.append(rate_change)

        # we take the mean of the second derivative values to get a scalar value
        if len(sec_deriv) > 0:
            # this inequality will only fail if we have < 4 batches
            # (3 batches => 2 approx. numerical 1st derivates => cannot get
            # central difference for 2nd deriv.)
            return sum(sec_deriv) / len(sec_deriv)

        return 0


    def _train(self, model, epoch, loader, optimizer, criterion):
        model.train()

        # training loop
        n_batches = len(loader)
        for batch_idx, (inputs, labels) in enumerate(loader):

            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            optimizer.zero_grad()

            outputs = None
            try:
                # forward pass
                outputs = model(inputs)
                loss = criterion(outputs, labels)

                # backward pass
                loss.backward()
                optimizer.step()

                # calculate/update metrics
                batch_res = self._calculate_batch_metrics(split='train',
                                                          loss=loss,
                                                          outputs=outputs,
                                                          labels=labels,
                                                          n_batches=n_batches,
                                                          top_k=[1, 5])

                if self.verbose:
                    TrainingLogger.log_training(epoch,
                                                batch_idx,
                                                batch_res['avg_loss'],
                                                batch_res['avg_acc'])

            except Exception as e:
                Logger.error(f"Training failed for model: {e}")
                Logger.debug(f"Model architecture: {model.adj_matrix}")
                Logger.debug(f"Model details: {str(model)}")
                if hasattr(model, 'visualize'):
                    model.visualize()
                raise e


    def _validate(self, model, epoch, loader, criterion):
        model.eval()

        with torch.no_grad():
            # validation loop
            n_batches = len(loader)
            for batch_idx, (inputs, labels) in enumerate(loader):
                # set tensor device
                inputs = inputs.to(self.device)
                labels = labels.to(self.device)

                # calculate loss
                outputs = model(inputs)
                loss = criterion(outputs, labels)

                # calculate/update metrics
                batch_res = self._calculate_batch_metrics(split='val',
                                                          loss=loss,
                                                          outputs=outputs,
                                                          labels=labels,
                                                          n_batches=n_batches,
                                                          top_k=[1, 5])


                if self.verbose:
                    TrainingLogger.log_validation(epoch,
                                                  batch_idx,
                                                  batch_res['avg_loss'],
                                                  batch_res['avg_acc'])


    def _early_stop(self, model, task, metrics, epoch):
        """
        Checks if the candidate's training should be cut short, based on both
        the task's callbacks and the pipeline's `Hook.EARLY_STOP` hooks
        """
        early_stop = False

        for cb in task.callbacks:
            cb(metrics, task.num_classes, model)
            if cb.early_stop:
                early_stop = True

        return any(self.hooks.fire(Hook.EARLY_STOP,
                                   model, task, metrics, epoch)) or early_stop


    def optimize(self, model, task, dir='./model_metrics/',
                 epochs=None, resumable=False):
        """
        Candidate optimization; this is the "evaluation" phase in a traditional
        NAS cycle.

        Args:
            model (:class:`~Network`): the candidate model to be optimized (\
            in-place)
            task (:class:`~BaseTask`): any :class:`~BaseTask` sub-\
            class, defining the optimization task/objectives
            epochs (:obj:`int`, optional): the number of epochs to train the \
            model for; defaults to `task.candidate_epochs`
            resumable (:obj:`bool`): whether or not to keep the training \
            state on the model, so that calling this again continues the \
            training rather than restarting it
        """

        epochs = task.candidate_epochs if epochs is None else epochs
        assert epochs > 0, 'Candidates must be trained for at least 1 epoch'

        model.to(self.device)

        model.activate_task(task.id)

        # loss function
        self.criterion = nn.CrossEntropyLoss()

        # pick up from where the model left off, if applicable
        optimizer, start_epoch = model.training_state.pop(task.id, (None, 0))

        if optimizer is None:
            # candidate optimzer
            # optimizer = optim.SGD(model.parameters(),
            #                       lr=task.lr,
            #                       momentum=0.9)
            lr = task.learning_rate
            optimizer = optim.Adam(filter(lambda p: p.requires_grad,
                                          model.parameters()),
                                   lr=lr)

        # callbacks are shared between candidates; do not carry over the state
        for cb in task.callbacks:
            if hasattr(cb, 'reset'):
                cb.reset()
            elif cb.early_stop:
                Logger.warning(
                    f'`{type(cb).__name__}` is still stopping early because of '
                    'a previous candidate! Define a `reset()` method to clear '
                    'its state between candidates'
                )

        # init loaders
        train_loader, val_loader = task.loaders()

        # training metrics
        eval_metrics = EvaluationMetrics(task.metadata)
        size_metrics = self._model_size_metrics(model)

        if self.verbose:
            TrainingLogger.reset(task.id, task.version, task.name,
                                 start_epoch + epochs,
                                 len(train_loader), len(val_loader),
                                 log_to_file=self.save_training_logs)

        for epoch in range(start_epoch, start_epoch + epochs):
            start_time = time.time()

            self._train(model, epoch, train_loader, optimizer, self.criterion)
            self._validate(model, epoch, val_loader, self.criterion)

            metrics = self._calculate_epoch_metrics(reset_running_metrics=True)
            flat_metrics = flatten_dict(metrics, sep='_')
            flat_metrics.update(size_metrics)

            eval_metrics.add_metrics(metrics=flat_metrics,
                                     epoch=epoch,
                                     start_time=start_time)

            self.hooks.fire(Hook.POST_EPOCH,
                            model, task, flat_metrics, epoch)

            if task.objective.target_threshold_met(eval_metrics):
                break

            if self._early_stop(model, task, flat_metrics, epoch):
                Logger.critical(f'Early stopping candidate...')
                break

        if resumable:
            model.training_state[task.id] = (optimizer, epoch + 1)

        # commit candidate data
        TrainingLogger.commit_file(filename=str(hash(model)) + '.txt',
                                   append=start_epoch > 0)

        model.metrics.add_eval_metrics(eval_metrics)
        model.metrics.save(filename=str(hash(model)) + '.csv',
                           dir=dir)


    def evaluate(self, model, task, insert_metrics=True, epochs=1,
                 dir='./model_metrics/'):
        """


        Args:
            insert_metrics (:obj:`bool`): whether or not to insert \
            the evaluation metrics into the :obj:`~model.metrics`
            epochs (:obj:`int`): number of validation epochs. This defaults \
            to `1` as the network is not being optimized, hence the \
            validation metrics are going to be static. Argument is added in \
            case a special case needs multiple epochs
        """

        model.to(self.device)

        model.activate_task(task.id)

        # loss function
        self.criterion = nn.CrossEntropyLoss()

        # init validation loader
        _, val_loader = task.loaders()

        # reset logger
        if self.verbose:
            TrainingLogger.reset(task.id, task.version, task.name,
                                 epochs,
                                 0, len(val_loader),
                                 log_to_file=self.save_training_logs)

        # training metrics
        eval_metrics = EvaluationMetrics(task.metadata)
        size_metrics = self._model_size_metrics(model)

        Logger.info(
            f'Evaluating model ({str(model.wl_hash)}) '
            f'for task {task.id} v.{task.version} | {task.name}...'
        )

        for epoch in range(epochs):
            start_time = time.time()

            self._validate(model, epoch, val_loader, self.criterion)

            metrics = self._calculate_epoch_metrics(reset_running_metrics=True)
            flat_metrics = flatten_dict(metrics, sep='_')
            flat_metrics.update(size_metrics)

            eval_metrics.add_metrics(metrics=flat_metrics,
                                     epoch=epoch,
                                     start_time=start_time)

        # commit candidate data if applicable
        if insert_metrics:
            model.metrics.add_eval_metrics(eval_metrics)
            model.metrics.save(filename=str(hash(model)) + '.csv',
                               dir=dir)

        return eval_metrics
