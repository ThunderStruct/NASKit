from .base_evaluator import BaseEvaluator
from ..utilities.logger import Logger
from ..performance_metrics.eval_metrics import EvaluationMetrics
from ..queryable_benchmarks.nasbench import adapter
import numpy as np
import time
import torch


class QueryableBenchmarkEvaluator(BaseEvaluator):
    """
    Evaluator that queries NAS benchmarks instead of training models.
    """

    def __init__(self):
        super().__init__(device=torch.device('cpu'),
                         save_training_logs=False,
                         verbose=False)

    def _op_token(self, op):
        name = type(op).__name__.lower()
        if 'inputstem' in name:
            return adapter.INPUT
        if 'outputstem' in name:
            return adapter.OUTPUT
        if 'nasbenchconv1x1' in name or 'conv1x1' in name:
            return adapter.CONV1X1
        if 'nasbenchconv3x3' in name or 'conv3x3' in name:
            return adapter.CONV3X3
        if 'maxpool' in name:
            return adapter.MAXPOOL3X3
        return name

    def _to_model_spec(self, model, task):
        adj_matrix, ops, _ = model.task_map[task.id]
        tokens = [self._op_token(op) for op in ops]
        adj_np = np.array(adj_matrix)
        return adapter.tuple_to_model_spec(adj_np, tokens)

    def _raise_missing(self, model):
        # a missing architecture is not a bad one; recording it with an
        # accuracy of 0 would mislead the optimizer
        raise LookupError(
            f'Architecture "{model.wl_hash}" was not found in the benchmark. '
            'NASBench-101 queries require `nasbenchapi>=1.0.6`, as earlier '
            'versions miss equivalent architectures.'
        )

    def optimize(self, model, task, dir='./model_metrics/'):
        if not adapter.is_compatible_search_space(task.search_space):
            raise ValueError('Task search space is not NASBench-101 compatible')

        model.activate_task(task.id)

        model_spec = self._to_model_spec(model, task)
        start_time = time.time()

        # Query nasbenchapi; prefer full metrics to capture train/val/test
        val_acc = test_acc = train_acc = 0.0
        total_params = 0
        training_time = 0.0
        try:
            info, metrics_by_budget = task.datasource.query(
                model_spec, split='val', summary=False
            )
            if metrics_by_budget:
                # pick the max budget (e.g., 108 epochs)
                max_budget = max(metrics_by_budget.keys())
                metric_dict = metrics_by_budget[max_budget][0]
                train_acc = metric_dict.get(
                    'final_train_accuracy',
                    metric_dict.get(
                        'halfway_train_accuracy',
                        metric_dict.get('train_accuracy', 0.0)
                    )
                )
                val_acc = metric_dict.get(
                    'final_validation_accuracy',
                    metric_dict.get(
                        'halfway_validation_accuracy',
                        metric_dict.get('validation_accuracy', 0.0)
                    )
                )
                test_acc = metric_dict.get(
                    'final_test_accuracy',
                    metric_dict.get(
                        'halfway_test_accuracy',
                        metric_dict.get('test_accuracy', 0.0)
                    )
                )
                training_time = metric_dict.get(
                    'final_training_time',
                    metric_dict.get(
                        'halfway_training_time',
                        metric_dict.get('training_time', 0.0)
                    )
                )
            else:
                self._raise_missing(model)
            if info:
                total_params = info.get('trainable_parameters', 0)
        except TypeError:
            # Fallback to summary=True in case API signature differs
            summary = task.datasource.query(
                model_spec, split='val', summary=True
            )
            if not summary:
                self._raise_missing(model)

            val_acc = summary.get(
                'metric', summary.get('validation_accuracy', 0.0)
            )
            training_time = summary.get(
                'cost', summary.get('training_time', 0.0)
            )
            # test split
            try:
                test_summary = task.datasource.query(
                    model_spec, split='test', summary=True
                )
                test_acc = test_summary.get('metric',
                                            test_summary.get('test_accuracy', 0.0)) \
                    if test_summary else 0.0
            except Exception:
                test_acc = 0.0

        metrics = {
            'train_avg_acc': train_acc,
            'val_avg_acc': val_acc,
            'test_avg_acc': test_acc,
            'total_params': total_params,
            'training_time': training_time,
            'from_benchmark': True
        }

        eval_metrics = EvaluationMetrics(task.metadata)
        eval_metrics.add_metrics(metrics=metrics,
                                 epoch=0,
                                 start_time=start_time)

        model.metrics.add_eval_metrics(eval_metrics)
        model.metrics.save(filename=str(hash(model)) + '.csv',
                           dir=dir)

        Logger.success(f'Benchmark evaluation complete | '
                       f'val_acc: {metrics["val_avg_acc"]}, '
                       f'test_acc: {metrics["test_avg_acc"]}')

        return eval_metrics
