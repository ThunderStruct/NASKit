"""
Tutorial 02: NASBench-101 query workflow.
"""
from naskit import NASController
from naskit import RandomSearch
from naskit import NASBenchSearchSpace
from naskit import QueryableBenchmarkEvaluator
from naskit import NASBenchDataSource
from naskit import VisionTask


def build_components():
    search_space = NASBenchSearchSpace()
    datasource = NASBenchDataSource(
        path='./data',
        dataset=NASBenchDataSource.Dataset.NASBENCH_101,
        autoload=True
    )
    task = VisionTask(id=12, version=1, name='tutorial-nb101',
                      datasource=datasource,
                      search_space=search_space,
                      nas_epochs=1)
    evaluator = QueryableBenchmarkEvaluator()
    optimizer = RandomSearch(invalid_arch_tolerance=5)
    controller = NASController(search_algorithm=optimizer,
                               evaluation_strategy=evaluator,
                               visualize_candidates=False)
    return controller, task


def main():
    controller, task = build_components()
    controller.run(task)


if __name__ == '__main__':
    main()
