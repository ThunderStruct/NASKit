from .vision_datasource import VisionDataSource
from ..utilities.logger import Logger
from enum import Enum


class NASBenchDataSource(VisionDataSource):

    class Dataset(Enum):
        NASBENCH_101 = ('101', 'cifar10')

        def __init__(self, benchmark, benchmark_dataset):
            self.benchmark = benchmark
            self.benchmark_dataset = benchmark_dataset


    def __init__(self, path, dataset=None, transform=None, num_workers=4,
                 autoload=False, train_data=None, val_data=None,
                 segment_size=None, segment_idx=None):
        self.benchmark = None
        super(NASBenchDataSource, self).__init__(
            path=path,
            dataset=dataset,
            transform=transform,
            num_workers=num_workers,
            autoload=autoload,
            train_data=train_data,
            val_data=val_data,
            segment_size=segment_size,
            segment_idx=segment_idx
        )


    def load(self):
        if self.benchmark is not None:
            return

        try:
            from nasbenchapi import load_benchmark
        except ImportError as e:
            raise ImportError(
                'NASBench dependencies are not installed. '
                'Install with `pip install nasbenchapi`.'
            ) from e

        Logger.info('Loading NASBench dataset...')
        self.benchmark = load_benchmark(
            benchmark=self.dataset.benchmark,
            data_path=self.path,
            download=True
        )
        Logger.success('NASBench dataset loaded successfully')


    def query(self, architecture, **kwargs):
        kwargs.setdefault('dataset', self.dataset.benchmark_dataset)
        return self.benchmark.query(architecture, **kwargs)


    def contains(self, architecture):
        return self.benchmark.exists(
            dataset=self.dataset.benchmark_dataset,
            arch=architecture
        )


    @property
    def dataset_info(self):
        try:
            from nasbenchapi import get_dataset_info
        except ImportError as e:
            raise ImportError(
                'NASBench dependencies are not installed. '
                'Install with `pip install nasbenchapi`.'
            ) from e

        return get_dataset_info(
            benchmark=self.dataset.benchmark,
            dataset=self.dataset.benchmark_dataset
        )


    @property
    def classes(self):
        return list(range(self.dataset_info.num_classes))


    @property
    def in_shape(self):
        return self.dataset_info.input_shape


    @property
    def num_classes(self):
        return self.dataset_info.num_classes
