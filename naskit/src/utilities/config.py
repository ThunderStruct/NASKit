""" Static Global Configuration
"""

class Config:

    # BASE_PATH = ''
    BASE_PATH = './naskit/results/'

    EXPERIMENT_NAME = 'ext'

    MOUNT_GDRIVE = False

    DATASET_DOWNLOAD_MIRRORS = {
        'CIFAR10': (
            'https://huggingface.co/datasets/'
            'ThunderStruct/CIFAR/resolve/main/'
            'cifar-10-python.tar.gz'
        ),
        'CIFAR100': (
            'https://huggingface.co/datasets/'
            'ThunderStruct/CIFAR/resolve/main/'
            'cifar-100-python.tar.gz'
        )
    }
    
    # Benchmark download configuration
    BENCHMARK_DOWNLOAD_DIR = './data/benchmarks'
    BENCHMARK_CACHE_DIR = './data/benchmarks/cache'
    
    # Auto-download benchmarks on first use
    AUTO_DOWNLOAD_BENCHMARKS = True
