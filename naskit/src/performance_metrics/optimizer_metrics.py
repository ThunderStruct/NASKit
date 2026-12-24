from ..utilities.functional.file_utils import ensure_dir
import pandas as pd
import os
from ..utilities.config import Config

class OptimizerMetrics:
    """
    The performance metrics of all evaluated models (collection of
    :class:`~ModelMetrics` objects)
    """

    def __init__(self):
        """
        """

        self.records = pd.DataFrame()


    def add_results(self, model_metadata):
        """
        """
        self.records = pd.concat([self.records, pd.DataFrame(model_metadata)],
                                 ignore_index=True)


    def model_exists(self, model):
        if self.records.empty:
            return False

        if 'model.wl_hash' in self.records:
            return model.wl_hash in self.records['model.wl_hash'].values

        if 'model_hash' in self.records:
            return hash(model) in self.records['model_hash'].values

        if 'model.model_hash' in self.records:
            return hash(model) in self.records['model.model_hash'].values

        return False


    def save(self, filename, dir='./nas_results/'):
        """
        """

        dir_path = os.path.join(Config.BASE_PATH, dir)
        full_path = os.path.join(dir_path, filename)

        ensure_dir(dir_path, True)

        self.records.to_csv(full_path)


    def __str__(self):
        return str(self.records)


    def __repr__(self):
        return str(self)

