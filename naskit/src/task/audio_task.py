from .base_task import BaseTask


class AudioTask(BaseTask):
    """
    Skeleton for an audio modality task.
    Not implemented in NASKit v1; provided for API completeness.
    """

    _MODALITY = 'Audio'

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def loaders(self):
        raise NotImplementedError('AudioTask is a placeholder in NASKit. '
                                  'Use VisionTask or extend in a fork.')

