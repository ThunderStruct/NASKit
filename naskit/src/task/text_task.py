from .base_task import BaseTask


class TextTask(BaseTask):
    """
    Skeleton for a text modality task.
    Not implemented in NASKit v1; provided for API completeness.
    """

    _MODALITY = 'Text'

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def loaders(self):
        raise NotImplementedError('TextTask is a placeholder in NASKit. '
                                  'Use VisionTask or extend in a fork.')

