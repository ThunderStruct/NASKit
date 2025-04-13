from .base_operation import BaseOperation

class AbstractOperation(BaseOperation):
    """
    Purely virtual class used to distinguish between the generic, sample-able
    operations and role-specific operations (primarily input/output stems).
    """

    def __init__(self, in_shape, out_shape, **kwargs):
        super(AbstractOperation, self).__init__(in_shape,
                                                out_shape,
                                                **kwargs)


