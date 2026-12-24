class Candidate:
    """
    A model proposed by the optimizer, along with the budget it was given.

    The optimizer hands these out through :func:`~BaseOptimizer.ask`, and gets
    them back through :func:`~BaseOptimizer.tell` once they are evaluated.
    """

    def __init__(self, model, epochs, resumable=False):
        """
        Args:
            model (:class:`~Network`): the model to be evaluated
            epochs (:obj:`int`): the number of epochs to train the model for. \
            If the model is being resumed, these are *additional* epochs
            resumable (:obj:`bool`): whether or not to keep the training \
            state (e.g. Adam's moments) on the model, so that it could pick \
            up from where it left off if it is asked for again. Costs \
            additional memory for as long as the model is kept
        """

        self.model = model
        self.epochs = epochs
        self.resumable = resumable

        # a resumed model already holds the records of its previous rounds
        self.__prev_records = len(model.metrics.aggregate())


    @property
    def is_resumed(self):
        """
        Whether or not the model was already evaluated in a previous round
        """
        return self.__prev_records > 0


    @property
    def results(self):
        """
        Gets the metrics recorded since this candidate was proposed

        Returns:
            :obj:`list`: the aggregated epochs' metrics
        """
        return self.model.metrics.aggregate()[self.__prev_records:]


