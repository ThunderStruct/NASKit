
class Spec:
    """
    A specification defining a neural architecture.
    Comprises of an adjacency matrix and a list of operations.
    """

    def __init__(self, adj_matrix, operations):
        self.adj_matrix = adj_matrix
        self.operations = operations

    def __str__(self):
        return f"Spec(adj_matrix={self.adj_matrix}, operations={self.operations})"

    def __repr__(self):
        return self.__str__()