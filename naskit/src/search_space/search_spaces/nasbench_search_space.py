import numpy as np
from .macro_search_space import MacroSearchSpace
from ..operations.nasbench_ops import NASBenchConv1x1
from ..operations.nasbench_ops import NASBenchConv3x3
from ..operations.nasbench_ops import NASBenchMaxPool3x3
from ...queryable_benchmarks.nasbench import adapter
from ...utilities.functional.graph_utils import dag_is_rooted_tree


class NASBenchSearchSpace(MacroSearchSpace):
    """
    Macro search space constrained to NASBench-101 validity.

    Ensures sampled topologies adhere to NASBench rules:

    - 7 vertices (including input/output)
    - Allowed ops: conv1x1, conv3x3, maxpool3x3
    - Edge count <= max_edges (default 9)
    - Valid NASBench ModelSpec (via nasbenchapi)
    """

    def __init__(self, num_vertices=7, operations=None, max_edges=9,
                 encoding='graph'):
        """
        Args:
            num_vertices (:obj:`int`): number of vertices (fixed to 7 for NB101)
            operations (:obj:`list`): allowed ops; defaults to NASBench ops
            max_edges (:obj:`int`): max edges allowed by NASBench-101
            encoding (:obj:`str`): encoding type
        """
        ops = operations or [NASBenchConv1x1,
                             NASBenchConv3x3,
                             NASBenchMaxPool3x3]
        super(NASBenchSearchSpace, self).__init__(num_vertices=num_vertices,
                                                  operations=ops,
                                                  encoding=encoding)
        self.max_edges = max_edges

    def _op_token(self, op_partial):
        name = None
        if hasattr(op_partial, 'func'):
            name = op_partial.func.__name__
        elif hasattr(op_partial, '__name__'):
            name = op_partial.__name__
        else:
            name = type(op_partial).__name__

        lname = name.lower()
        if 'inputstem' in lname:
            return adapter.INPUT
        if 'outputstem' in lname:
            return adapter.OUTPUT
        if 'conv1x1' in lname:
            return adapter.CONV1X1
        if 'conv3x3' in lname:
            return adapter.CONV3X3
        if 'pool' in lname:
            return adapter.MAXPOOL3X3
        return name

    def _enforce_topology_constraints(self, adj_matrix, selector=None):
        adj_matrix = super()._enforce_topology_constraints(
            adj_matrix,
            selector=selector
        )

        while np.sum(adj_matrix) > self.max_edges:
            removable_edges = []
            for source, target in zip(*np.where(adj_matrix == 1)):
                candidate = adj_matrix.copy()
                candidate[source][target] = 0
                if dag_is_rooted_tree(candidate):
                    removable_edges.append((source, target))

            if not removable_edges:
                break

            source, target = self._select_choice(
                choice_id='nasbench.topology.edge.remove',
                choices=removable_edges,
                context={
                    'edge_count': int(np.sum(adj_matrix)),
                    'max_edges': self.max_edges,
                },
                selector=selector
            )
            adj_matrix[source][target] = 0

        return adj_matrix

    def _architecture_is_valid(self, adj_matrix, operations):
        if np.sum(adj_matrix) > self.max_edges:
            return False

        tokens = [self._op_token(op) for op in operations]
        try:
            adapter.tuple_to_model_spec(np.array(adj_matrix), tokens)
            return True
        except Exception:
            return False
