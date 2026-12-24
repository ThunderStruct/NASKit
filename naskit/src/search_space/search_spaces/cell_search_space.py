from copy import deepcopy
from enum import Enum
import numpy as np
from ..operations.functional_operations import AlignConcat
from ...utilities.functional.graph_utils import predecessor_successor_lists
from ...utilities.functional.graph_utils import get_topological_orders
from ...utilities.functional.graph_utils import dag_is_rooted_tree
from ...utilities.metadata.search_space_metadata import SearchSpaceMetadata
from .base_search_space import BaseSearchSpace
from .base_search_space import InvalidArchitectureException
from ..model.network import Network
from ..operations.role_specific_operations import CellStem
from ..operations.role_specific_operations import OutputStem
from ..operations.role_specific_operations import InputStem


class CellSearchSpace(BaseSearchSpace):
    """
    Cell-based Search Space definition.

    Often called "Micro" Search Space in the literature (NASNet, ENAS, DARTS,
    etc.). Instead of searching for the entire network, we only search for its
    building blocks (the cells), which are then stacked to form the network.
    For example, 5 cells with a reduction at index 2:

        input -> normal -> normal -> reduction -> normal -> normal -> output

    There are 2 types of cells to search for:
        1. Normal cells, which maintain the resolution of the feature map
        2. Reduction cells, which reduce it

    All cells of the same type have the same topology and operations, but each
    has its own weights. This makes the search space a lot smaller than
    :class:`~MacroSearchSpace`, and its size does not depend on the depth of
    the network.

    Each cell is a small DAG:
        - Nodes 0 and 1 are the outputs of the previous 2 cells
        - Each of the remaining `nodes_per_cell` nodes applies an operation to \
        2 of the nodes before it
        - The output is the concatenation of all the nodes that were not used \
        by any other node in the cell
    """

    NUM_INPUTS = 2      # input nodes per cell, and inputs per intermediate node


    class CellType(Enum):
        NORMAL = 'normal'
        REDUCTION = 'reduction'


    def __init__(self, operations, num_cells=3, reduction_cell_indices=None,
                 nodes_per_cell=4, filter_count=16, encoding='cell'):
        """
        Args:
            operations (:obj:`list`): the operations to use in the cells. At \
            least one of them has to reduce the resolution if there are any \
            reduction cells
            num_cells (:obj:`int`): the number of cells to stack
            reduction_cell_indices (:obj:`list`, optional): which of the \
            stacked cells are reduction cells (none by default)
            nodes_per_cell (:obj:`int`): the number of operations in each cell
            filter_count (:obj:`int`): the number of channels that the first \
            cell's inputs are projected to. Doubled at every reduction cell
            encoding (:obj:`str`): encoding type
        """
        assert num_cells > 0 and nodes_per_cell > 0, (
            'There must be at least 1 cell, and 1 node in each cell'
        )

        self.num_cells = num_cells
        self.nodes_per_cell = nodes_per_cell
        self.filter_count = filter_count
        self.reduction_cell_indices = sorted(set(reduction_cell_indices or []))
        self.cell_size = CellSearchSpace.NUM_INPUTS + nodes_per_cell

        for idx in self.reduction_cell_indices:
            if idx < 0 or idx >= num_cells:
                raise ValueError(
                    f'Invalid reduction cell index {idx} for {num_cells} cells'
                )

        # all the vertices in the stacked network, including the 2 stems
        super(CellSearchSpace, self).__init__(num_cells * self.cell_size + 2,
                                              operations,
                                              encoding)


    @property
    def cell_types(self):
        """
        Which cell types to search for; there is no point in searching for a
        type that is not in the network
        """
        types = []
        if len(self.reduction_cell_indices) < self.num_cells:
            types.append(CellSearchSpace.CellType.NORMAL)
        if self.reduction_cell_indices:
            types.append(CellSearchSpace.CellType.REDUCTION)

        return types


    @property
    def metadata(self):
        params = super(CellSearchSpace, self).metadata.params

        return SearchSpaceMetadata(
            **params,
            num_cells=self.num_cells,
            reduction_cell_indices=self.reduction_cell_indices,
            nodes_per_cell=self.nodes_per_cell,
            filter_count=self.filter_count
        )


    def _get_cell_shapes(self, in_shape):
        """
        Calculates the input shape of each cell in the network.

        This is only possible as :class:`~CellStem` pins the shape at the start
        of every cell. Knowing all of them prior to sampling is what allows us
        to pick operations that are valid wherever the cell is repeated.

        Args:
            in_shape (:obj:`tuple`): the network's input shape (BxCxHxW)
        Returns:
            :obj:`list`: list of (:class:`~CellType`, shape) tuples, in order
        """
        batch_size, _, height, width = in_shape
        channels = self.filter_count
        cell_shapes = []

        for idx in range(self.num_cells):
            if idx not in self.reduction_cell_indices:
                cell_shapes.append((CellSearchSpace.CellType.NORMAL,
                                    (batch_size, channels, height, width)))
                continue

            # half the resolution, double the channels
            channels *= 2
            cell_shapes.append((CellSearchSpace.CellType.REDUCTION,
                                (batch_size, channels, height, width)))
            height, width = max(height // 2, 1), max(width // 2, 1)

        return cell_shapes


    def _generate_topology(self, cell_type, selector=None):
        """
        Samples the topology of a cell. Each intermediate node is connected to
        2 different nodes out of the ones before it.

        Unlike macro topologies, there are no constraints to enforce
        afterwards. The first intermediate node only has the 2 input nodes to
        choose from, so both are always used, and any node that is left without
        an output is a part of the cell's output.

        Returns:
            :class:`numpy.ndarray`: the cell's adjacency matrix
        """
        adj_matrix = np.zeros((self.cell_size, self.cell_size), dtype=int)

        for op_idx in range(CellSearchSpace.NUM_INPUTS, self.cell_size):
            for conn_idx in range(CellSearchSpace.NUM_INPUTS):
                source = self._select_choice(
                    choice_id=(f'cell.{cell_type.value}.node.{op_idx}.'
                               f'input.{conn_idx}'),
                    choices=[i for i in range(op_idx) \
                             if adj_matrix[i][op_idx] == 0],
                    context={'node': op_idx, 'cell_type': cell_type.value},
                    selector=selector
                )
                adj_matrix[source][op_idx] = 1

        return adj_matrix


    def _resolution_is_valid(self, cell_type, cell_shape, in_shape, out_shape):
        """
        Checks an operation's output resolution against the type of the cell.

        In reduction cells, any node that still has the resolution of the
        cell's inputs has to (at least) halve it. All other nodes must maintain
        it.
        """
        if cell_type == CellSearchSpace.CellType.REDUCTION \
        and in_shape[2:] == cell_shape[2:]:
            # +1 as padding could add an extra row/column
            return all(out_size < in_size and out_size <= in_size // 2 + 1 \
                       for out_size, in_size \
                       in zip(out_shape[2:], in_shape[2:]))

        return out_shape[2:] == in_shape[2:]


    def _get_shared_partials(self, cell_type, cell_shapes, in_shapes):
        """
        Filters the operations for the ones that are valid in *all* the cells
        that share this node.

        Args:
            cell_type (:class:`~CellType`): the type of the cell
            cell_shapes (:obj:`list`): the input shape of each of the cells
            in_shapes (:obj:`list`): the input shape of this node in each of \
            the cells
        Returns:
            :obj:`dict`: the valid partials (as they are in the first cell) \
            mapped to a list of their output shapes in each of the cells
        """
        shared = None
        for cell_shape, in_shape in zip(cell_shapes, in_shapes):
            # the shapes differ between cells, so they cannot be compared
            partials = {
                self._strip_shapes(partial): partial
                for partial in self._get_valid_partials(in_shape)
                if self._resolution_is_valid(cell_type, cell_shape, in_shape,
                                             partial.keywords['out_shape'])
            }

            if shared is None:
                shared = {op: [partial] for op, partial in partials.items()}
            else:
                shared = {op: [*prev, partials[op]] \
                          for op, prev in shared.items() if op in partials}

        return {
            partials[0]: [p.keywords['out_shape'] for p in partials] \
            for partials in shared.values()
        }


    def _assign_operations(self, cell_type, adj_matrix, in_shape,
                           selector=None, parent_operations=None,
                           mutation_idx=None):
        """
        Shape-aware operation assignment algorithm for a single cell.

        Same concept as :func:`~MacroSearchSpace._assign_operations`, with the
        exception that every node has a list of shapes rather than 1; one for
        each time the cell is repeated in the network.

        There is no need for DFS here. The nodes of a cell only take inputs
        from the ones before them, i.e. they are already in topological order.

        Args:
            cell_type (:class:`~CellType`): the type of the cell
            adj_matrix (:class:`numpy.ndarray`): the cell's adjacency matrix
            in_shape (:obj:`tuple`): the network's input shape (BxCxHxW)
            parent_operations (:obj:`list`, optional): the operations to \
            inherit (as long as they are valid)
            mutation_idx (:obj:`int`, optional): the node to be mutated
        Returns:
            :obj:`list`: the cell's operations (without shapes)
        """
        # cells that share the same input shape are identical
        cell_shapes = list(dict.fromkeys(
            shape for c_type, shape in self._get_cell_shapes(in_shape) \
            if c_type == cell_type
        ))

        pred, _ = predecessor_successor_lists(adj_matrix)
        topological_orders = get_topological_orders(pred=pred)

        # input nodes
        ops = [CellStem.get_partials(cell_shapes[0], cell_shapes[0])[0] \
               for _ in range(CellSearchSpace.NUM_INPUTS)]
        out_shapes = [cell_shapes for _ in ops]

        for op_idx in range(len(ops), len(adj_matrix)):
            # ------------------------------------------------------------------
            # Compute the input shape of this node in each of the cells
            in_shapes = [
                AlignConcat.compute_shape(shapes) \
                for shapes in zip(*[out_shapes[i] for i in pred[op_idx]])
            ]

            # ------------------------------------------------------------------
            # Filter given list of operations for validity based on the shapes
            # from the previous step
            valid_partials = self._get_shared_partials(cell_type, cell_shapes,
                                                       in_shapes)

            if len(valid_partials) == 0:
                raise InvalidArchitectureException(
                    code=2,
                    msg=f'Could not find a valid operation for one of the '
                        f'{cell_type.value} cell\'s nodes.'
                )

            # ------------------------------------------------------------------
            # Select one of the valid operations
            all_sampled = list(zip(ops, topological_orders))

            weights_dict = self._weigh_operations(
                list(valid_partials),
                topological_orders[op_idx],
                max(topological_orders),
                [ops[i] for i in pred[op_idx]],
                all_sampled,
                in_shapes[0]
            )

            parent_partial = None
            if parent_operations is not None:
                parent_partial = parent_operations[op_idx]

            chosen_partial = self._select_operation(
                choice_id=f'cell.{cell_type.value}.node.{op_idx}.operation',
                weights_dict=weights_dict,
                context={
                    'node': op_idx,
                    'cell_type': cell_type.value,
                    'in_shape': in_shapes[0],
                    'depth': topological_orders[op_idx],
                    'max_depth': max(topological_orders),
                    'predecessors': tuple(pred[op_idx]),
                    'sampled_operations': tuple(all_sampled),
                },
                selector=selector,
                parent_partial=parent_partial,
                is_mutated=op_idx == mutation_idx
            )

            ops.append(chosen_partial)
            out_shapes.append(valid_partials[chosen_partial])

        return [self._strip_shapes(op) for op in ops]


    def _stack_cells(self, cells, in_shape, out_shape, initial_op_id=0):
        """
        Stacks the cells to form the entire network.

        Args:
            cells (:obj:`dict`): each :class:`~CellType` mapped to its \
            (`adj_matrix`, `operations`) tuple
        Returns:
            :obj:`tuple`: the network's adjacency matrix and operations, same \
            as the ones sampled from :class:`~MacroSearchSpace`
        """
        ops = [InputStem.get_partials(in_shape)[0]]
        pred = [[]]     # input connections per vertex

        # output nodes of the previous 2 cells; there are none before the first
        # cell, so it gets the network's input twice
        prev_outputs = [[0], [0]]

        for cell_type, cell_shape in self._get_cell_shapes(in_shape):
            cell_adj, cell_ops = cells[cell_type]
            cell_pred, cell_succ = predecessor_successor_lists(cell_adj)
            offset = len(ops)

            for idx, cell_op in enumerate(cell_ops):
                if idx < CellSearchSpace.NUM_INPUTS:
                    inputs = prev_outputs[idx]
                else:
                    inputs = [offset + i for i in cell_pred[idx]]

                op_in_shape = AlignConcat.compute_shape(
                    [ops[i].keywords['out_shape'] for i in inputs]
                )

                if idx < CellSearchSpace.NUM_INPUTS:
                    partials = CellStem.get_partials(op_in_shape, cell_shape)
                else:
                    partials = [
                        partial for partial \
                        in cell_op.func.get_partials(op_in_shape) \
                        if self._partials_match(partial, cell_op)
                    ]

                ops.append(partials[0])
                pred.append(inputs)

            cell_outputs = [offset + idx for idx, conns \
                            in enumerate(cell_succ) if len(conns) == 0]
            prev_outputs = [prev_outputs[1], cell_outputs]

        last_shape = AlignConcat.compute_shape(
            [ops[i].keywords['out_shape'] for i in prev_outputs[1]]
        )
        ops.append(OutputStem.get_partials(last_shape, out_shape[1])[0])
        pred.append(prev_outputs[1])

        adj_matrix = np.zeros((len(ops), len(ops)), dtype=int)
        for op_idx, inputs in enumerate(pred):
            adj_matrix[inputs, op_idx] = 1
            ops[op_idx].keywords['id'] = initial_op_id + op_idx

        if not dag_is_rooted_tree(adj_matrix):
            raise InvalidArchitectureException(
                code=1,
                msg='Could not find a valid topology'
            )

        return adj_matrix, ops


    # --------------------------------------------------------------------------
    # Conforming to Base Search Space
    # --------------------------------------------------------------------------


    def compile(self, architecture, task_metadata):
        """Compile a sampled cell-based architecture into a Network."""
        adj_matrix, operations, _ = architecture
        model = Network()
        model.compile(adj_matrix, operations, task_metadata)
        return model


    def sample(self, in_shape, out_shape, max_attempts=10,
               initial_op_id=0, selector=None):
        """
        Randomly sample an architecture, which is accomplished through 3 steps:
            1. Generating a topology for each type of cell.
            2. Assigning operations to its nodes. These have to be valid in \
            every cell of that type, regardless of its depth in the network.
            3. Stacking the cells to form the network.

        Args:
            in_shape (:obj:`tuple`): the 4-dimensional input shape (BxCxHxW) \
            expected at the input node of the graph
            out_shape (:obj:`tuple`): the 2-dimensional output shape (BxN) \
            expected out of the output node of the graph
            max_attempts (:obj:`int`, optional): maximum number of attempts to \
            sample a valid architecture, after which the function raises \
            `InvalidArchitectureException` with `code=3`
            initial_op_id (:obj:`int`, optional): the starting operation ID

        Returns:
            :obj:`tuple`: a tuple comprising of the network's adjacency matrix \
            (:class:`np.ndarray`), its list of :class:`~PartialWrapper`-\
            encapsulated :class:`~BaseOperation` objects, and the cells that \
            it was stacked from (a dict of each :class:`~CellType` and its \
            own adjacency matrix and operations)
        """
        for _ in range(max_attempts):
            try:
                cells = {}
                for cell_type in self.cell_types:
                    # ----------------------------------------------------------
                    # Step 1: sample a topology
                    adj_matrix = self._generate_topology(cell_type,
                                                         selector=selector)

                    # ----------------------------------------------------------
                    # Step 2: sample random valid operations
                    ops = self._assign_operations(cell_type,
                                                  adj_matrix,
                                                  in_shape,
                                                  selector=selector)
                    cells[cell_type] = (adj_matrix, ops)

                # --------------------------------------------------------------
                # Step 3: stack the cells
                return (*self._stack_cells(cells, in_shape, out_shape,
                                           initial_op_id=initial_op_id), cells)
            except InvalidArchitectureException as e:
                if e.code in [1, 2]:
                    # invalid topology, or no valid operation for a node
                    continue
                raise e

        exc_msg = f'Could not find a valid architecture in {max_attempts} '
        exc_msg += 'attempts!'
        raise InvalidArchitectureException(code=3, msg=exc_msg)


    def mutate(self, parent, in_shape, out_shape, max_attempts=10,
               initial_op_id=0, selector=None):
        """
        Sample a valid one-step neighbor of a cell-based architecture; either
        by changing 1 operation or 1 connection in 1 of its cells. The change
        applies to all the cells of that type.
        """
        if not isinstance(parent, tuple) or len(parent) != 3:
            raise ValueError('Parent must be an (adjacency, operations, cells) '
                             'tuple')

        # the first intermediate node can only be connected to the 2 inputs
        first_op = CellSearchSpace.NUM_INPUTS
        mutation_types = ['operation']
        if self.nodes_per_cell > 1:
            mutation_types.append('topology')

        for attempt in range(max_attempts):
            cells = deepcopy(parent[2])
            context = {'attempt': attempt}

            cell_type = self._select_choice(
                choice_id='mutation.cell',
                choices=self.cell_types,
                context=context,
                selector=selector
            )
            mutation_type = self._select_choice(
                choice_id='mutation.type',
                choices=mutation_types,
                context=context,
                selector=selector
            )

            adj_matrix, parent_operations = cells[cell_type]
            mutation_idx = None

            if mutation_type == 'topology':
                # replace one of the node's inputs
                op_idx = self._select_choice(
                    choice_id='mutation.topology.node',
                    choices=range(first_op + 1, self.cell_size),
                    context=context,
                    selector=selector
                )
                removed, added = [
                    self._select_choice(
                        choice_id=f'mutation.topology.{name}',
                        choices=[i for i in range(op_idx) \
                                 if adj_matrix[i][op_idx] == edge],
                        context=context,
                        selector=selector
                    ) for name, edge in [('removed', 1), ('added', 0)]
                ]
                adj_matrix[removed][op_idx] = 0
                adj_matrix[added][op_idx] = 1
            else:
                mutation_idx = self._select_choice(
                    choice_id='mutation.operation.node',
                    choices=range(first_op, self.cell_size),
                    context=context,
                    selector=selector
                )

            try:
                operations = self._assign_operations(
                    cell_type,
                    adj_matrix,
                    in_shape,
                    selector=selector,
                    parent_operations=parent_operations,
                    mutation_idx=mutation_idx
                )
                cells[cell_type] = (adj_matrix, operations)

                return (*self._stack_cells(cells, in_shape, out_shape,
                                           initial_op_id=initial_op_id), cells)
            except InvalidArchitectureException as e:
                if e.code in [1, 2]:
                    continue
                raise e

        exc_msg = f'Could not mutate a valid architecture in {max_attempts} '
        exc_msg += 'attempts!'
        raise InvalidArchitectureException(code=3, msg=exc_msg)


    def crossover(self, parents, in_shape, out_shape, max_attempts=10,
                  initial_op_id=0, selector=None):
        """
        Combine 2 parent architectures into a valid child. Every node in the
        child's cells comes from one of the parents, along with its input
        connections. The operations that no longer fit are resampled.
        """
        first_cells, second_cells = [parent[2] for parent in parents]

        for attempt in range(max_attempts):
            try:
                cells = {}
                for cell_type in self.cell_types:
                    adj_matrix, parent_operations = \
                        deepcopy(first_cells[cell_type])
                    second_adj, second_ops = second_cells[cell_type]

                    for op_idx in range(CellSearchSpace.NUM_INPUTS,
                                        self.cell_size):
                        parent_idx = self._select_choice(
                            choice_id=(f'crossover.{cell_type.value}.'
                                       f'node.{op_idx}'),
                            choices=[0, 1],
                            context={'node': op_idx, 'attempt': attempt},
                            selector=selector
                        )
                        if parent_idx == 1:
                            adj_matrix[:, op_idx] = second_adj[:, op_idx]
                            parent_operations[op_idx] = second_ops[op_idx]

                    operations = self._assign_operations(
                        cell_type,
                        adj_matrix,
                        in_shape,
                        selector=selector,
                        parent_operations=parent_operations
                    )
                    cells[cell_type] = (adj_matrix, operations)

                return (*self._stack_cells(cells, in_shape, out_shape,
                                           initial_op_id=initial_op_id), cells)
            except InvalidArchitectureException as e:
                if e.code in [1, 2]:
                    continue
                raise e

        exc_msg = f'Could not cross over a valid architecture in {max_attempts}'
        exc_msg += ' attempts!'
        raise InvalidArchitectureException(code=3, msg=exc_msg)
