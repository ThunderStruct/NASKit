from copy import deepcopy
import numpy as np
from ..operations.functional_operations import AlignConcat
from ...utilities.functional.graph_utils import predecessor_successor_lists
from ...utilities.functional.graph_utils import trim_isolate_nodes
from ...utilities.functional.graph_utils import get_topological_orders
from .base_search_space import BaseSearchSpace
from ..model.network import Network
from ..operations.role_specific_operations import OutputStem
from ..operations.role_specific_operations import InputStem
from ...utilities.functional.graph_utils import dag_is_rooted_tree
from .base_search_space import InvalidArchitectureException


class MacroSearchSpace(BaseSearchSpace):
    """
    Macro Search Space definition.

    Often called "Layer-Wise",  "Chain-Structured", or "Global" Search Space
    in the literature. This Search Space is expansive (therefore
    computationally expensive to optimize) as it contains all
    `num_vertices` x `num_vertices` DAG-represented architectures.

    Single-branch encoding is supported optionally for experimental purposes.
    """

    def __init__(self, num_vertices, operations, encoding='graph'):
        super(MacroSearchSpace, self).__init__(num_vertices, operations,
                                               encoding)

    # [DEPRECATED]
    # def __enforce_architecture_connectivity(self, dag, num_vertices):
    #     # check if a path exists from node 0 to node `num_vertices - 1`
    #     if not nx.has_path(dag, source=0, target=num_vertices - 1):

    #         max_mid_nodes = 1  # maximum intermediate nodes from input to
    #                            # output

    #         for i in range(max_mid_nodes):
    #             mid_node = num_vertices + i
    #             dag.add_node(mid_node)
    #             dag.add_edge(0, mid_node)
    #             dag.add_edge(mid_node, num_vertices - 1)

    #     return dag

    def _enforce_topology_constraints(self, adj_matrix, selector=None):
        """Apply the structural constraints of the macro search space."""
        adj_matrix = np.triu(np.array(adj_matrix, dtype=int), 1)

        pred, succ = predecessor_successor_lists(adj_matrix)
        in_idx = 0
        out_idx = len(adj_matrix) - 1

        for op_idx, conns in enumerate(pred):
            if op_idx == in_idx or op_idx == out_idx:
                continue
            elif len(conns) == 0 and len(succ[op_idx]) > 0:
                pred[op_idx].append(in_idx)
                succ[in_idx].append(op_idx)
                adj_matrix[in_idx][op_idx] = 1
            elif len(conns) > 0 and len(succ[op_idx]) == 0:
                pred[out_idx].append(op_idx)
                succ[op_idx].append(out_idx)
                adj_matrix[op_idx][out_idx] = 1

        adj_matrix = trim_isolate_nodes(adj_matrix)
        if dag_is_rooted_tree(adj_matrix):
            return adj_matrix

        raise InvalidArchitectureException(
            code=1,
            msg='Could not find a valid topology'
        )

    def _generate_topology(self, num_vertices, selector=None):
        """
        This function implements an algorithm that ensures sampling DNN
        topologies in deterministic time. The following constraints were
        inferred through trial-and-error, and may need further graph-theoretic
        or experimental (unit-testing) validation to ensure that edge-cases
        are covered.

        The sampling algorithm comprises of the following steps:

            1. Generate a random n*n binary adjacency matrix.
            2. Ensure the graph's adjacency matrix is an upper-triangular \
            matrix (acyclic; i.e. represents a DAG).
            3. Compute the predecessor/successor lists.
            4. Intermediary connection checks: for any node i
                a) if |pred[i]| > 0 and |succ[i]| == 0 (i.e. has inputs, but \
                no outputs), force connect node i to the output node.
                b) if |pred[i]| == 0 and |succ[i]| > 0 (i.e. has no inputs, \
                but has outputs), force connect node i to the input node.
            3. Adjacency matrix has no isolates (0-column/rows; degree 0 nodes).
            4. The sampled DAG is a rooted-tree \
            (see :func:`~dag_is_rooted_tree()`).

        Args:
            num_vertices (:obj:`int`): the number of vertices in the generated \
            topology
            base_topology (:class:`numpy.ndarray`, optional): an optional \
            base adjacency matrix to be extended. If `None` is given, sample \
            from scratch
        """

        # SINGLE BRANCH TOPOLOGY
        if self.encoding == 'single-branch':
            adj_matrix = np.zeros((num_vertices,
                                   num_vertices), dtype=int)

            for i in range(num_vertices - 1):
                # sequential path from node 0 to node num_vertices-1
                adj_matrix[i, i + 1] = 1


            return adj_matrix

        # MULTI-BRANCH TOPOLOGY
        # ----------------------------------------------------------------------
        # Step 1: sample random topology
        selector = self._resolve_selector(selector)
        if selector is None:
            adj_matrix = np.random.choice(
                [0, 1],
                # for non-uniform prob: p=[0.7, 0.3])
                size=(num_vertices, num_vertices)
            )
        else:
            adj_matrix = np.zeros((num_vertices, num_vertices), dtype=int)
            for source in range(num_vertices):
                for target in range(source + 1, num_vertices):
                    adj_matrix[source][target] = self._select_choice(
                        choice_id=f'topology.edge.{source}.{target}',
                        choices=[0, 1],
                        weights=[0.5, 0.5],
                        context={
                            'source': source,
                            'target': target,
                            'num_vertices': num_vertices,
                        },
                        selector=selector
                    )


        return self._enforce_topology_constraints(
            adj_matrix,
            selector=selector
        )


    def _assign_operations(self, adj_matrix,
                           in_stem_shape, out_stem_shape,
                           initial_op_id=0, selector=None,
                           parent_operations=None, mutation_idx=None):
        """
        Shape-aware operation assignment algorithm.

        This fuction takes an architecture as an adjacency matrix + input/output
        shapes, and assigns valid operations for all nodes.

        This function is used for both the initial sample and the extension of
        the network.

        We use DFS to propagate feature shapes across the graph and
        find valid operations/hyperparameters (e.g. too many reduction ops
        could yield a (0x0) output, etc.). Additionally, concatenation is also
        applied where applicable.


        """

        num_vertices = len(adj_matrix)
        pred, succ = predecessor_successor_lists(adj_matrix)

        # set defaults
        ops = [None for _ in range(num_vertices)]
        id_tracker = initial_op_id

        # initial sample
        ops[0] = InputStem.get_partials(in_stem_shape)[0]
        ops[0].keywords['id'] = id_tracker
        id_tracker += 1

        # compute topological order
        topological_orders = get_topological_orders(pred=pred)

        # find output node idx
        out_idx = num_vertices - 1  # default output idx
        for idx, s_list in enumerate(succ):
            if len(s_list) == 0:
                # output node found; 0 successors
                out_idx = idx
                break

        def dfs_partials(op_idx):
            """Traverse the generated DAG using DFS to infer the operations'
            valid hyperparameters
            """

            nonlocal id_tracker

            if ops[op_idx] is not None:
                # memoized shape
                return ops[op_idx].keywords['out_shape']

            #-------------------------------------------------------------------
            # Compute the input shape to the operation at op_idx.
            # Recursively calculated by propagating back to the input layer

            if len(pred[op_idx]) == 1:
                # single input to op_idx
                in_shape = dfs_partials(pred[op_idx][0])
            else:
                # multi inputs to op_idx
                all_inputs = [dfs_partials(conn) for conn in pred[op_idx]]
                in_shape = AlignConcat.compute_shape(all_inputs)

            #-------------------------------------------------------------------
            # Filter given list of operations for validity based on the in_shape
            # from the previous step

            if op_idx == out_idx:
                # output layer; no need to filter or randomly assign operations
                ops[op_idx] = OutputStem.get_partials(in_shape,
                                                      out_stem_shape[1])[0]
            else:
                # filter operations for validity
                valid_partials = self._get_valid_partials(in_shape)

                if len(valid_partials) == 0:
                    # will be caught internally on the search space level,
                    # this is the cleanest approach to exit the recursive
                    # control flow
                    exc_msg = 'Could not find a valid operation for one of the'
                    exc_msg += ' graph\'s vertices.'
                    raise InvalidArchitectureException(code=2,
                                                       msg=exc_msg)

                # get weights for valid operations' subset
                all_sampled = [(op, depth) \
                               for op, depth in zip(ops, topological_orders) \
                               if op is not None]

                weights_dict = self._weigh_operations(
                    valid_partials,
                    topological_orders[op_idx],
                    max(topological_orders),
                    [ops[i] for i in pred[op_idx]],
                    all_sampled,
                    in_shape
                )

                # [DEPRECATED]
                # if self._operation_weights_hook is not None and False:
                #     weights_dict = self.\
                #     _operation_weights_hook(valid_partials)
                # else:
                #     # defaults to uniform weights across op. groups
                #     weights_dict = self._uniform_operation_weights(
                #         valid_partials
                #     )

                # # the operation-weights' calculation does not guarantee order
                # ordered_w = []
                # for partial in valid_partials:
                #     ordered_w.append(weights_dict[partial])

                # # normalize weights
                # partial_probs = [w / sum(ordered_w) for w in ordered_w]

                parent_partial = None
                if parent_operations is not None:
                    parent_partial = parent_operations[op_idx]

                context = {
                    'node': op_idx,
                    'in_shape': in_shape,
                    'depth': topological_orders[op_idx],
                    'max_depth': max(topological_orders),
                    'predecessors': tuple(pred[op_idx]),
                    'sampled_operations': tuple(all_sampled),
                }
                chosen_partial = self._select_operation(
                    choice_id=f'operation.node.{op_idx}',
                    weights_dict=weights_dict,
                    context=context,
                    selector=selector,
                    parent_partial=parent_partial,
                    is_mutated=op_idx == mutation_idx
                )

                ops[op_idx] = deepcopy(chosen_partial)

            if 'id' not in ops[op_idx].keywords:
                ops[op_idx].keywords['id'] = id_tracker
                id_tracker += 1

            return ops[op_idx].keywords['out_shape']

        dfs_partials(out_idx)  # populate ops list

        return ops


    # --------------------------------------------------------------------------
    # Conforming to Base Search Space
    # --------------------------------------------------------------------------


    def _architecture_is_valid(self, adj_matrix, operations):
        return dag_is_rooted_tree(adj_matrix)

    def compile(self, architecture, task_metadata):
        """Compile a sampled macro architecture into a Network."""
        adj_matrix, operations = architecture
        model = Network()
        model.compile(adj_matrix, operations, task_metadata)
        return model

    def sample(self, in_shape, out_shape, max_attempts=10,
               initial_op_id=0, selector=None):
        """
        Randomly sample an architecture (a DAG + list of uncompiled operations),
        ensuring that:

            1. The graph's adjacency matrix is an upper-triangular matrix (\
            directed and acyclic; i.e. represents a DAG)
            2. The sampled DAG is a rooted-tree \
            (see :func:`~dag_is_rooted_tree()`)
            3. Adjacency matrix has no isolates (0-column/rows)
            4. Has a valid respective list of operations/nodes

        This is accomplished through 2 overarching steps:
            1. Generating a valid DNN graph topology.
            2. Assigning valid operations (that conform to the propagated \
            feature map sizes) to each node in the graph.

        Author's note/anecdote: upon inspection of NASLib and other existing
        open-source NAS frameworks (primarily to study the inner-workings of
        NAS), I found that the sampling of architectures was somewhat lacking.
        Either blanket padding was used to maintain consistent feature map
        dimensinos was used, or brute-forcing was employed to find valid
        architectures (e.g. by checking against queryable benchmarks
        [https://github.com/automl/NASLib/blob/8cb5d2ba1e29784de43039d9824c68\
        e88fb1a1da/naslib/search_spaces/nasbench101/graph.py#L210]). To
        overcome this issue, a deterministic sampling algorithm was developed
        to efficiently and effectively sample across the entire search space.

        Args:
            in_shape (:obj:`tuple`): the 4-dimensional input shape (BxCxHxW) \
            expected at the input node of the graph
            out_shape (:obj:`tuple`): the 2-dimensional output shape (BxN) \
            expected out of the output node of the graph
            max_attempts (:obj:`int`, optional): maximum number of attempts to \
            sample a valid architecture, after which the function raises \
            `InvalidArchitectureException` with `code=3`. One scenario this \
            would occur is if the majority of architectures in the search \
            space have been evaluated, or the given input/output shapes do not \
            fit with the given operations. This is a stochastic sampling \
            process and so this parameter is used to add tolerance to missed \
            generations. Exceptions raised are caught and handled on the NAS \
            level
            initial_op_id (:obj:`int`, optional): the starting operation ID \
            for this extension (recommended value is the \
            `max(o.id for o in supergraph) + 1`; if `None` is given, you may \
            use :func:`~BaseOperation.get_auto_id()`)

        Returns:
            :obj:`tuple`: a tuple comprising of an adjacency matrix \
            (:class:`np.ndarray`) and a list of :class:`~PartialWrapper`-\
            encapsulated :class:`~BaseOperation` objects (i.e. the layers in \
            the network)
        """
        for _ in range(max_attempts):
            # maximum attempts to find a valid architecture, otherwise raises
            # exception

            try:
                # --------------------------------------------------------------
                # Steps 1: sample a valid topology
                adj_matrix = self._generate_topology(
                    self.num_vertices,
                    selector=selector
                )

                # --------------------------------------------------------------
                # Step 2: sample random valid operations for the given topology
                ops = self._assign_operations(
                    adj_matrix,
                    in_shape,
                    out_shape,
                    initial_op_id=initial_op_id,
                    selector=selector
                )

                if not self._architecture_is_valid(adj_matrix, ops):
                    continue


            except InvalidArchitectureException as e:
                if e.code == 1:
                    # failed to establish a valid topology
                    continue
                elif e.code == 2:
                    # could not find a valid operation for one or more nodes
                    continue
                else:
                    raise e
            except Exception as e:
                raise e

            # valid architecture found - return tuple (adjacency, operations)
            return adj_matrix, ops

        exc_msg = f'Could not find a valid architecture in {max_attempts} '
        exc_msg += 'attempts!'

        raise InvalidArchitectureException(code=3,
                                           msg=exc_msg)

    def mutate(self, parent, in_shape, out_shape, max_attempts=10,
               initial_op_id=0, selector=None):
        """Sample a valid one-step neighbor of a macro architecture."""
        if not isinstance(parent, tuple) or len(parent) != 2:
            raise ValueError('Parent must be an (adjacency, operations) tuple')

        parent_adj, parent_operations = deepcopy(parent)
        parent_adj = np.array(parent_adj, dtype=int)

        if len(parent_adj) != len(parent_operations):
            raise ValueError('Parent topology and operations must align')

        mutation_types = []
        if len(parent_operations) > 2:
            # has more than just the input and output stems
            mutation_types.append('operation')
        if self.encoding != 'single-branch':
            mutation_types.append('topology')

        for attempt in range(max_attempts):
            try:
                mutation_type = self._select_choice(
                    choice_id='mutation.type',
                    choices=mutation_types,
                    context={'attempt': attempt},
                    selector=selector
                )

                mutation_idx = None
                adj_matrix = parent_adj.copy()

                if mutation_type == 'topology':
                    edge_choices = [
                        (source, target)
                        for source in range(len(adj_matrix))
                        for target in range(source + 1, len(adj_matrix))
                    ]
                    source, target = self._select_choice(
                        choice_id='mutation.topology.edge',
                        choices=edge_choices,
                        context={
                            'num_vertices': len(adj_matrix),
                            'attempt': attempt,
                        },
                        selector=selector
                    )
                    adj_matrix[source][target] = int(
                        not adj_matrix[source][target]
                    )
                    adj_matrix = self._enforce_topology_constraints(
                        adj_matrix,
                        selector=selector
                    )

                    if len(adj_matrix) != len(parent_operations):
                        continue
                    if np.array_equal(adj_matrix, parent_adj):
                        continue
                else:
                    mutation_idx = self._select_choice(
                        choice_id='mutation.operation.node',
                        choices=range(1, len(parent_operations) - 1),
                        context={
                            'num_vertices': len(parent_operations),
                            'attempt': attempt,
                        },
                        selector=selector
                    )

                operations = self._assign_operations(
                    adj_matrix,
                    in_shape,
                    out_shape,
                    initial_op_id=initial_op_id,
                    selector=selector,
                    parent_operations=parent_operations,
                    mutation_idx=mutation_idx
                )

                if not self._architecture_is_valid(adj_matrix, operations):
                    continue

                operation_changed = any(
                    not self._partials_match(first, second)
                    for first, second in zip(operations, parent_operations)
                )
                if np.array_equal(adj_matrix, parent_adj) and \
                not operation_changed:
                    continue

                return adj_matrix, operations
            except InvalidArchitectureException as exc:
                if exc.code in [1, 2]:
                    continue
                raise exc

        exc_msg = f'Could not mutate a valid architecture in {max_attempts} '
        exc_msg += 'attempts!'
        raise InvalidArchitectureException(code=3, msg=exc_msg)

    def crossover(self, parents, in_shape, out_shape, max_attempts=10,
                  initial_op_id=0, selector=None):
        """
        Combine 2 parent architectures into a valid child.

        Every node in the child comes from one of the parents, along with its
        input connections. The combination may not be valid as is, so it goes
        through the same steps as a new sample:

            1. The topology constraints are enforced (e.g. a node that is no \
            longer used by any other node gets connected to the output)
            2. The feature map shapes are propagated, and the operations that \
            no longer fit are resampled

        The child could still be identical to one of its parents, especially
        if they are similar.
        """
        (first_adj, first_ops), (second_adj, second_ops) = deepcopy(parents)

        # the number of vertices may differ (isolate nodes are trimmed), so
        # only the nodes that exist in both parents could be swapped
        num_shared = min(len(first_ops), len(second_ops)) - 1

        for attempt in range(max_attempts):
            adj_matrix = np.array(first_adj, dtype=int)
            parent_operations = list(first_ops)

            for op_idx in range(1, num_shared):
                parent_idx = self._select_choice(
                    choice_id=f'crossover.node.{op_idx}',
                    choices=[0, 1],
                    context={'node': op_idx, 'attempt': attempt},
                    selector=selector
                )
                if parent_idx == 1:
                    adj_matrix[:op_idx, op_idx] = second_adj[:op_idx, op_idx]
                    parent_operations[op_idx] = second_ops[op_idx]

            try:
                adj_matrix = self._enforce_topology_constraints(
                    adj_matrix,
                    selector=selector
                )
                if len(adj_matrix) != len(parent_operations):
                    continue

                operations = self._assign_operations(
                    adj_matrix,
                    in_shape,
                    out_shape,
                    initial_op_id=initial_op_id,
                    selector=selector,
                    parent_operations=parent_operations
                )

                if self._architecture_is_valid(adj_matrix, operations):
                    return adj_matrix, operations
            except InvalidArchitectureException as exc:
                if exc.code in [1, 2]:
                    continue
                raise exc

        exc_msg = f'Could not cross over a valid architecture in {max_attempts}'
        exc_msg += ' attempts!'
        raise InvalidArchitectureException(code=3, msg=exc_msg)
