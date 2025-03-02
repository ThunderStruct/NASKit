import numpy as np

from src.search_space.operations import *
from src.utilities.functional.graph_utils import predecessor_successor_lists, dag_is_rooted_tree, trim_isolate_nodes, get_topological_orders
from src.search_space.operations.role_specific_operations import InputStem, OutputStem
from src.search_space.operations.functional_operations import AlignConcat
from src.search_space.search_spaces.macro_search_space import MacroSearchSpace

OPS = [
    Conv2d,
    SepConv2d,
    DilatedConv2d,
    Identity,

    MaxPool2d,
    AvgPool2d,
    # GlobalAvgPool2d,  # Not used since it flattens spatial dims
    TransformChannels,
    ReduceResolution,
    StridedConv2d,
    StridedSepConv,

    BatchNormalization,
    LayerNormalization,
    GroupNormalization,
    InstanceNormalization,
    Dropout,

    ReLU,
    Swish,
    HSwish,
    LeakyReLU,
]


ss = MacroSearchSpace(
    operations=OPS,
    num_vertices=7,
    encoding='graph'
)

print(ss.random_sample(in_shape=(64, 3, 32, 32), out_shape=(64, 10)))

exit()
def generate_topology(num_vertices):
    # MULTI-BRANCH TOPOLOGY
    # ----------------------------------------------------------------------
    # Step 1: sample random topology
    adj_matrix = np.random.choice([0, 1],
                                    # for non-uniform prob: p=[0.7, 0.3])
                                    size=(num_vertices,
                                        num_vertices))
    
    # ----------------------------------------------------------------------
    # Step 2: Ensure graph is acyclic (upper triangular matrix)
    # ensure no self-connections / prevent cycles
    adj_matrix = np.triu(adj_matrix, 1)

    # ----------------------------------------------------------------------
    # Step 3: compute precessor & successor lists
    pred, succ = predecessor_successor_lists(adj_matrix)

    # ----------------------------------------------------------------------
    # Step 4: establish intermediary connections (if needed)
    in_idx = 0
    out_idx = len(adj_matrix) - 1

    for op_idx, conns in enumerate(pred):
        if op_idx == in_idx or op_idx == out_idx:
            # skip input/output stems
            continue

        # Step 4.a
        elif len(conns) == 0 and len(succ[op_idx]) > 0:
            # has outputs but no inputs; connect to the input stem
            pred[op_idx].append(in_idx)
            succ[in_idx].append(op_idx)
            adj_matrix[in_idx][op_idx] = adj_matrix[op_idx][in_idx] = 1

        # Step 4.b
        elif len(conns) > 0 and len(succ[op_idx]) == 0:
            # has inputs but no outputs; connect to output stem
            pred[out_idx].append(op_idx)
            succ[op_idx].append(out_idx)
            adj_matrix[out_idx][op_idx] = adj_matrix[op_idx][out_idx] = 1

    # ----------------------------------------------------------------------
    # Step 5: trim isolates/degree zero nodes (if any exist)
    adj_matrix = trim_isolate_nodes(adj_matrix)

    return adj_matrix


def assign_operations(adj_matrix, operations, in_shape, out_shape):
    """
    Minimal version of operation assignment for a neural network architecture.
    
    Args:
        adj_matrix: Adjacency matrix of the architecture
        operations: List of operation classes to choose from
        in_shape: Input shape for the network
        out_shape: Expected output shape for the network
        
    Returns:
        list: List of assigned operations for each node
    """
    num_vertices = len(adj_matrix)
    pred, succ = predecessor_successor_lists(adj_matrix)
    
    # Initialize operations list
    ops = [None for _ in range(num_vertices)]
    
    # Set input stem
    ops[0] = InputStem.get_partials(in_shape)[0]
    
    # Find output node (should be the last node)
    out_idx = num_vertices - 1
    
    # DFS to assign operations
    shape_cache = {}
    
    def dfs_assign(op_idx):
        """Traverse the DAG using DFS to assign operations"""
        if ops[op_idx] is not None:
            # Already assigned
            return ops[op_idx].keywords['out_shape']
        
        # Determine input shape
        if len(pred[op_idx]) == 1:
            # Single input
            in_shape = dfs_assign(pred[op_idx][0])
        else:
            # Multiple inputs (concatenation)
            all_inputs = [dfs_assign(conn) for conn in pred[op_idx]]
            in_shape = AlignConcat.compute_shape(all_inputs)
        
        # Assign operation
        if op_idx == out_idx:
            # Output layer
            ops[op_idx] = OutputStem.get_partials(in_shape, out_shape[1])[0]
        else:
            # Regular layer - collect valid operations
            valid_partials = []
            for op in operations:
                try:
                    valid_partials.extend(op.get_partials(in_shape))
                except:
                    # Skip operations that don't work with this shape
                    continue
            
            if not valid_partials:
                # No valid operations found
                raise ValueError(f"No valid operations for node {op_idx} with input shape {in_shape}")
            
            # Randomly select an operation
            ops[op_idx] = np.random.choice(valid_partials)
        
        return ops[op_idx].keywords['out_shape']
    
    # Start DFS from output node
    dfs_assign(out_idx)
    
    return ops


# Example usage:
adj_matrix = generate_topology(7)
print(adj_matrix)
#ops = assign_operations(adj_matrix, OPS, (1, 3, 32, 32), (1, 10))

#print(ops) 