"""
Simple validation utilities for NASKit architectures.
"""

import numpy as np
from .functional.torch_utils import is_valid_shape
from .functional.graph_utils import predecessor_successor_lists, dag_is_rooted_tree, path_exists


def validate_topology(adj_matrix):
    """
    Validate a neural network topology based on its adjacency matrix.
    
    Args:
        adj_matrix: Adjacency matrix as numpy array
        
    Returns:
        bool: True if the topology is valid, False otherwise
    """
    # Use the existing dag_is_rooted_tree function which checks:
    # 1. Single-rooted
    # 2. Has no intermediary leaf nodes (single output)
    # 3. Has at least 1 path from root to output
    if not dag_is_rooted_tree(adj_matrix):
        return False
    
    # Get predecessor and successor lists
    pred, succ = predecessor_successor_lists(adj_matrix)
    
    # Check for isolated nodes
    for i in range(len(adj_matrix)):
        if len(pred[i]) == 0 and len(succ[i]) == 0:
            return False  # Isolated node
    
    # Check if the graph is connected (all nodes are reachable from input)
    # We know there's a path from input to output from dag_is_rooted_tree
    # but we need to check if all nodes are reachable
    
    # Assuming node 0 is input and last node is output
    input_node = 0
    
    # Check if all nodes have a path from input
    for i in range(1, len(adj_matrix)):
        if not path_exists(adj_matrix, input_node, i):
            return False
    
    return True


def validate_operations(adj_matrix, ops, in_shape):
    """
    Validate operations in a neural network architecture.
    
    Args:
        adj_matrix: Adjacency matrix
        ops: List of operations
        in_shape: Input shape for the network
        
    Returns:
        bool: True if all operations are valid, False otherwise
    """
    # Get predecessor and successor lists using the utility function
    pred, succ = predecessor_successor_lists(adj_matrix)
    
    # DFS to validate shapes
    shape_cache = {}
    
    def dfs_check_shape(op_idx):
        # Return cached result if available
        if op_idx in shape_cache:
            return shape_cache[op_idx]
        
        # Get current operation
        op = ops[op_idx]
        
        # Determine input shape
        if len(pred[op_idx]) == 0:
            # Input node
            curr_in_shape = in_shape
        elif len(pred[op_idx]) == 1:
            # Single input
            pred_idx = pred[op_idx][0]
            if not dfs_check_shape(pred_idx):
                return False
            curr_in_shape = shape_cache[pred_idx]
        else:
            # Multiple inputs (concatenation)
            # For simplicity, assume all inputs have compatible shapes
            all_inputs = []
            for pred_idx in pred[op_idx]:
                if not dfs_check_shape(pred_idx):
                    return False
                all_inputs.append(shape_cache[pred_idx])
            # Simple handling of multiple inputs - use the first one
            # This should be replaced with proper concatenation logic
            curr_in_shape = all_inputs[0]
        
        # Check if operation can handle the input shape
        try:
            if hasattr(op, 'compute_shape'):
                out_shape = op.compute_shape(curr_in_shape)
                valid = is_valid_shape(out_shape)
                shape_cache[op_idx] = out_shape
                return valid
            else:
                # If operation doesn't implement compute_shape, assume it's valid
                shape_cache[op_idx] = curr_in_shape
                return True
        except Exception:
            return False
    
    # Start DFS from output node
    output_node = len(adj_matrix) - 1  # Assuming the last node is the output
    
    return dfs_check_shape(output_node)


def validate_architecture(adj_matrix, ops, in_shape):
    """
    Validate a complete neural network architecture.
    
    Args:
        adj_matrix: Adjacency matrix
        ops: List of operations
        in_shape: Input shape
        
    Returns:
        bool: True if architecture is valid, False otherwise
    """
    # First validate topology
    if not validate_topology(adj_matrix):
        return False
    
    # Then validate operations
    return validate_operations(adj_matrix, ops, in_shape) 