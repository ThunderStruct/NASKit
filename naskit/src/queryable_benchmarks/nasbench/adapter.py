"""
NASBench adapter utilities.

Provides:
- tuple_to_model_spec: convert (adjacency, operations) to NASBench ModelSpec
- is_compatible_search_space: validate a search space against NASBench-101
"""

from typing import List
import numpy as np

# Allowed operation names in NASBench-101
INPUT = 'input'
OUTPUT = 'output'
CONV1X1 = 'conv1x1-bn-relu'
CONV3X3 = 'conv3x3-bn-relu'
MAXPOOL3X3 = 'maxpool3x3'

ALLOWED_OPS = {CONV1X1, CONV3X3, MAXPOOL3X3}


def is_compatible_search_space(search_space) -> bool:
    """Validate search space against NASBench-101 constraints.

    Requirements:
    - Exactly 7 vertices (including input/output)
    - Operations subset of {conv1x1-bn-relu, conv3x3-bn-relu, maxpool3x3}
    """
    try:
        if getattr(search_space, 'num_vertices', None) != 7:
            return False

        op_names = set()
        for partial in search_space.operations:
            if hasattr(partial, 'func') and hasattr(partial.func, '__name__'):
                op_names.add(partial.func.__name__)
            elif hasattr(partial, '__name__'):
                op_names.add(partial.__name__)

        # Map common internal names to NASBench labels if needed
        mapped = set()
        for n in op_names:
            n_l = n.lower()
            if n_l.startswith('conv1x1') or 'conv1x1' in n_l:
                mapped.add(CONV1X1)
            elif n_l.startswith('conv3x3') or 'conv3x3' in n_l:
                mapped.add(CONV3X3)
            elif 'pool' in n_l:
                mapped.add(MAXPOOL3X3)

        return mapped.issubset(ALLOWED_OPS) and len(mapped) > 0
    except Exception:
        return False


def tuple_to_model_spec(adj_matrix: np.ndarray,
                        operations: List[str]) -> 'ModelSpec':
    """Convert (adjacency, operations) to NASBench ModelSpec.

    operations must be NASBench-101 tokens (input/output filled automatically).
    Raises if NASBenchAPI is not available.
    """
    try:
        from nasbenchapi import Arch101 as ModelSpec
    except ImportError as e:
        raise ImportError(
            'NASBench extras are not installed. Install with '
            '`pip install nasbenchapi`'
        ) from e

    n = len(adj_matrix)
    if n != 7:
        raise ValueError('NASBench-101 expects exactly 7 vertices')

    # Build ops list including input/output if not present
    # NASBench-101 spec expects full ops list if it's Arch101?
    # Let's check input ops.
    # If operations has 5 elements (intermediate), we wrap.
    if len(operations) == 5:
        ops = [INPUT] + list(operations) + [OUTPUT]
    else:
        ops = list(operations)

    # Basic validation of ops
    for op in ops[1:-1]:
        if op not in ALLOWED_OPS:
            raise ValueError(f'Operation {op} is not allowed in NASBench-101')

    return ModelSpec(adjacency=adj_matrix.tolist(), operations=ops)
