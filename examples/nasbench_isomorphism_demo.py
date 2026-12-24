import os
from itertools import permutations

import numpy as np

NUM_VERTICES = 7
MAX_EDGES = 9

INPUT = "input"
OUTPUT = "output"
CONV3X3 = "conv3x3-bn-relu"
CONV1X1 = "conv1x1-bn-relu"
MAXPOOL3X3 = "maxpool3x3"
MID_OPS = [CONV1X1, CONV3X3, MAXPOOL3X3]

# Example base spec (upper-triangular) to avoid slow rejection sampling.
BASE_ADJ = [
    [0, 1, 1, 0, 0, 0, 1],
    [0, 0, 0, 0, 1, 0, 0],
    [0, 0, 0, 1, 1, 0, 0],
    [0, 0, 0, 0, 0, 1, 0],
    [0, 0, 0, 0, 0, 0, 1],
    [0, 0, 0, 0, 0, 0, 1],
    [0, 0, 0, 0, 0, 0, 0],
]
BASE_OPS = [
    "input",
    "conv3x3-bn-relu",
    "maxpool3x3",
    "conv3x3-bn-relu",
    "conv3x3-bn-relu",
    "conv1x1-bn-relu",
    "output",
]


def _has_path(adj, src, dst):
    """DFS to check if there's a path from src to dst."""
    n = len(adj)
    visited = [False] * n
    stack = [src]

    while stack:
        node = stack.pop()
        if node == dst:
            return True
        if visited[node]:
            continue
        visited[node] = True
        for nxt, edge in enumerate(adj[node]):
            if edge and not visited[nxt]:
                stack.append(nxt)
    return False


def nasbench_spec_valid(adj, ops):
    """NASBench-101-style spec validity (simplified)."""
    n = len(ops)
    if n != NUM_VERTICES:
        return False
    if len(adj) != n or any(len(row) != n for row in adj):
        return False

    # Connectivity: every node on a path from 0 to n-1
    for v in range(n):
        if not _has_path(adj, 0, v):
            return False
        if not _has_path(adj, v, n - 1):
            return False

    # Edge and op constraints
    num_edges = int(np.sum(adj))
    if num_edges > MAX_EDGES:
        return False

    if ops[0] != INPUT or ops[-1] != OUTPUT:
        return False
    for op in ops[1:-1]:
        if op not in MID_OPS:
            return False

    return True


def sample_random_spec(rng):
    """Sample a random NASBench-style spec (may be invalid)."""
    # Upper-triangular adjacency
    matrix = rng.integers(0, 2, size=(NUM_VERTICES, NUM_VERTICES))
    matrix = np.triu(matrix, 1)

    # Ops with fixed input/output
    ops = rng.choice(MID_OPS, size=NUM_VERTICES).tolist()
    ops[0] = INPUT
    ops[-1] = OUTPUT

    return matrix, ops


def canonical_key(adj, ops):
    """
    Canonicalize a NASBench cell under permutations of intermediate nodes.

    Internal nodes {1..n-2} are unlabeled, so different indexings that
    preserve connectivity and operations are isomorphic. We enumerate
    permutations of internal nodes and pick the lexicographically smallest
    (adjacency, ops) encoding as the canonical representative.
    """
    n = len(ops)
    internal = list(range(1, n - 1))

    best = None

    for perm_internal in permutations(internal):
        # new_to_old: index in the permuted spec -> original index
        new_to_old = [0] + list(perm_internal) + [n - 1]
        old_to_new = {old: new for new, old in enumerate(new_to_old)}

        # Permute adjacency
        new_adj = [[0] * n for _ in range(n)]
        for i in range(n):
            for j in range(n):
                if adj[i][j]:
                    ni = old_to_new[i]
                    nj = old_to_new[j]
                    new_adj[ni][nj] = 1

        # Permute ops
        new_ops = [None] * n
        for old in range(n):
            new_ops[old_to_new[old]] = ops[old]

        flat_adj = "".join(str(v) for row in new_adj for v in row)
        ops_str = ",".join(new_ops)
        key = flat_adj + "|" + ops_str

        if best is None or key < best:
            best = key

    return best


def topo_reorder_upper_triangular(adj, ops):
    """
    Reorder nodes by a topological order with input first and output last.

    This guarantees the resulting adjacency is upper triangular.
    """
    n = len(ops)
    adj_list = [list(row) for row in adj]
    indeg = [0] * n
    for i in range(n):
        for j in range(n):
            if adj_list[i][j]:
                indeg[j] += 1

    if indeg[0] != 0:
        return None

    order = [0]
    removed = [False] * n
    removed[0] = True

    for j in range(n):
        if adj_list[0][j]:
            indeg[j] -= 1

    queue = [i for i in range(1, n - 1) if indeg[i] == 0]
    queue.sort()

    while queue:
        node = queue.pop(0)
        if removed[node]:
            continue
        removed[node] = True
        order.append(node)
        for j in range(n):
            if adj_list[node][j]:
                indeg[j] -= 1
                if j != n - 1 and indeg[j] == 0:
                    queue.append(j)
        queue.sort()

    order.append(n - 1)
    if len(order) != n:
        return None

    new_adj = [[0] * n for _ in range(n)]
    for new_i, old_i in enumerate(order):
        for new_j, old_j in enumerate(order):
            new_adj[new_i][new_j] = adj_list[old_i][old_j]

    new_ops = [ops[old_i] for old_i in order]

    return np.array(new_adj, dtype=int), new_ops


def pretty_print_spec(adj, ops, indent="  "):
    print(indent + "Adjacency:")
    for row in adj:
        print(indent + "  " + " ".join(str(int(v)) for v in row))
    print(indent + "Ops:", ops)


def generate_isomorphic_variants(adj, ops, num_variants=3, seed=0):
    """
    Generate isomorphic variants by producing different topological orderings
    of the same DAG (input first, output last). This guarantees upper-triangular
    adjacency for each variant.
    """
    rng = np.random.default_rng(seed)
    n = len(ops)
    adj_list = [list(row) for row in adj]

    def random_topo_order():
        indeg = [0] * n
        for i in range(n):
            for j in range(n):
                if adj_list[i][j]:
                    indeg[j] += 1

        if indeg[0] != 0:
            return None

        order = [0]
        removed = [False] * n
        removed[0] = True

        for j in range(n):
            if adj_list[0][j]:
                indeg[j] -= 1

        while len(order) < n - 1:
            candidates = [i for i in range(1, n - 1) if not removed[i] and indeg[i] == 0]
            if not candidates:
                return None
            rng.shuffle(candidates)
            node = candidates[0]
            removed[node] = True
            order.append(node)
            for j in range(n):
                if adj_list[node][j]:
                    indeg[j] -= 1

        order.append(n - 1)
        return order

    variants = []
    seen_encodings = set()
    attempts = 0
    max_attempts = 500

    while len(variants) < num_variants and attempts < max_attempts:
        attempts += 1
        order = random_topo_order()
        if order is None:
            continue

        new_adj = [[0] * n for _ in range(n)]
        for new_i, old_i in enumerate(order):
            for new_j, old_j in enumerate(order):
                new_adj[new_i][new_j] = adj_list[old_i][old_j]

        new_ops = [ops[old_i] for old_i in order]
        flat_adj = "".join(str(v) for row in new_adj for v in row)
        ops_str = ",".join(new_ops)
        enc_key = flat_adj + "|" + ops_str
        if enc_key in seen_encodings:
            continue
        seen_encodings.add(enc_key)
        variants.append((np.array(new_adj, dtype=int), new_ops))

    return variants


def main():
    print("Generating isomorphic encodings for a fixed NASBench-101 spec...")
    adj = np.array(BASE_ADJ, dtype=int)
    ops = list(BASE_OPS)

    if not nasbench_spec_valid(adj, ops):
        print("Base spec is not valid under NASBench-101 constraints.")
        return

    # Generate a few isomorphic variants by permuting internal nodes
    variants = generate_isomorphic_variants(adj, ops, num_variants=3, seed=123)

    # Sanity check: all variants share the same canonical key
    base_key = canonical_key(adj.tolist(), ops)
    variant_keys = [canonical_key(a.tolist(), o) for a, o in variants]

    print("Canonical key (shared by all isomorphic encodings):")
    print("  ", base_key[:64] + "..." if len(base_key) > 64 else base_key)
    print()

    print("Original encoding:")
    pretty_print_spec(adj, ops)
    print()

    if len(variants) < 3:
        print(f"Warning: only found {len(variants)} unique encodings.")
        print()

    for idx, (a, o) in enumerate(variants, start=1):
        print(f"Isomorphic variant {idx}:")
        pretty_print_spec(a, o)
        print()

    print("Verification:")
    print("  All canonical keys equal:",
          all(k == base_key for k in variant_keys))
    print()
    print("These examples illustrate different adjacency/operation indexings")
    print("that represent the same underlying NASBench-101 cell (up to")
    print("permutations of intermediate nodes).")


if __name__ == "__main__":
    main()
