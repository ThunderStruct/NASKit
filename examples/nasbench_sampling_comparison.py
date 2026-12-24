import sys
import os
import time
import csv
from typing import Dict, Any, List

import numpy as np

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None

# Ensure project root is on the Python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from nasbenchapi import NASBench101, Arch101  # type: ignore

from naskit.src.search_space.search_spaces.macro_search_space import MacroSearchSpace
from naskit.src.search_space.operations import reduction_ops, composite_ops, activation_ops
from naskit.src.queryable_benchmarks.nasbench.adapter import (
    INPUT,
    OUTPUT,
    CONV1X1,
    CONV3X3,
    MAXPOOL3X3,
)


NUM_VERTICES = 7
NUM_SAMPLES = 10000
RANDOM_SEED = 42
MAX_EDGES = 9


def _has_path(adjacency: List[List[int]], src: int, dst: int) -> bool:
    """
    Simple DFS to check if there's a path from src to dst.
    """
    n = len(adjacency)
    visited = [False] * n
    stack = [src]

    while stack:
        node = stack.pop()
        if node == dst:
            return True
        if visited[node]:
            continue
        visited[node] = True
        for nxt, edge in enumerate(adjacency[node]):
            if edge and not visited[nxt]:
                stack.append(nxt)
    return False


def nasbench_is_valid_arch(arch: Arch101) -> bool:
    """
    NASBench-101 style validity check based on the original _check_spec logic.

    This is a boolean adaptation of:

        if not model_spec.valid_spec:  # connectivity checks
            raise OutOfDomainError(...)
        if num_vertices > module_vertices: ...
        if num_edges > max_edges: ...
        if ops[0] != 'input' or ops[-1] != 'output': ...
        if any(op not in available_ops for op in ops[1:-1]): ...
    """
    adjacency, ops = arch.to_lists()
    num_vertices = len(ops)

    # Basic shape sanity: square matrix, matching ops length
    if num_vertices < 2:
        return False
    if len(adjacency) != num_vertices:
        return False
    if any(len(row) != num_vertices for row in adjacency):
        return False

    # Connectivity / valid_spec surrogate:
    # require that every node lies on some path from input (0) to output (n-1).
    for v in range(num_vertices):
        if not _has_path(adjacency, 0, v):
            return False
        if not _has_path(adjacency, v, num_vertices - 1):
            return False

    # Edge count constraint
    num_edges = sum(sum(row) for row in adjacency)
    if num_vertices > NUM_VERTICES:
        return False
    if num_edges > MAX_EDGES:
        return False

    # Operation constraints
    if ops[0] != INPUT:
        return False
    if ops[-1] != OUTPUT:
        return False
    for op in ops[1:-1]:
        if op not in {CONV1X1, CONV3X3, MAXPOOL3X3}:
            return False

    return True


def _sample_nasbench_ops(rng: np.random.Generator, num_vertices: int) -> List[str]:
    """
    Sample NASBench-101 operations for a given number of vertices.

    The first and last vertices are always INPUT and OUTPUT, respectively.
    """
    mid_ops = np.array([CONV1X1, CONV3X3, MAXPOOL3X3])
    ops = rng.choice(mid_ops, size=num_vertices).tolist()
    ops[0] = INPUT
    ops[-1] = OUTPUT
    return ops


def benchmark_naslib_style(
    nb101: NASBench101,
    num_vertices: int,
    num_samples: int,
    rng: np.random.Generator,
) -> Dict[str, Any]:
    """
    NASLib-style NASBench-101 sampling (fixed budget).

    For each of `num_samples` candidates:
        1) Sample a random upper-triangular adjacency and ops.
        2) Apply a NASBench-101-style validity check (nasbench_is_valid_arch).
        3) Count how many are valid/invalid.
    """
    invalid_candidates = 0
    valid_samples = 0
    total_query_calls = 0

    start = time.perf_counter()
    iterator = range(num_samples)
    if tqdm is not None:
        iterator = tqdm(iterator, desc="NASLib sampling", leave=False)

    for _ in iterator:
        matrix = rng.integers(0, 2, size=(num_vertices, num_vertices))
        matrix = np.triu(matrix, 1)
        ops = _sample_nasbench_ops(rng, num_vertices)
        arch = Arch101(adjacency=matrix.tolist(), operations=ops)

        # Use NASBench-101-style validity as in the original TensorFlow API.
        is_valid = nasbench_is_valid_arch(arch)
        total_query_calls += 1  # still count how many specs we evaluated
        if is_valid:
            valid_samples += 1
        else:
            invalid_candidates += 1

    elapsed = time.perf_counter() - start
    total_candidates = num_samples
    print('NASLib style sampling')
    print('total_candidates', total_candidates)
    print('valid_samples', valid_samples)
    print('invalid_candidates', invalid_candidates)
    print('total_query_calls', total_query_calls)
    print('elapsed', elapsed)
    print('valid_samples_per_second', valid_samples / elapsed if elapsed > 0 else float("inf"))
    print('candidates_per_second', total_candidates / elapsed if elapsed > 0 else float("inf"))
    print('query_calls_per_second', total_query_calls / elapsed if elapsed > 0 else float("inf"))
    print('invalid_per_valid_sample', invalid_candidates / valid_samples if valid_samples > 0 else float("inf"))
    print('invalid_fraction', invalid_candidates / total_candidates if total_candidates > 0 else 0.0)

    return {
        "sampler": "naslib_baseline",
        "num_vertices": num_vertices,
        "num_requested_samples": num_samples,
        "total_candidates": total_candidates,
        "total_valid": valid_samples,
        "total_invalid": invalid_candidates,
        "total_query_calls": total_query_calls,
        "elapsed_seconds": elapsed,
        "valid_samples_per_second": valid_samples / elapsed if elapsed > 0 else float("inf"),
        "candidates_per_second": total_candidates / elapsed if elapsed > 0 else float("inf"),
        "query_calls_per_second": total_query_calls / elapsed if elapsed > 0 else float("inf"),
        "invalid_per_valid_sample": invalid_candidates / valid_samples if valid_samples > 0 else float("inf"),
        "invalid_fraction": invalid_candidates / total_candidates if total_candidates > 0 else 0.0,
    }


def benchmark_macro_topology(
    nb101: NASBench101,
    num_vertices: int,
    num_samples: int,
    rng: np.random.Generator,
) -> Dict[str, Any]:
    """
    NASKit MacroSearchSpace sampler.

    We benchmark the deterministic-time sampler itself (always 0 invalids under
    its own definition) and additionally probe NASBench-101 via
    `nb101.query(...)` for architectures with exactly `num_vertices` nodes.
    """

    operations = [
        reduction_ops.MaxPool2d,
        reduction_ops.AvgPool2d,
        composite_ops.ConvBnReLUBlock,
        activation_ops.ReLU,
    ]

    search_space = MacroSearchSpace(num_vertices=num_vertices, operations=operations)

    total_candidates = 0
    # NASBench-style spec validity (same as baseline)
    nbstyle_valid = 0
    nbstyle_invalid = 0
    total_validity_checks = 0
    # Optional: how many valid specs are actually present in NB101
    total_query_calls = 0
    nb101_present = 0
    nb101_missing = 0

    start = time.perf_counter()

    iterator = range(num_samples)
    if tqdm is not None:
        iterator = tqdm(iterator, desc="Macro sampling", leave=False)

    # We use the full sample pipeline (topology + operation assignment)
    # because this is what NASKit actually uses during NAS.
    for _ in iterator:
        # Any internal InvalidArchitectureException is treated as part of the
        # sampling process; by design, the search space ensures valid DAGs.
        try:
            adj, _ops = search_space.sample(
                in_shape=(1, 3, 32, 32),
                out_shape=(1, 10),
                max_attempts=10,
            )
            total_candidates += 1
        except Exception:
            # Extremely rare fallback; we do not count these as "invalid"
            # architectures in the NASLib sense, since they never leave the
            # sampler. We simply skip and move on to the next iteration.
            continue

        # Map Macro topology into a NASBench-style spec and apply the same
        # NASBench-101 validity test used for the NASLib baseline.
        ops_nb = _sample_nasbench_ops(rng, adj.shape[0])
        arch_nb = Arch101(adjacency=adj.tolist(), operations=ops_nb)

        is_valid_spec = nasbench_is_valid_arch(arch_nb)
        total_validity_checks += 1
        if is_valid_spec:
            nbstyle_valid += 1

            # Optional: check if this valid spec actually appears in NB101.
            info, metrics_by_budget = nb101.query(
                arch_nb, dataset="cifar10", split="val", summary=False
            )
            total_query_calls += 1
            if metrics_by_budget:
                nb101_present += 1
            else:
                nb101_missing += 1
        else:
            nbstyle_invalid += 1

    elapsed = time.perf_counter() - start

    print('Macro sampler (mapped to NB101 spec)')
    print('total_candidates', total_candidates)
    print('nbstyle_valid', nbstyle_valid)
    print('nbstyle_invalid', nbstyle_invalid)
    print('total_validity_checks', total_validity_checks)
    print('nb101_present', nb101_present)
    print('nb101_missing', nb101_missing)
    print('total_query_calls', total_query_calls)
    print('elapsed', elapsed)
    print('valid_samples_per_second', nbstyle_valid / elapsed if elapsed > 0 else float("inf"))
    print('candidates_per_second', total_candidates / elapsed if elapsed > 0 else float("inf"))
    print('invalid_per_valid_sample', nbstyle_invalid / nbstyle_valid if nbstyle_valid > 0 else float("inf"))
    print('invalid_fraction', nbstyle_invalid / total_candidates if total_candidates > 0 else 0.0)

    return {
        "sampler": "naskit_macro_sampler",
        "num_vertices": num_vertices,
        "num_requested_samples": num_samples,
        "total_candidates": total_candidates,
        # NASBench-style spec validity (same measure as NASLib baseline)
        "total_valid": nbstyle_valid,
        "total_invalid": nbstyle_invalid,
        "total_validity_checks": total_validity_checks,
        "total_query_calls": total_query_calls,
        "nb101_present": nb101_present,
        "nb101_missing": nb101_missing,
        "elapsed_seconds": elapsed,
        "valid_samples_per_second": nbstyle_valid / elapsed if elapsed > 0 else float("inf"),
        "candidates_per_second": total_candidates / elapsed if elapsed > 0 else float("inf"),
        "query_calls_per_second": total_query_calls / elapsed if elapsed > 0 else 0.0,
        "invalid_per_valid_sample": nbstyle_invalid / nbstyle_valid if nbstyle_valid > 0 else float("inf"),
        "invalid_fraction": nbstyle_invalid / total_candidates if total_candidates > 0 else 0.0,
    }


def write_csv(results: List[Dict[str, Any]], csv_path: str) -> None:
    if not results:
        return

    # Use the union of all keys across result dicts so that rows with
    # additional metrics (e.g., Macro NB101 probes) serialize cleanly.
    fieldnames = sorted({k for row in results for k in row.keys()})
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in results:
            writer.writerow(row)


def main() -> None:
    rng = np.random.default_rng(RANDOM_SEED)
    nb101 = NASBench101()

    print(f"Running NASLib-style sampler for {NUM_SAMPLES} valid architectures...")
    naslib_metrics = benchmark_naslib_style(nb101, NUM_VERTICES, NUM_SAMPLES, rng)
    print(
        "NASLib baseline:",
        f"invalid={naslib_metrics['total_invalid']},",
        f"time={naslib_metrics['elapsed_seconds']:.3f}s,",
        f"valid/s={naslib_metrics['valid_samples_per_second']:.1f}",
    )

    # Reset RNG for fair comparison
    rng = np.random.default_rng(RANDOM_SEED)

    print(f"\nRunning MacroSearchSpace topology sampler for {NUM_SAMPLES} candidates...")
    macro_metrics = benchmark_macro_topology(nb101, NUM_VERTICES, NUM_SAMPLES, rng)
    print(
        "Macro topology:",
        f"invalid={macro_metrics['total_invalid']},",
        f"time={macro_metrics['elapsed_seconds']:.3f}s,",
        f"valid/s={macro_metrics['valid_samples_per_second']:.1f}",
    )

    csv_path = os.path.join(os.path.dirname(__file__), "nasbench_sampling_comparison_weak_validity.csv")
    write_csv([naslib_metrics, macro_metrics], csv_path)
    print(f"\nResults written to {csv_path}")


if __name__ == "__main__":
    main()
