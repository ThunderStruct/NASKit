import numpy as np
import pandas as pd
import torch
import time
from pathlib import Path
import tensorflow as tf

# Import the local NASBench API
from nasbench.api import NASBench, ModelSpec

from src.search_space.search_spaces.macro_search_space import MacroSearchSpace
from src.search_space.operations.base_operation import BaseOperation
from src.search_space.operations.reduction_ops import StridedSepConv, TransformChannels
from src.search_space.operations.reduction_ops import MaxPool2d, AvgPool2d
from src.search_space.operations.fe_operations import DilatedConv2d, Conv2d, SepConv2d, Identity
from src.search_space.operations.reduction_ops import ReduceResolution, StridedConv2d
from src.search_space.operations.norm_ops import (BatchNormalization, LayerNormalization, 
                                                GroupNormalization, InstanceNormalization, Dropout)
from src.search_space.operations.activation_ops import ReLU, Swish, HSwish, LeakyReLU

# NASBench constants for the NASBench sampler
NUM_VERTICES = 7
INPUT = 'input'
OUTPUT = 'output'
OPS = ['conv3x3-bn-relu', 'conv1x1-bn-relu', 'maxpool3x3']

# Common operations for proposed and padded approaches
OPERATIONS = [
    Conv2d,
    SepConv2d,
    DilatedConv2d,
    Identity,
    MaxPool2d,
    AvgPool2d,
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

class NaiveSampler:
    """Completely random sampling without any validity checks."""
    def __init__(self, num_vertices):
        self.num_vertices = num_vertices
    
    def random_sample(self):
        adj_matrix = np.random.choice([0, 1], size=(self.num_vertices, self.num_vertices))
        adj_matrix = np.triu(adj_matrix, 1)
        return adj_matrix, None

class NASBenchSampler:
    """Samples by checking existence in NASBench dataset's search space constraints."""
    def __init__(self, num_vertices):
        self.num_vertices = num_vertices
        
    def is_valid_spec(self, matrix, ops):
        """Implements NASBench's validity checks without requiring the API."""
        # Check if matrix is upper triangular
        if not np.allclose(matrix, np.triu(matrix, 1)):
            return False
            
        # Check ops
        if not ops[0] == INPUT or not ops[-1] == OUTPUT:
            return False
            
        for op in ops[1:-1]:
            if op not in OPS:
                return False
                
        # Check for isolated vertices
        if np.any(np.sum(matrix, axis=0) + np.sum(matrix, axis=1) == 0):
            return False
            
        # Check if there's a path from input to output
        n = len(matrix)
        reachable = np.zeros(n, dtype=bool)
        reachable[0] = True
        for i in range(n):
            reachable |= np.any(matrix[reachable], axis=0)
        if not reachable[-1]:
            return False
            
        # Check number of edges
        num_edges = np.sum(matrix)
        if num_edges > 9:  # NASBench constraint
            return False
            
        return True
    
    def random_sample(self):
        """Implementation following NASBench's sampling approach without API dependency"""
        while True:
            matrix = np.random.choice([0, 1], size=(NUM_VERTICES, NUM_VERTICES))
            matrix = np.triu(matrix, 1)
            ops = np.random.choice(OPS, size=NUM_VERTICES).tolist()
            ops[0] = INPUT
            ops[-1] = OUTPUT

            if self.is_valid_spec(matrix, ops):
                return matrix, ops

class PaddedSampler:
    """Forces padding to ensure dimensional consistency by selecting operations 
    with maximum padding from their partial functions."""
    def __init__(self, num_vertices):
        self.num_vertices = num_vertices
        self.operations = OPERATIONS
        
    def get_max_padded_partial(self, op_class, in_shape):
        """Get the partial with maximum padding for an operation."""
        try:
            partials = op_class.get_partials(in_shape)
            if not partials:
                return None
                
            # Sort partials by padding size if applicable
            max_padded = None
            max_padding = -1
            
            for partial in partials:
                padding = partial.keywords.get('padding', None)
                if padding == 'same' or padding == (1, 1):
                    # Prefer 'same' padding or explicit padding
                    max_padded = partial
                    break
                elif padding:
                    # Calculate padding size
                    if isinstance(padding, tuple):
                        pad_size = padding[0] * padding[1]
                    else:
                        pad_size = padding
                        
                    if pad_size > max_padding:
                        max_padding = pad_size
                        max_padded = partial
            
            return max_padded or partials[0]  # Return first partial if no padding found
        except Exception:
            return None
    
    def random_sample(self):
        adj_matrix = np.random.choice([0, 1], size=(self.num_vertices, self.num_vertices))
        adj_matrix = np.triu(adj_matrix, 1)
        
        # Generate ops with maximum padding
        ops = []
        current_shape = (1, 64, 32, 32)  # Example initial shape
        
        for i in range(self.num_vertices):
            if i == 0:
                ops.append('input')
            elif i == self.num_vertices - 1:
                ops.append('output')
            else:
                # Randomly select an operation class
                valid_ops = []
                for op_class in self.operations:
                    partial = self.get_max_padded_partial(op_class, current_shape)
                    if partial is not None:
                        valid_ops.append(partial)
                
                if valid_ops:
                    # Select random operation from valid ones
                    chosen_partial = np.random.choice(valid_ops)
                    ops.append(chosen_partial)
                    # Update shape for next operation
                    current_shape = chosen_partial.keywords['out_shape']
                else:
                    # Fallback to identity if no valid ops
                    identity_partial = Identity.get_partials(current_shape)[0]
                    ops.append(identity_partial)
                    current_shape = identity_partial.keywords['out_shape']
                
        return adj_matrix, ops

def count_flops(adj_matrix, ops):
    """Estimate FLOPs for a network architecture."""
    if ops is None:
        return 0, 0
        
    total_flops = 0
    padding_flops = 0
    
    for op in ops:
        if isinstance(op, BaseOperation):
            # For initialized operations
            padding_flops += getattr(op, 'padding_flops', 0)
            total_flops += getattr(op, 'total_flops', 0)
        elif hasattr(op, 'func'):
            # For partial functions
            keywords = op.keywords
            if 'padding' in keywords:
                if keywords['padding'] == 'same':
                    # Estimate padding FLOPs for 'same' padding
                    in_shape = keywords['in_shape']
                    kernel_size = keywords.get('kernel_size', 1)
                    if isinstance(kernel_size, tuple):
                        pad_size = kernel_size[0] * kernel_size[1]
                    else:
                        pad_size = kernel_size * kernel_size
                    padding_flops += pad_size * in_shape[2] * in_shape[3]
                elif isinstance(keywords['padding'], tuple):
                    pad_h, pad_w = keywords['padding']
                    padding_flops += pad_h * pad_w * 2
            
            # Get total FLOPs if available
            if hasattr(op.func, 'compute_flops'):
                total_flops += op.func.compute_flops(**keywords)
        
    return total_flops, padding_flops

def is_valid_network(adj_matrix, ops):
    """Test if network is valid."""
    try:
        # Basic validity checks
        if not np.allclose(adj_matrix, np.triu(adj_matrix, 1)):
            return False
            
        # Check for isolated nodes
        if np.any(np.sum(adj_matrix, axis=0) + np.sum(adj_matrix, axis=1) == 0):
            return False
            
        # Check if there's a path from input to output
        n = len(adj_matrix)
        reachable = np.zeros(n, dtype=bool)
        reachable[0] = True
        for i in range(n):
            reachable |= np.any(adj_matrix[reachable], axis=0)
        if not reachable[-1]:
            return False
            
        return True
    except Exception:
        return False

class SamplingEvaluator:
    def __init__(self, num_vertices, input_shape, output_shape):
        self.metrics = {
            'sampling_time': [],
            'valid_architectures': [],
            'attempts_needed': [],
            'total_flops': [],
            'padding_flops': [],
            'dead_networks': []
        }
        
        self.num_vertices = num_vertices
        self.input_shape = input_shape
        self.output_shape = output_shape
        
        # Initialize samplers
        self.samplers = {
            'naive': NaiveSampler(num_vertices),
            'nasbench': NASBenchSampler(num_vertices),
            'padded': PaddedSampler(num_vertices),
            'proposed': MacroSearchSpace(num_vertices, operations=OPERATIONS, encoding='multi-branch')
        }
        
    def evaluate_sampler(self, sampler_name, num_samples=100):
        """Evaluate a specific sampling method."""
        results = {metric: [] for metric in self.metrics.keys()}
        sampler = self.samplers[sampler_name]
        
        for _ in range(num_samples):
            start_time = time.time()
            attempts = 0
            valid_arch = False
            
            while not valid_arch and attempts < 100:
                attempts += 1
                
                try:
                    if sampler_name == 'proposed':
                        adj_matrix, ops = sampler.random_sample(
                            self.input_shape, 
                            self.output_shape
                        )
                    else:
                        adj_matrix, ops = sampler.random_sample()
                    
                    valid_arch = is_valid_network(adj_matrix, ops)
                    
                    if valid_arch:
                        total_flops, padding_flops = count_flops(adj_matrix, ops)
                        results['total_flops'].append(total_flops)
                        results['padding_flops'].append(padding_flops)
                except Exception:
                    continue
                
            sampling_time = time.time() - start_time
            
            results['sampling_time'].append(sampling_time)
            results['valid_architectures'].append(int(valid_arch))
            results['attempts_needed'].append(attempts)
            results['dead_networks'].append(0 if valid_arch else 1)
            
        return pd.DataFrame(results)

    def run_comparison(self, num_samples=100):
        """Run comparison across all sampling methods."""
        all_results = {}
        
        for sampler_name in self.samplers.keys():
            print(f"Evaluating {sampler_name} sampler...")
            results = self.evaluate_sampler(sampler_name, num_samples)
            all_results[sampler_name] = results
            
        return all_results

def main():
    # Example usage
    evaluator = SamplingEvaluator(
        num_vertices=7,
        input_shape=(1, 3, 32, 32),
        output_shape=(1, 10)
    )
    
    results = evaluator.run_comparison(num_samples=100)
    
    # Aggregate results
    summary = pd.DataFrame()
    for sampler_name, df in results.items():
        summary[sampler_name] = df.mean()
    
    print("\nSummary Statistics:")
    print(summary)
    
    # Save results
    summary.to_csv('sampling_comparison_results.csv')

if __name__ == "__main__":
    main()
