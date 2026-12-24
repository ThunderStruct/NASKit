import sys
import os
sys.path.insert(
    0,
    os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
)

from naskit import CellSearchSpace
from naskit import activation_ops, composite_ops, reduction_ops


def main():
    # Define operations available to cells
    operations = [
        reduction_ops.MaxPool2d,
        reduction_ops.AvgPool2d,
        composite_ops.ConvBnReLUBlock,
        activation_ops.ReLU
    ]

    css = CellSearchSpace(operations=operations,
                          num_cells=3,
                          reduction_cell_indices=[1],
                          nodes_per_cell=4)
    _, network_ops, cells = css.sample(in_shape=(1, 3, 32, 32),
                                       out_shape=(1, 10))

    print(f'Sampled network with {len(network_ops)} operations')
    for cell_type, (adj_matrix, cell_ops) in cells.items():
        print(f'{cell_type.value} cell:')
        print(adj_matrix)
        print([op.func.__name__ for op in cell_ops])


if __name__ == '__main__':
    main()
