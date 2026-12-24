from ..utilities.functional.file_utils import ensure_dir
import os
import networkx as nx
from matplotlib.patches import Circle
from matplotlib.path import Path
from ..utilities.config import Config
from matplotlib.patches import PathPatch
from matplotlib import pyplot as plt
import textwrap
def visualize_network(graph, filename=None,
                      dir='./plots/', show_plot=True):

    assert len(graph.nodes()) > 0, (
        'The network must be compiled prior to visualization'
    )

    if filename is None and not show_plot:
        # not saving or showing the plot
        return

    # macros
    node_radius = 0.04
    text_pad = 0.01  # padding inside the box
    box_pad_x = 0.02
    box_pad_y = 0.01
    char_width = 0.012
    line_height = 0.03
    label_wrap_width = 24
    level_gap = 0.08
    node_gap = 0.06

    # Step 1: assign hierarchical levels
    def assign_levels(G):
        levels = {}
        for node in nx.topological_sort(G):
            preds = list(G.predecessors(node))
            level = 0 if not preds else max(levels[pred] for pred in preds) + 1
            levels[node] = level
        return levels

    def calculate_label_boxes(graph):
        labels = {}
        box_sizes = {}

        for node in graph.nodes():
            lines = []
            for line in str(node.op_name).splitlines() or ['']:
                wrapped = textwrap.wrap(
                    line,
                    width=label_wrap_width,
                    break_long_words=True,
                    break_on_hyphens=True
                )
                lines.extend(wrapped or [''])

            longest_line = max(len(line) for line in lines)
            labels[node] = '\n'.join(lines)
            box_sizes[node] = (
                max(node_radius * 2,
                    longest_line * char_width + box_pad_x * 2),
                len(lines) * line_height + box_pad_y * 2
            )

        return labels, box_sizes

    # Step 2: calculate node positions (both x & y)
    def calculate_positions(graph, levels, box_sizes):
        positions = {}
        level_nodes = {}

        for node in nx.topological_sort(graph):
            level = levels[node]
            level_nodes.setdefault(level, []).append(node)

        level_widths = {
            level: max(box_sizes[node][0] for node in nodes)
            for level, nodes in level_nodes.items()
        }

        level_positions = {}
        previous_width = None
        x_pos = 0
        for level in sorted(level_nodes):
            width = level_widths[level]
            if previous_width is not None:
                x_pos += previous_width / 2 + level_gap + width / 2
            level_positions[level] = x_pos
            previous_width = width

        for level, nodes in level_nodes.items():
            block_heights = [
                node_radius * 2 + text_pad + box_sizes[node][1]
                for node in nodes
            ]
            total_height = sum(block_heights)
            total_height += node_gap * (len(nodes) - 1)
            cursor = total_height / 2

            for node, block_height in zip(nodes, block_heights):
                positions[node] = (
                    level_positions[level],
                    cursor - node_radius
                )
                cursor -= block_height + node_gap

        return positions


    # Step 3: draw the network
    def draw_neural_network(G, ax, legend_names=False):
        levels = assign_levels(graph)
        labels, box_sizes = calculate_label_boxes(graph)
        pos = calculate_positions(graph, levels, box_sizes)

        nodes_per_level = {}
        for node, level in levels.items():
            if level not in nodes_per_level:
                nodes_per_level[level] = 0
            nodes_per_level[level] += 1

        edge_paths = {}
        for edge in G.edges():
            start, end = pos[edge[0]], pos[edge[1]]
            level_diff = abs(levels[edge[0]] - levels[edge[1]])
            diff_nodes_lvl = nodes_per_level[levels[edge[0]]] \
            != nodes_per_level[levels[edge[1]]]

            if level_diff > 1 and not diff_nodes_lvl:
                curve_height = min(0.04 * level_diff, 0.20)
                control = [(start[0] + end[0]) / 2,
                           (start[1] + end[1]) / 2 + curve_height]
                edge_paths[edge] = Path(
                    [start, control, end],
                    [Path.MOVETO, Path.CURVE3, Path.CURVE3]
                )

        # plot limits calc
        min_x = min(x - box_sizes[node][0] / 2
                    for node, (x, y) in pos.items())
        max_x = max(x + box_sizes[node][0] / 2
                    for node, (x, y) in pos.items())
        min_y = min(y - node_radius - text_pad - box_sizes[node][1]
                    for node, (x, y) in pos.items())
        max_y = max(y + node_radius for x, y in pos.values())
        if edge_paths:
            max_y = max(max_y,
                        max(path.get_extents().ymax
                            for path in edge_paths.values()))

        margin_x = 0.10
        margin_y = 0.05
        plot_width = max_x - min_x + margin_x * 2
        plot_height = max_y - min_y + margin_y * 2

        figure_width = max(8, plot_width * 4)
        figure_height = max(2,
                            figure_width * plot_height / plot_width)
        ax.figure.set_size_inches(figure_width, figure_height)
        ax.set_xlim(min_x - margin_x, max_x + margin_x)
        ax.set_ylim(min_y - margin_y, max_y + margin_y)

        # draw edges (with a low z-order so they'd be covered by the nodes)
        for edge in G.edges():
            # x0, y0 = pos[edge[0]]
            # x1, y1 = pos[edge[1]]

            # ax.plot([x0, x1], [y0, y1], 'lightgrey', lw=1, zorder=1)

            if edge in edge_paths:
                # curved edges for non-adjacent levels / same node counts
                patch = PathPatch(edge_paths[edge], facecolor='none', lw=1,
                                  edgecolor='lightgrey', zorder=1)
                ax.add_patch(patch)
            else:
                # straight edge path otherwise
                start, end = pos[edge[0]], pos[edge[1]]
                ax.plot([start[0], end[0]], [start[1], end[1]],
                        color='lightgrey', lw=1, zorder=1)


        for node, (x, y) in pos.items():
            box_width, box_height = box_sizes[node]

            # draw the node circle
            circle = Circle(pos[node], radius=node_radius, edgecolor='grey',
                            facecolor=node.op_color, lw=2, alpha=1.0, zorder=3)
            ax.add_patch(circle)
            # layer IDs in the middle of the node
            ax.text(pos[node][0], pos[node][1], str(node.id),
                    ha='center', va='center', color='white', fontsize=8,
                    zorder=4)

            if not legend_names:
                # draw text box
                rect = plt.Rectangle((x - box_width / 2,
                                    y - node_radius - box_height - text_pad),
                                    box_width, box_height,
                                    linewidth=1, edgecolor='black',
                                    facecolor='grey', alpha=0.8, zorder=4)
                ax.add_patch(rect)
                ax.text(x, y - node_radius - box_height / 2 - text_pad,
                        labels[node], ha='center', va='center',
                        color='white', fontsize=6, zorder=5)
            else:
                # draw legend (mapping IDs to layer names)
                legend_handles = [plt.Line2D([0], [0], marker='o', color='w',
                                             label=f'{node.id}: {node.op_name}',
                                             markerfacecolor=node.op_color,
                                             markersize=10,
                                             alpha=0.75) \
                                  for node in graph.nodes()]
                ax.legend(handles=legend_handles, bbox_to_anchor=(1.05, 1),
                          loc='upper left')

        version_text = f' -- v{graph.version}' if graph.version > 1 else ''
        plt.text(x=0.025, y=0.975,
                 s=f'MODEL ID ({graph.id}{version_text})',
                 transform=plt.gca().transAxes, fontsize=5, color='grey',
                 verticalalignment='top', style='italic')


    # draw
    fig, ax = plt.subplots(figsize=(8, 8))
    # use legend_names by default as it is cleaner visually
    draw_neural_network(graph, ax, legend_names=False)


    ax.axis('off')
    ax.set_aspect('equal')
    plt.axis('off')
    plt.tight_layout()

    if filename is not None:
        dir_path = os.path.join(Config.BASE_PATH, dir)
        full_path = os.path.join(dir_path, filename)

        ensure_dir(dir_path, True)

        plt.savefig(full_path)

    if show_plot:
        plt.show()
