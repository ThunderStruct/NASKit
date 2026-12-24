# NASKit Architecture Diagrams - Graphviz

This directory contains all 12 professional architecture diagrams for NASKit in Graphviz DOT format.

## Installation

### macOS (Homebrew)
```bash
brew install graphviz
```

### Ubuntu/Debian
```bash
sudo apt-get install graphviz
```

### Windows (Chocolatey)
```bash
choco install graphviz
```

### Verify Installation
```bash
dot -V
# Should output: dot - graphviz version X.X.X
```

---

## Compilation Instructions

### Individual Diagrams

**PDF Output (recommended for papers):**
```bash
dot -Tpdf 01_high_level_architecture.dot -o 01_high_level_architecture.pdf
```

**SVG Output (scalable, web-friendly):**
```bash
dot -Tsvg 01_high_level_architecture.dot -o 01_high_level_architecture.svg
```

**PNG Output (presentations):**
```bash
dot -Tpng -Gdpi=300 01_high_level_architecture.dot -o 01_high_level_architecture.png
```

### Batch Compilation (All Diagrams)

**Compile all to PDF:**
```bash
for file in *.dot; do
    dot -Tpdf "$file" -o "${file%.dot}.pdf"
done
```

**Compile all to SVG:**
```bash
for file in *.dot; do
    dot -Tsvg "$file" -o "${file%.dot}.svg"
done
```

**Compile all to PNG (high-res):**
```bash
for file in *.dot; do
    dot -Tpng -Gdpi=300 "$file" -o "${file%.dot}.png"
done
```

---

## Diagram Layouts

Different Graphviz layout engines optimize for different diagram types:

| Diagram | Recommended Engine | Command |
|---------|-------------------|---------|
| 01 - High-Level Architecture | `dot` | `dot -Tpdf 01_high_level_architecture.dot -o out.pdf` |
| 02 - NAS Pipeline Sequence | `dot` | `dot -Tpdf 02_nas_pipeline_sequence.dot -o out.pdf` |
| 03 - Search Space Sampling | `dot` | `dot -Tpdf 03_search_space_sampling.dot -o out.pdf` |
| 04 - Class Hierarchy | `dot` | `dot -Tpdf 04_class_hierarchy.dot -o out.pdf` |
| 05 - Network Compilation | `dot` | `dot -Tpdf 05_network_compilation.dot -o out.pdf` |
| 06 - Multi-Task Supergraph | `neato` or `fdp` | `neato -Tpdf 06_multitask_supergraph.dot -o out.pdf` |
| 07 - Optimizer Comparison | `dot` | `dot -Tpdf 07_optimizer_comparison.dot -o out.pdf` |
| 08 - Data Flow Diagram | `dot` | `dot -Tpdf 08_data_flow.dot -o out.pdf` |
| 09 - Objective Scoring | `dot` | `dot -Tpdf 09_objective_scoring.dot -o out.pdf` |
| 10 - Hook System | `dot` | `dot -Tpdf 10_hook_system.dot -o out.pdf` |
| 11 - State Machine | `dot` | `dot -Tpdf 11_state_machine.dot -o out.pdf` |
| 12 - NASBench Integration | `dot` | `dot -Tpdf 12_nasbench_integration.dot -o out.pdf` |

### Layout Engine Differences

- **`dot`**: Hierarchical layouts (best for most diagrams)
- **`neato`**: Spring model layouts (good for graph visualizations)
- **`fdp`**: Force-directed placement (alternative for graphs)
- **`circo`**: Circular layouts
- **`twopi`**: Radial layouts

---

## Diagram Descriptions

### 1. High-Level System Architecture
**Purpose:** Executive overview of NASKit's layered architecture
**Highlights:**
- 5-layer separation of concerns
- Extension points (abstract base classes)
- Component interactions
- Data flow direction

### 2. NAS Pipeline Sequence
**Purpose:** Temporal flow of a complete NAS run
**Highlights:**
- Initialization → Sampling → Evaluation → Selection loop
- Selector-based guidance (RL optimizer)
- Multi-phase execution

### 3. Search Space Sampling Flowchart
**Purpose:** Deterministic shape-aware sampling algorithm
**Highlights:**
- Topology generation (DAG enforcement)
- DFS shape propagation
- Operation filtering with weight hooks
- Exception handling (retry logic)

### 4. Class Hierarchy & Composition
**Purpose:** UML class diagram for framework extension
**Highlights:**
- Abstract base classes (extension points)
- Concrete implementations
- Inheritance relationships (empty arrows)
- Composition relationships (diamond arrows)

### 5. Network Architecture Compilation
**Purpose:** Transformation from specification to trainable model
**Highlights:**
- 3-phase compilation process
- Operation instantiation & reuse
- Graph construction (nx.DiGraph + nn.Module)
- Task registration (multi-task support)

### 6. Multi-Task Supergraph Visualization
**Purpose:** Task-aware network with operation sharing
**Highlights:**
- Shared operations (purple nodes)
- Task-specific operations (blue/green)
- Task activation mechanism
- Weight preservation

### 7. Optimizer Comparison
**Purpose:** Guide for choosing search algorithms
**Highlights:**
- RandomSearch vs GeneticAlgorithms vs ReinforcementLearning
- Population size, memory, parallelization
- Mutation vs policy-based guidance
- Use case recommendations

### 8. Data Flow Diagram (DFD Level 1)
**Purpose:** Track data transformations through the system
**Highlights:**
- 5 core processes (Sample → Compile → Train → Score → Select)
- 4 data stores (Metrics, Logs, Cache)
- Feedback loop for iterative search

### 9. Objective Scoring Mechanism
**Purpose:** Multi-objective aggregation algorithm
**Highlights:**
- Metric extraction & filtering
- Normalization (relative scaling)
- Polarity-aware weighting
- Scalar score computation

### 10. Hook System Diagram
**Purpose:** Operation weight hooks for sampling bias
**Highlights:**
- Stackable hook architecture
- Context propagation (depth, shape, predecessors)
- Sequential application with normalization
- Example: depth bias + shape filtering

### 11. State Machine (Model Lifecycle)
**Purpose:** Network object state transitions
**Highlights:**
- Uncompiled → Compiled → Activated → Training/Eval → Cached
- Multi-task switching
- PyTorch mode interactions (train/eval)

### 12. NASBench Integration Architecture
**Purpose:** Adapter pattern for queryable benchmarks
**Highlights:**
- NASKit → NASBench token mapping
- Constraint enforcement (7 vertices, 9 edges)
- Zero-cost evaluation (DB lookup)
- 423K pre-evaluated architectures

---

## Customization

### Changing Colors
Edit the `fillcolor` attributes in `.dot` files:
```dot
node [fillcolor="#3498db", fontcolor=white];
```

Color palette used:
- **Blue** `#3498db`: SearchSpace components
- **Green** `#2ecc71`: Optimizer components
- **Orange** `#f39c12`: Evaluator components
- **Purple** `#9b59b6`: Network/Graph components
- **Red** `#e74c3c`: NASController (orchestration)
- **Gray** `#95a5a6`: Infrastructure/utilities

### Adjusting Layout
Modify spacing parameters:
```dot
nodesep=1.0;   // Horizontal spacing between nodes
ranksep=1.2;   // Vertical spacing between ranks
```

### Fonts
Change globally:
```dot
node [fontname="Arial", fontsize=10];
edge [fontname="Arial", fontsize=9];
```

Common alternatives: `Helvetica`, `Times`, `Courier`, `Arial`

---

## LaTeX Integration

### Include in LaTeX Document
```latex
\usepackage{graphicx}

\begin{figure}[htbp]
    \centering
    \includegraphics[width=\textwidth]{01_high_level_architecture.pdf}
    \caption{NASKit High-Level System Architecture}
    \label{fig:naskit-arch}
\end{figure}
```

### Compile for LaTeX (PDF)
```bash
# Generate PDFs with tight bounding boxes
for file in *.dot; do
    dot -Tpdf "$file" | pdfcrop - "${file%.dot}.pdf"
done
```

*(Requires `pdfcrop` from TeX distribution)*

---

## Troubleshooting

### Issue: "command not found: dot"
**Solution:** Install Graphviz (see Installation section)

### Issue: Fonts not rendering correctly
**Solution:** Use standard fonts (Helvetica, Times) or install custom fonts system-wide

### Issue: Overlapping nodes/edges
**Solution:**
- Increase `nodesep` and `ranksep`
- Try different layout engine (`neato`, `fdp`)
- Add manual `rank` constraints

### Issue: Large file sizes (PNG)
**Solution:** Use SVG or PDF for vector graphics, or reduce DPI:
```bash
dot -Tpng -Gdpi=150 diagram.dot -o diagram.png
```

---

## File Format Reference

All `.dot` files follow standard Graphviz syntax:
- **Comments:** `// comment` or `/* multi-line */`
- **Nodes:** `node_id [attribute=value, ...]`
- **Edges:** `node1 -> node2 [label="text"]`
- **Subgraphs:** `subgraph cluster_name { ... }`
- **Attributes:** See [Graphviz documentation](https://graphviz.org/doc/info/attrs.html)

---

## Export Formats Supported

| Format | Extension | Use Case |
|--------|-----------|----------|
| PDF | `.pdf` | Papers, high-quality printing |
| SVG | `.svg` | Web, scalable graphics |
| PNG | `.png` | Presentations, docs |
| EPS | `.eps` | LaTeX (legacy) |
| PS | `.ps` | PostScript printing |
| JSON | `.json` | Programmatic processing |

---

## Credits

Diagrams created for **NASKit: A Modular Framework for Neural Architecture Search**
Author: Mohamed Shahawy
Institution: [Your University/Institution]
Date: 2026

Generated using Graphviz - https://graphviz.org/
