# NASKit High-Level System Architecture

```mermaid
graph TB
    subgraph "User Interface Layer"
        USER[User Configuration]
        TASK_DEF[Task Definition]
    end

    subgraph "Orchestration Layer"
        NAS_CTRL[NASController]
        style NAS_CTRL fill:#e74c3c,stroke:#c0392b,color:#fff
    end

    subgraph "Core Components Layer"
        SEARCH_SPACE[SearchSpace<br/>MacroSearchSpace<br/>NASBenchSearchSpace<br/>CellSearchSpace]
        OPTIMIZER[Optimizer<br/>RandomSearch<br/>GeneticAlgorithms<br/>ReinforcementLearning]
        EVALUATOR[Evaluator<br/>ImageClassificationEvaluator<br/>QueryableBenchmarkEvaluator]

        style SEARCH_SPACE fill:#3498db,stroke:#2980b9,color:#fff
        style OPTIMIZER fill:#2ecc71,stroke:#27ae60,color:#fff
        style EVALUATOR fill:#f39c12,stroke:#d68910,color:#fff
    end

    subgraph "Primitives Layer"
        NETWORK[Network<br/>nn.Module + nx.DiGraph]
        OPERATIONS[Operations<br/>SpatialOps<br/>ReductionOps<br/>CompositeOps]
        METRICS[Metrics<br/>ModelMetrics<br/>OptimizerMetrics<br/>EvaluationMetrics]
        TASK[Task<br/>VisionTask<br/>AudioTask<br/>TextTask]

        style NETWORK fill:#9b59b6,stroke:#8e44ad,color:#fff
        style OPERATIONS fill:#1abc9c,stroke:#16a085,color:#fff
        style METRICS fill:#34495e,stroke:#2c3e50,color:#fff
        style TASK fill:#e67e22,stroke:#d35400,color:#fff
    end

    subgraph "Infrastructure Layer"
        GRAPH_UTILS[Graph Utilities<br/>DAG Validation<br/>Topology Enforcement<br/>Shape Propagation]
        SERIALIZATION[Serialization<br/>Metadata System<br/>JSON Export<br/>Checkpointing]
        LOGGING[Logging & Monitoring<br/>Training Logs<br/>System Metrics]

        style GRAPH_UTILS fill:#95a5a6,stroke:#7f8c8d,color:#000
        style SERIALIZATION fill:#95a5a6,stroke:#7f8c8d,color:#000
        style LOGGING fill:#95a5a6,stroke:#7f8c8d,color:#000
    end

    %% User Interface connections
    USER --> TASK_DEF
    TASK_DEF --> NAS_CTRL

    %% Orchestration connections
    NAS_CTRL --> OPTIMIZER
    NAS_CTRL --> EVALUATOR
    NAS_CTRL -.configures.-> TASK

    %% Core Component interactions
    OPTIMIZER <--> SEARCH_SPACE
    SEARCH_SPACE --> NETWORK
    EVALUATOR --> NETWORK
    TASK --> SEARCH_SPACE

    %% Primitives Layer connections
    NETWORK --> OPERATIONS
    EVALUATOR --> METRICS
    OPTIMIZER --> METRICS

    %% Infrastructure usage
    SEARCH_SPACE --> GRAPH_UTILS
    NETWORK --> GRAPH_UTILS
    NETWORK --> SERIALIZATION
    METRICS --> SERIALIZATION
    EVALUATOR --> LOGGING

    %% Extension points (dashed)
    SEARCH_SPACE -.extends.-> GRAPH_UTILS
    OPTIMIZER -.extends.-> METRICS
    OPERATIONS -.extends.-> NETWORK

    %% Annotations
    classDef extensionPoint stroke-dasharray: 5 5
    class SEARCH_SPACE,OPTIMIZER,EVALUATOR,OPERATIONS extensionPoint
```

## Key Architectural Principles

### **Layered Separation of Concerns**
- **User Layer**: High-level task configuration
- **Orchestration**: Central NASController coordinates components
- **Core Components**: Pluggable search, optimization, evaluation strategies
- **Primitives**: Reusable building blocks (operations, networks, metrics)
- **Infrastructure**: Shared utilities for graph operations and persistence

### **Extension Points** (dashed borders)
All core components inherit from abstract base classes:
- `BaseSearchSpace` → Custom search space implementations
- `BaseOptimizer` → Novel search algorithms
- `BaseEvaluator` → Domain-specific evaluation strategies
- `BaseOperation` → New neural network operations

### **Data Flow**
- **Downward** (control): User config → NASController → Core Components → Primitives
- **Upward** (results): Metrics → Core Components → NASController → User

### **Key Innovation Areas**
- 🔵 **SearchSpace**: Deterministic shape-aware sampling
- 🟢 **Optimizer**: Selector-based guidance mechanism
- 🟣 **Network**: Hybrid PyTorch-NetworkX architecture
- ⚫ **Metrics**: Multi-objective scoring framework
