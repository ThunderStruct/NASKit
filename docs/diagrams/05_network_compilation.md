# Network Architecture Compilation Diagram

## From Specification to Trainable PyTorch Model

```mermaid
graph TB
    subgraph "INPUT: Architecture Specification"
        ADJ["Adjacency Matrix<br/>(numpy.ndarray)<br/>[[0,1,1,0,0]<br/> [0,0,0,1,0]<br/> [0,0,0,1,1]<br/> [0,0,0,0,1]<br/> [0,0,0,0,0]]"]
        OPS["Operations List<br/>(PartialWrappers)<br/>[InputStem(...),<br/> Conv3x3(...),<br/> MaxPool(...),<br/> ReLU(...),<br/> OutputStem(...)]"]
        META["TaskMetadata<br/>id=1, version=1<br/>in_shape=(B,3,32,32)<br/>out_shape=(B,10)"]
    end

    subgraph "COMPILATION PROCESS: network.compile(adj, ops, metadata)"
        direction TB

        INIT[Initialize Network<br/>nn.Module.__init__<br/>nx.DiGraph.__init__]

        subgraph "Phase 1: Operation Instantiation"
            CHECK_EXIST{For each op:<br/>Check if ID exists<br/>in graph?}
            COMPILE_NEW[Compile PartialWrapper<br/>op kwargs<br/>→ BaseOperation instance]
            REUSE[Reuse existing<br/>operation instance]
            SPECIAL{Is OutputStem?}
            RESHAPE[Reshape OutputStem<br/>preserve weights<br/>new num_classes]
            ADD_TO_LIST[Add to compiled_ops list]
        end

        subgraph "Phase 2: Graph Construction"
            UPDATE_START[__update_graph adj, ops]

            FILTER_NEW[Filter new nodes<br/>not in self.nodes]
            REG_MODULE["For each new op:<br/>self.add_module<br/>f'op_{op.id}', op"]
            ADD_NODES["Add to nx.DiGraph<br/>self.add_nodes_from<br/>node, signature"]

            SYNC_EDGES{For each adj[i][j]}
            EDGE_EXISTS{adj[i][j] == 1?}
            ADD_EDGE[Add edge if missing<br/>self.add_edge op_i, op_j]
            REM_EDGE[Remove edge if exists<br/>self.remove_edge op_i, op_j]

            COMPUTE_PREDS["Compute predecessors<br/>preds[op_j] = [op_i, ...]"]

            ISOLATES{Find isolated nodes<br/>degree == 0?}
            REM_ISOLATES[Remove from graph<br/>and nn.Module registry]
        end

        subgraph "Phase 3: Task Registration"
            STORE_SUBGRAPH["task_map[task.id] =<br/> adj_matrix,<br/> subgraph_nodes,<br/> predecessors"]
            APPEND_META[tasks_metadata.append<br/>task_metadata]
            UPDATE_METRICS[metrics.set_model_metadata<br/>self.metadata]
            INC_VERSION[version += 1]
        end
    end

    subgraph "OUTPUT: Compiled Network"
        NET_OBJ["Network Instance<br/>(nn.Module + nx.DiGraph)"]

        subgraph "Network Properties"
            NODES["Nodes<br/>(BaseOperation instances)<br/>Registered as nn.Modules"]
            EDGES["Edges<br/>(Connectivity from adj_matrix)"]
            TASK_MAP["task_map<br/>{1: (adj, nodes, preds)}"]
            PARAMS["Learnable Parameters<br/>From self.parameters"]
        end

        ACTIVATE["network.activate_task(1)"]
        READY["Ready for Training<br/>model.cuda<br/>model.forward x"]
    end

    %% Flow connections
    ADJ --> INIT
    OPS --> INIT
    META --> INIT

    INIT --> CHECK_EXIST
    CHECK_EXIST -->|No| COMPILE_NEW
    CHECK_EXIST -->|Yes| SPECIAL

    COMPILE_NEW --> ADD_TO_LIST
    SPECIAL -->|Yes| RESHAPE
    SPECIAL -->|No| REUSE
    RESHAPE --> ADD_TO_LIST
    REUSE --> ADD_TO_LIST

    ADD_TO_LIST --> UPDATE_START

    UPDATE_START --> FILTER_NEW
    FILTER_NEW --> REG_MODULE
    REG_MODULE --> ADD_NODES

    ADD_NODES --> SYNC_EDGES
    SYNC_EDGES --> EDGE_EXISTS
    EDGE_EXISTS -->|Yes| ADD_EDGE
    EDGE_EXISTS -->|No| REM_EDGE
    ADD_EDGE --> COMPUTE_PREDS
    REM_EDGE --> COMPUTE_PREDS

    COMPUTE_PREDS --> ISOLATES
    ISOLATES -->|Found| REM_ISOLATES
    ISOLATES -->|None| STORE_SUBGRAPH
    REM_ISOLATES --> STORE_SUBGRAPH

    STORE_SUBGRAPH --> APPEND_META
    APPEND_META --> UPDATE_METRICS
    UPDATE_METRICS --> INC_VERSION

    INC_VERSION --> NET_OBJ
    NET_OBJ --> NODES
    NET_OBJ --> EDGES
    NET_OBJ --> TASK_MAP
    NET_OBJ --> PARAMS

    NET_OBJ --> ACTIVATE
    ACTIVATE --> READY

    %% Styling
    style ADJ fill:#3498db,stroke:#2980b9,color:#fff
    style OPS fill:#2ecc71,stroke:#27ae60,color:#fff
    style META fill:#f39c12,stroke:#d68910,color:#fff
    style NET_OBJ fill:#9b59b6,stroke:#8e44ad,color:#fff
    style READY fill:#e74c3c,stroke:#c0392b,color:#fff

    classDef phaseNode fill:#ecf0f1,stroke:#95a5a6,color:#000
    class UPDATE_START,INIT phaseNode
```

## Visual Example: 5-Node Network Compilation

```mermaid
graph LR
    subgraph "Before Compilation"
        direction TB
        A1["Adjacency Matrix<br/>5×5 upper triangular"]
        O1["PartialWrappers<br/>Not instantiated"]
    end

    subgraph "After Compilation"
        direction TB

        IN[InputStem<br/>id=0<br/>out: 32,32,32]
        C3[Conv3x3<br/>id=1<br/>out: 32,30,30]
        MP[MaxPool<br/>id=2<br/>out: 32,15,15]
        RL[ReLU<br/>id=3<br/>out: 32,15,15]
        OUT[OutputStem<br/>id=4<br/>out: 10]

        IN -->|edge 0→1| C3
        IN -->|edge 0→2| MP
        C3 -->|edge 1→3| RL
        MP -->|edge 2→3| RL
        RL -->|edge 3→4| OUT

        style IN fill:#2ecc71,stroke:#27ae60,color:#fff
        style OUT fill:#e74c3c,stroke:#c0392b,color:#fff
        style C3 fill:#3498db,stroke:#2980b9,color:#fff
        style MP fill:#3498db,stroke:#2980b9,color:#fff
        style RL fill:#f39c12,stroke:#d68910,color:#fff
    end

    A1 -.compile.-> IN
    O1 -.compile.-> IN
```

## Compilation Phases Explained

### **Phase 1: Operation Instantiation**

**Purpose**: Convert `PartialWrapper` → `BaseOperation` instances

**Key Logic**:
```python
for op in operations:
    temp_compiled = op()  # Call partial wrapper

    # Check for ID reuse (operation sharing across tasks)
    for existing_op in self.nodes():
        if existing_op.id == temp_compiled.id:
            # Special case: OutputStem needs reshaping
            if isinstance(existing_op, OutputStem):
                existing_op.reshape(in_shape, num_classes)
            compiled_ops.append(existing_op)  # Reuse
            break
    else:
        compiled_ops.append(temp_compiled)  # New operation
```

**Benefits**:
- **Operation Sharing**: Reuse operations across multiple tasks
- **Weight Preservation**: OutputStem reshaping maintains learned weights
- **Memory Efficiency**: Avoid duplicate instantiation

---

### **Phase 2: Graph Construction**

**Purpose**: Sync `nx.DiGraph` structure with adjacency matrix

#### **Step 2.1: Add New Nodes**
```python
# Filter operations not already in graph
nodes_to_add = [op for op in compiled_ops
                if not any(existing.id == op.id
                          for existing in self.nodes())]

# Register as PyTorch modules
for node in nodes_to_add:
    self.add_module(f'op_{node.id}', node)

# Add to NetworkX graph with signature attribute
self.add_nodes_from([
    (node, {'signature': node.metadata.signature})
    for node in nodes_to_add
])
```

**Why `add_module`?**
- Enables `self.parameters()` to discover trainable weights
- PyTorch's autograd tracks gradients automatically

#### **Step 2.2: Synchronize Edges**
```python
for i in range(len(adj_matrix)):
    for j in range(len(adj_matrix)):
        op_i = self.get_node_by_id(ops[i].id)
        op_j = self.get_node_by_id(ops[j].id)

        if adj_matrix[i][j] == 1:
            if not self.has_edge(op_i, op_j):
                self.add_edge(op_i, op_j)  # Add missing edge
        else:
            if self.has_edge(op_i, op_j):
                self.remove_edge(op_i, op_j)  # Remove unwanted edge
```

**Critical**: Bidirectional sync ensures graph matches adjacency matrix

#### **Step 2.3: Compute Predecessors**
```python
preds = defaultdict(list)
for i in range(len(adj_matrix)):
    for j in range(len(adj_matrix)):
        if adj_matrix[i][j] == 1:
            preds[op_j.id].append(op_i)
```

**Memoization**: Stored in `task_map` to avoid recursive computation during `forward()`

#### **Step 2.4: Remove Isolates**
```python
isolated_nodes = list(nx.isolates(self))
self.remove_nodes_from(isolated_nodes)

for node in isolated_nodes:
    delattr(self, f'op_{node.id}')  # Unregister from nn.Module
```

**Reason**: Edge removal during multi-task compilation may create orphans

---

### **Phase 3: Task Registration**

**Purpose**: Enable task-aware multi-task models

```python
self.task_map[task.id] = (
    adj_matrix,           # Topology for this task
    subgraph_nodes,       # Active operations
    predecessors          # Precomputed for forward()
)

self.tasks_metadata.append(task_metadata)
self.metrics.set_model_metadata(self.metadata)
self.version += 1  # Track model mutations
```

**`task_map` Structure**:
```python
{
    1: (
        np.array([[0,1,1],[0,0,1],[0,0,0]]),  # adj_matrix
        [InputStem, Conv3x3, OutputStem],      # nodes
        {0: [], 1: [InputStem], 2: [InputStem, Conv3x3]}  # preds
    ),
    2: (...)  # Different task's subgraph
}
```

---

## Forward Pass Using Compiled Network

```mermaid
sequenceDiagram
    participant User
    participant Net as Network
    participant Task as task_map[active_task]
    participant Ops as Operations (nodes)

    User->>Net: model(input_tensor)
    Net->>Net: assert active_task is not None
    Net->>Task: Get (adj, nodes, preds)
    Net->>Net: outputs = {} (memoization dict)

    Net->>Net: dfs_outputs(output_layer)

    loop Recursive DFS
        alt op.id in outputs
            Net->>Net: return outputs[op.id]
        else if len(preds[op]) == 0
            Net->>Ops: op(input_tensor)
            Ops-->>Net: outputs[op.id]
        else if len(preds[op]) == 1
            Net->>Net: dfs_outputs(preds[0])
            Net->>Ops: op(outputs[preds[0]])
            Ops-->>Net: outputs[op.id]
        else Multi-input
            loop For each pred
                Net->>Net: dfs_outputs(pred)
            end
            Net->>Net: AlignConcat.functional(inputs)
            Net->>Ops: op(concatenated)
            Ops-->>Net: outputs[op.id]
        end
    end

    Net-->>User: outputs[output_layer.id]
```

**Key Optimizations**:
1. **Memoization**: `outputs` dict prevents redundant computations
2. **DFS Ordering**: Ensures all prerequisites computed before current node
3. **AlignConcat**: Handles multi-input nodes with shape mismatches

---

## PyTorch Integration Points

### **Custom `parameters()` Override**
```python
def parameters(self, recurse=True):
    for node in self.nodes():  # Traverse nx.DiGraph
        if isinstance(node, nn.Module):
            for param in node.parameters(recurse):
                yield param
```

**Why?**: PyTorch doesn't know about `nx.DiGraph` node storage

### **Custom `cuda()` / `cpu()` Methods**
```python
def cuda(self, device=None):
    for node in self.nodes():
        if isinstance(node, nn.Module):
            node.cuda(device)
    return self
```

**Reason**: Must manually propagate device assignment to graph nodes

---

## Multi-Task Supergraph Example

```mermaid
graph TB
    subgraph "Task 1 Subgraph (Blue)"
        I1[InputStem]
        C1[Conv3x3]
        O1[OutputStem-10]

        I1 --> C1
        C1 --> O1

        style I1 fill:#3498db,stroke:#2980b9,color:#fff
        style C1 fill:#3498db,stroke:#2980b9,color:#fff
        style O1 fill:#3498db,stroke:#2980b9,color:#fff
    end

    subgraph "Task 2 Subgraph (Green)"
        I2[InputStem]
        C2[Conv3x3]
        MP2[MaxPool]
        O2[OutputStem-5]

        I2 --> C2
        C2 --> MP2
        MP2 --> O2

        style I2 fill:#2ecc71,stroke:#27ae60,color:#fff
        style C2 fill:#2ecc71,stroke:#27ae60,color:#fff
        style MP2 fill:#2ecc71,stroke:#27ae60,color:#fff
        style O2 fill:#2ecc71,stroke:#27ae60,color:#fff
    end

    subgraph "Shared Operations (Purple)"
        ISH[InputStem<br/>Shared ID=0]
        CSH[Conv3x3<br/>Shared ID=1]

        style ISH fill:#9b59b6,stroke:#8e44ad,color:#fff
        style CSH fill:#9b59b6,stroke:#8e44ad,color:#fff
    end

    I1 -.same instance.-> ISH
    I2 -.same instance.-> ISH
    C1 -.same instance.-> CSH
    C2 -.same instance.-> CSH
```

**Operation Reuse**:
- `InputStem` and `Conv3x3` have same ID → shared weights
- `OutputStem` instances differ (different num_classes)
- `activate_task(1)` uses blue edges, `activate_task(2)` uses green edges

---

## Key Takeaways

1. **Lazy Compilation**: Operations stored as `PartialWrapper` until `compile()`
2. **Operation Sharing**: ID-based reuse shares operations between task sub-graphs
3. **Hybrid Structure**: `nn.Module` + `nx.DiGraph` → best of both worlds
4. **Task Switching**: `activate_task()` changes active subgraph for forward pass
5. **Memoized Predecessors**: Stored in `task_map` for efficient forward()
6. **PyTorch Compatibility**: Custom overrides for `parameters()`, `cuda()`, `cpu()`
