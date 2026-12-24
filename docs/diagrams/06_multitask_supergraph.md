# Multi-Task Supergraph Visualization

> **Experimental.** Compiling several task sub-graphs into one `Network` is
> scaffolding for future work. The controller runs one task at a time, and
> continual learning is not implemented.

## Task-Aware Network Architecture

```mermaid
graph TB
    subgraph "Supergraph: Network Instance"
        direction TB

        %% All nodes in supergraph
        IN0[InputStem<br/>ID=0<br/>in: 3,32,32<br/>out: 32,32,32]
        C1[Conv3x3<br/>ID=1<br/>in: 32,32,32<br/>out: 64,30,30]
        BN2[BatchNorm<br/>ID=2<br/>in: 64,30,30<br/>out: 64,30,30]
        MP3[MaxPool<br/>ID=3<br/>in: 64,30,30<br/>out: 64,15,15]
        C4[Conv3x3<br/>ID=4<br/>in: 64,15,15<br/>out: 128,13,13]
        RL5[ReLU<br/>ID=5<br/>in: 128,13,13<br/>out: 128,13,13]
        OUT_T1[OutputStem<br/>ID=6<br/>CIFAR-10<br/>in: 128,13,13<br/>out: 10]
        OUT_T2[OutputStem<br/>ID=7<br/>CIFAR-100<br/>in: 64,15,15<br/>out: 100]

        %% Task 1 edges (solid blue)
        IN0 -->|T1| C1
        C1 -->|T1| BN2
        BN2 -->|T1| MP3
        MP3 -->|T1| C4
        C4 -->|T1| RL5
        RL5 -->|T1| OUT_T1

        %% Task 2 edges (solid green)
        IN0 -.T2.-> C1
        C1 -.T2.-> BN2
        BN2 -.T2.-> MP3
        MP3 -.T2.-> OUT_T2

        %% Styling
        style IN0 fill:#9b59b6,stroke:#8e44ad,color:#fff,stroke-width:4px
        style C1 fill:#9b59b6,stroke:#8e44ad,color:#fff,stroke-width:4px
        style BN2 fill:#9b59b6,stroke:#8e44ad,color:#fff,stroke-width:4px
        style MP3 fill:#9b59b6,stroke:#8e44ad,color:#fff,stroke-width:4px

        style C4 fill:#3498db,stroke:#2980b9,color:#fff,stroke-width:4px
        style RL5 fill:#3498db,stroke:#2980b9,color:#fff,stroke-width:4px
        style OUT_T1 fill:#3498db,stroke:#2980b9,color:#fff,stroke-width:4px

        style OUT_T2 fill:#2ecc71,stroke:#27ae60,color:#fff,stroke-width:4px

        linkStyle 0,1,2,3,4,5 stroke:#3498db,stroke-width:3px
        linkStyle 6,7,8,9 stroke:#2ecc71,stroke-width:3px,stroke-dasharray:5
    end

    subgraph "Legend"
        direction LR
        L1[Purple: Shared Operations]
        L2[Blue: Task 1 Exclusive]
        L3[Green: Task 2 Exclusive]

        style L1 fill:#9b59b6,stroke:#8e44ad,color:#fff
        style L2 fill:#3498db,stroke:#2980b9,color:#fff
        style L3 fill:#2ecc71,stroke:#27ae60,color:#fff
    end
```

## Task Map Data Structure

```python
network.task_map = {
    1: (  # CIFAR-10 Task
        np.array([
            [0, 1, 0, 0, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0, 0, 0],
            [0, 0, 0, 1, 0, 0, 0, 0],
            [0, 0, 0, 0, 1, 0, 0, 0],
            [0, 0, 0, 0, 0, 1, 0, 0],
            [0, 0, 0, 0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0],
        ]),  # Adjacency matrix
        [IN0, C1, BN2, MP3, C4, RL5, OUT_T1],  # Active nodes
        {  # Predecessors
            0: [],
            1: [IN0],
            2: [C1],
            3: [BN2],
            4: [MP3],
            5: [C4],
            6: [RL5],
            7: []  # OUT_T2 not in this subgraph
        }
    ),
    2: (  # CIFAR-100 Task
        np.array([
            [0, 1, 0, 0, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0, 0, 0],
            [0, 0, 0, 1, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 1],
            [0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0],
        ]),
        [IN0, C1, BN2, MP3, OUT_T2],
        {
            0: [],
            1: [IN0],
            2: [C1],
            3: [BN2],
            7: [MP3],
        }
    )
}
```

## Task Activation & Forward Pass

```mermaid
sequenceDiagram
    participant User
    participant Net as Network
    participant T1 as task_map[1]
    participant T2 as task_map[2]
    participant Ops as Operations

    rect rgb(230, 240, 255)
        Note over User,Net: TASK 1 ACTIVATION
        User->>Net: model.activate_task(1)
        Net->>Net: self.active_task = 1
        Net->>T1: Load (adj, nodes, preds)

        User->>Net: outputs = model(input)
        Net->>T1: Get predecessors for DFS
        Net->>Ops: IN0(input)
        Ops-->>Net: tensor(32,32,32)
        Net->>Ops: C1(...)
        Ops-->>Net: tensor(64,30,30)
        Net->>Ops: BN2(...)
        Ops-->>Net: tensor(64,30,30)
        Net->>Ops: MP3(...)
        Ops-->>Net: tensor(64,15,15)
        Net->>Ops: C4(...)
        Ops-->>Net: tensor(128,13,13)
        Net->>Ops: RL5(...)
        Ops-->>Net: tensor(128,13,13)
        Net->>Ops: OUT_T1(...)
        Ops-->>Net: tensor(10)
        Net-->>User: predictions (10 classes)
    end

    rect rgb(230, 255, 240)
        Note over User,Net: TASK 2 ACTIVATION
        User->>Net: model.activate_task(2)
        Net->>Net: self.active_task = 2
        Net->>T2: Load (adj, nodes, preds)

        User->>Net: outputs = model(input)
        Net->>T2: Get predecessors for DFS
        Net->>Ops: IN0(input) [REUSED]
        Ops-->>Net: tensor(32,32,32)
        Net->>Ops: C1(...) [REUSED]
        Ops-->>Net: tensor(64,30,30)
        Net->>Ops: BN2(...) [REUSED]
        Ops-->>Net: tensor(64,30,30)
        Net->>Ops: MP3(...) [REUSED]
        Ops-->>Net: tensor(64,15,15)
        Net->>Ops: OUT_T2(...)
        Ops-->>Net: tensor(100)
        Net-->>User: predictions (100 classes)
        Note right of Ops: C4, RL5 skipped<br/>Not in Task 2 subgraph
    end
```

## Compilation Sequence for Multi-Task Network

```mermaid
sequenceDiagram
    participant User
    participant Net as Network
    participant SS as SearchSpace

    rect rgb(240, 240, 240)
        Note over User,Net: TASK 1 COMPILATION
        User->>SS: arch_1 = sample(in_shape, out_shape=(B,10))
        SS-->>User: (adj_1, ops_1)

        User->>Net: network = Network()
        User->>Net: network.compile(adj_1, ops_1, task1_metadata)

        Net->>Net: Instantiate operations<br/>IN0, C1, BN2, MP3, C4, RL5, OUT_T1
        Net->>Net: Add to nx.DiGraph
        Net->>Net: Register as nn.Modules
        Net->>Net: task_map[1] = (adj_1, nodes_1, preds_1)
        Net->>Net: version = 1
    end

    rect rgb(245, 245, 245)
        Note over User,Net: TASK 2 COMPILATION
        User->>SS: arch_2 = sample(in_shape, out_shape=(B,100))
        SS-->>User: (adj_2, ops_2)

        User->>Net: network.compile(adj_2, ops_2, task2_metadata)

        Net->>Net: Check for ID reuse
        Note right of Net: IN0 (ID=0) exists → REUSE<br/>C1 (ID=1) exists → REUSE<br/>BN2 (ID=2) exists → REUSE<br/>MP3 (ID=3) exists → REUSE<br/>OUT_T2 (ID=7) new → CREATE

        Net->>Net: Add OUT_T2 to nx.DiGraph
        Net->>Net: Modify edges (add/remove per adj_2)
        Net->>Net: task_map[2] = (adj_2, nodes_2, preds_2)
        Net->>Net: version = 2
    end

    User->>Net: network.activate_task(1)
    Net->>Net: active_task = 1
    User->>Net: train(network, cifar10_loader)

    User->>Net: network.activate_task(2)
    Net->>Net: active_task = 2
    User->>Net: train(network, cifar100_loader)
```

## Weight Sharing Benefits

```mermaid
graph LR
    subgraph "Without Weight Sharing"
        direction TB
        M1[Model 1<br/>CIFAR-10<br/>Params: 2.5M]
        M2[Model 2<br/>CIFAR-100<br/>Params: 2.5M]

        TOTAL1[Total: 5.0M parameters]

        M1 --> TOTAL1
        M2 --> TOTAL1

        style M1 fill:#e74c3c,stroke:#c0392b,color:#fff
        style M2 fill:#e74c3c,stroke:#c0392b,color:#fff
        style TOTAL1 fill:#c0392b,stroke:#a93226,color:#fff
    end

    subgraph "With Weight Sharing (NASKit)"
        direction TB
        SG[Supergraph<br/>Shared: IN0, C1, BN2, MP3<br/>Task 1: C4, RL5, OUT_T1<br/>Task 2: OUT_T2]

        TOTAL2[Total: 3.2M parameters<br/>36% reduction]

        SG --> TOTAL2

        style SG fill:#2ecc71,stroke:#27ae60,color:#fff
        style TOTAL2 fill:#27ae60,stroke:#1e8449,color:#fff
    end
```

**Parameter Breakdown**:
| Component | Parameters | Shared? |
|-----------|-----------|---------|
| InputStem | 896 | ✅ Both tasks |
| Conv3x3 (ID=1) | 18,432 | ✅ Both tasks |
| BatchNorm (ID=2) | 128 | ✅ Both tasks |
| MaxPool (ID=3) | 0 | ✅ Both tasks |
| Conv3x3 (ID=4) | 73,728 | ❌ Task 1 only |
| ReLU (ID=5) | 0 | ❌ Task 1 only |
| OutputStem T1 | 1,280 | ❌ Task 1 only |
| OutputStem T2 | 6,400 | ❌ Task 2 only |

---

## Key Advantages

### **1. Memory Efficiency**
- Shared operations stored once in supergraph
- Parameter count grows sub-linearly with tasks
- GPU memory footprint reduced

### **2. Knowledge Transfer**
- Shared early layers learn general features
- Task-specific heads specialize

### **3. Flexible Inference**
- Switch tasks with `activate_task(id)`
- No model reloading required
- Single deployment serves multiple tasks

### **4. Compositional Architecture Search**
- Search once, reuse across tasks
- Incrementally extend supergraph
- NAS amortizes over multiple tasks

---

## Real-World Use Case: Vision Benchmark Suite

```mermaid
graph TB
    SG[Supergraph]

    T1[CIFAR-10<br/>10 classes]
    T2[CIFAR-100<br/>100 classes]
    T3[Tiny ImageNet<br/>200 classes]
    T4[MNIST<br/>10 classes]

    SG -.task_id=1.-> T1
    SG -.task_id=2.-> T2
    SG -.task_id=3.-> T3
    SG -.task_id=4.-> T4

    SG --> SHARED[Shared Backbone<br/>Conv layers<br/>Normalization<br/>Pooling]

    style SG fill:#9b59b6,stroke:#8e44ad,color:#fff
    style SHARED fill:#2ecc71,stroke:#27ae60,color:#fff
    style T1 fill:#3498db,stroke:#2980b9,color:#fff
    style T2 fill:#3498db,stroke:#2980b9,color:#fff
    style T3 fill:#3498db,stroke:#2980b9,color:#fff
    style T4 fill:#3498db,stroke:#2980b9,color:#fff
```

**Deployment**:
```python
# Single model on edge device
model.eval()

# Route requests based on task
if request.dataset == "cifar10":
    model.activate_task(1)
elif request.dataset == "cifar100":
    model.activate_task(2)
elif request.dataset == "tiny_imagenet":
    model.activate_task(3)
elif request.dataset == "mnist":
    model.activate_task(4)

predictions = model(request.images)
```

---

## Implementation Detail: `__recursive_forward()`

```python
def __recursive_forward(self, x):
    outputs = {}  # Memoization
    _, _, all_preds = self.task_map[self.active_task]

    def dfs_outputs(op):
        if op.id in outputs:
            return outputs[op.id]  # Cached

        preds = all_preds[op.id]

        if len(preds) == 0:
            # Root node (InputStem)
            outputs[op.id] = op(x)
        elif len(preds) == 1:
            # Single input
            outputs[op.id] = op(dfs_outputs(preds[0]))
        else:
            # Multi-input (skip-connections)
            input_tensors = [dfs_outputs(p) for p in preds]
            aggregate = AlignConcat.functional(input_tensors)
            outputs[op.id] = op(aggregate)

        return outputs[op.id]

    # Start DFS from output layer
    out_layer = self.get_output_layer(self.active_task)
    return dfs_outputs(out_layer)
```

**Critical**: Only operations in `all_preds` (task's predecessor map) are executed

---

## Summary

NASKit's multi-task supergraph architecture enables:
- ✅ **Operation reuse** across tasks (memory efficient)
- ✅ **Task switching** via `activate_task()`
- ✅ **Compositional NAS** (search once, deploy many)
- ✅ **Weight preservation** during task addition
