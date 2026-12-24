# Search Space Sampling Flowchart

## Novel Deterministic Shape-Aware Sampling Algorithm

```mermaid
flowchart TD
    START([START: sample<br/>in_shape, out_shape])
    style START fill:#2ecc71,stroke:#27ae60,color:#fff

    INIT_ATTEMPT[attempt = 0]
    CHECK_ATTEMPTS{attempt <<br/>max_attempts?}

    %% Topology Generation Phase
    GEN_TOPO[Generate Random Topology<br/>np.random.choice for adj_matrix]
    UPPER_TRI[Enforce Upper Triangular<br/>np.triu adj_matrix, k=1]
    PRED_SUCC[Compute Predecessor/<br/>Successor Lists]

    CHECK_CONNECTIVITY[Check Node Connectivity]
    FIX_CONN{Node has inputs<br/>but no outputs?}
    CONNECT_OUT[Connect to Output Node]
    FIX_IN{Node has outputs<br/>but no inputs?}
    CONNECT_IN[Connect to Input Node]

    TRIM_ISO[Trim Isolate Nodes<br/>trim_isolate_nodes]
    ROOTED_TREE{dag_is_rooted_tree?<br/>Single root/output<br/>Path exists?}

    %% Operation Assignment Phase
    INIT_OPS[Initialize operations list<br/>ops = None × num_vertices]
    SET_INPUT[ops0 = InputStem<br/>in_shape]
    SET_OUTPUT_IDX[Find output node<br/>out_idx = node with 0 successors]
    COMPUTE_TOPO[Compute Topological Orders<br/>get_topological_orders]

    DFS_START[Start DFS from out_idx]
    DFS_NODE[Visit Node: op_idx]

    MEMO_CHECK{ops op_idx<br/>already assigned?}
    RETURN_SHAPE[Return out_shape<br/>memoized]

    COUNT_PRED{len pred<br/>op_idx?}
    SINGLE_INPUT[Single Input<br/>in_shape = DFS pred0]
    MULTI_INPUT[Multiple Inputs<br/>shapes = DFS each pred]
    ALIGN_CONCAT[in_shape = AlignConcat.<br/>compute_shape shapes]

    IS_OUTPUT{op_idx ==<br/>out_idx?}
    SET_OUTPUT_OP[ops op_idx = OutputStem<br/>in_shape, num_classes]

    %% Operation Filtering
    FILTER_OPS[For each operation in SearchSpace]
    GET_PARTIALS[Get valid partials for in_shape<br/>operation.get_partials in_shape]
    INTERSECT{PartialWrapper<br/>provided?}
    FILTER_MATCH[Filter partials matching<br/>provided wrapper]
    ADD_VALID[Add to valid_partials]

    VALID_CHECK{len valid_partials<br/>> 0?}
    RAISE_INVALID[Raise InvalidArchitectureException<br/>code=2: No valid operation]

    %% Weight Hook Stack
    INIT_WEIGHTS[weights_dict = uniform 1.0<br/>for all valid_partials]
    HOOK_LOOP{More hooks<br/>in stack?}
    APPLY_HOOK[hook_func weights_dict,<br/>topological_order, max_depth,<br/>predecessors, in_shape]
    NORMALIZE_WEIGHTS[Normalize weights<br/>sum weights_dict = 1.0]

    ZERO_WEIGHTS{sum weights_dict<br/>== 0?}
    RAISE_ZERO[Raise InvalidArchitectureException<br/>code=2: All weights zero]

    %% Mutation Logic (Optional)
    MUTATION_CHECK{parent_operations<br/>provided?}
    FIND_MATCHES[Find parent_matches<br/>matching parent_partial]
    IS_MUTATION_IDX{op_idx ==<br/>mutation_idx?}
    FILTER_NON_MATCH[Filter out parent matches<br/>force different operation]
    REUSE_PARENT[chosen_partial =<br/>parent_matches 0]

    %% Selection
    CHOSEN_CHECK{chosen_partial<br/>== None?}
    SELECTOR_CHECK{selector<br/>provided?}
    SELECTOR_CALL[chosen_partial = selector<br/>choice_id, choices, weights, context]
    RANDOM_CHOICE[chosen_partial = np.random.choice<br/>valid_partials, p=weights]

    ASSIGN_OP[ops op_idx = deepcopy chosen_partial]
    ASSIGN_ID{id in<br/>keywords?}
    SET_ID[ops op_idx.keywords id = id_tracker<br/>id_tracker += 1]

    DFS_CONTINUE{All nodes<br/>visited?}

    %% Final Validation
    FINAL_VALID{_architecture_is_valid<br/>adj_matrix, ops?}

    SUCCESS([RETURN<br/>adj_matrix, operations])
    style SUCCESS fill:#2ecc71,stroke:#27ae60,color:#fff

    RETRY[attempt += 1]
    FAIL([RAISE<br/>InvalidArchitectureException<br/>code=3: Max attempts exceeded])
    style FAIL fill:#e74c3c,stroke:#c0392b,color:#fff

    %% Flow connections
    START --> INIT_ATTEMPT
    INIT_ATTEMPT --> CHECK_ATTEMPTS
    CHECK_ATTEMPTS -->|Yes| GEN_TOPO
    CHECK_ATTEMPTS -->|No| FAIL

    GEN_TOPO --> UPPER_TRI
    UPPER_TRI --> PRED_SUCC
    PRED_SUCC --> CHECK_CONNECTIVITY
    CHECK_CONNECTIVITY --> FIX_CONN

    FIX_CONN -->|Yes| CONNECT_OUT
    FIX_CONN -->|No| FIX_IN
    CONNECT_OUT --> FIX_IN

    FIX_IN -->|Yes| CONNECT_IN
    FIX_IN -->|No| TRIM_ISO
    CONNECT_IN --> TRIM_ISO

    TRIM_ISO --> ROOTED_TREE
    ROOTED_TREE -->|No| RETRY
    ROOTED_TREE -->|Yes| INIT_OPS

    INIT_OPS --> SET_INPUT
    SET_INPUT --> SET_OUTPUT_IDX
    SET_OUTPUT_IDX --> COMPUTE_TOPO
    COMPUTE_TOPO --> DFS_START
    DFS_START --> DFS_NODE

    DFS_NODE --> MEMO_CHECK
    MEMO_CHECK -->|Yes| RETURN_SHAPE
    MEMO_CHECK -->|No| COUNT_PRED

    COUNT_PRED -->|1| SINGLE_INPUT
    COUNT_PRED -->|>1| MULTI_INPUT
    SINGLE_INPUT --> IS_OUTPUT
    MULTI_INPUT --> ALIGN_CONCAT
    ALIGN_CONCAT --> IS_OUTPUT

    IS_OUTPUT -->|Yes| SET_OUTPUT_OP
    IS_OUTPUT -->|No| FILTER_OPS

    SET_OUTPUT_OP --> ASSIGN_ID

    FILTER_OPS --> GET_PARTIALS
    GET_PARTIALS --> INTERSECT
    INTERSECT -->|Yes| FILTER_MATCH
    INTERSECT -->|No| ADD_VALID
    FILTER_MATCH --> ADD_VALID
    ADD_VALID --> VALID_CHECK

    VALID_CHECK -->|No| RAISE_INVALID
    VALID_CHECK -->|Yes| INIT_WEIGHTS

    INIT_WEIGHTS --> HOOK_LOOP
    HOOK_LOOP -->|Yes| APPLY_HOOK
    HOOK_LOOP -->|No| MUTATION_CHECK

    APPLY_HOOK --> NORMALIZE_WEIGHTS
    NORMALIZE_WEIGHTS --> ZERO_WEIGHTS
    ZERO_WEIGHTS -->|Yes| RAISE_ZERO
    ZERO_WEIGHTS -->|No| HOOK_LOOP

    MUTATION_CHECK -->|Yes| FIND_MATCHES
    MUTATION_CHECK -->|No| CHOSEN_CHECK
    FIND_MATCHES --> IS_MUTATION_IDX
    IS_MUTATION_IDX -->|Yes| FILTER_NON_MATCH
    IS_MUTATION_IDX -->|No| REUSE_PARENT
    FILTER_NON_MATCH --> CHOSEN_CHECK
    REUSE_PARENT --> CHOSEN_CHECK

    CHOSEN_CHECK -->|Yes| SELECTOR_CHECK
    CHOSEN_CHECK -->|No| ASSIGN_OP

    SELECTOR_CHECK -->|Yes| SELECTOR_CALL
    SELECTOR_CHECK -->|No| RANDOM_CHOICE
    SELECTOR_CALL --> ASSIGN_OP
    RANDOM_CHOICE --> ASSIGN_OP

    ASSIGN_OP --> ASSIGN_ID
    ASSIGN_ID -->|No| SET_ID
    ASSIGN_ID -->|Yes| DFS_CONTINUE
    SET_ID --> DFS_CONTINUE

    DFS_CONTINUE -->|No| DFS_NODE
    DFS_CONTINUE -->|Yes| FINAL_VALID

    FINAL_VALID -->|Yes| SUCCESS
    FINAL_VALID -->|No| RETRY

    RAISE_INVALID -.retry.-> RETRY
    RAISE_ZERO -.retry.-> RETRY
    RETRY --> CHECK_ATTEMPTS

    RETURN_SHAPE -.return to caller.-> DFS_NODE

    %% Styling
    classDef errorNode fill:#e74c3c,stroke:#c0392b,color:#fff
    classDef decisionNode fill:#f39c12,stroke:#d68910,color:#fff
    classDef processNode fill:#3498db,stroke:#2980b9,color:#fff
    classDef hookNode fill:#9b59b6,stroke:#8e44ad,color:#fff

    class RAISE_INVALID,RAISE_ZERO,FAIL errorNode
    class CHECK_ATTEMPTS,ROOTED_TREE,MEMO_CHECK,COUNT_PRED,IS_OUTPUT,VALID_CHECK,FIX_CONN,FIX_IN,ZERO_WEIGHTS,MUTATION_CHECK,IS_MUTATION_IDX,CHOSEN_CHECK,SELECTOR_CHECK,ASSIGN_ID,DFS_CONTINUE,FINAL_VALID,INTERSECT decisionNode
    class GEN_TOPO,UPPER_TRI,PRED_SUCC,TRIM_ISO,INIT_OPS,SET_INPUT,COMPUTE_TOPO,DFS_START,SINGLE_INPUT,MULTI_INPUT,ALIGN_CONCAT,FILTER_OPS,GET_PARTIALS,ASSIGN_OP,SET_ID processNode
    class INIT_WEIGHTS,HOOK_LOOP,APPLY_HOOK,NORMALIZE_WEIGHTS hookNode
```

## Algorithm Highlights

### **Phase 1: Topology Generation** (Blue Process Nodes)
1. **Random DAG Creation**: Binary adjacency matrix
2. **Upper Triangular Enforcement**: `np.triu(adj_matrix, k=1)` ensures acyclicity
3. **Connectivity Fixes**:
   - Nodes with inputs but no outputs → connect to output node
   - Nodes with outputs but no inputs → connect to input node
4. **Isolate Removal**: Remove 0-degree nodes
5. **Rooted Tree Validation**: Single root, single output, path exists

### **Phase 2: Operation Assignment via DFS** (Blue Process Nodes)
1. **Input/Output Stems**: Fixed operations at boundaries
2. **Topological Ordering**: Compute depths for weight hooks
3. **Recursive Shape Propagation**:
   - Single input: Direct shape inheritance
   - Multiple inputs: `AlignConcat.compute_shape()` for channel alignment
4. **Memoization**: Avoid recomputing shapes for visited nodes

### **Phase 3: Operation Filtering** (Blue Process Nodes)
1. **Get Valid Partials**: `operation.get_partials(in_shape)`
2. **PartialWrapper Matching**: Filter by user-provided constraints
3. **Validation Check**: Raise exception if no valid operations found

### **Phase 4: Weight Hook Stack** (Purple Hook Nodes)
1. **Initialize Uniform Weights**: Default `1.0` for all operations
2. **Apply Hooks Sequentially**: Each hook receives:
   - `weights_dict`: Current weights (from previous hook)
   - `topological_order`: Node depth
   - `max_depth`: Maximum graph depth
   - `predecessors`: Direct input operations
   - `in_shape`: Expected input tensor shape
3. **Normalize After Each Hook**: Ensure `sum(weights) = 1.0`
4. **Zero-Weight Protection**: Raise exception if all weights zeroed

### **Phase 5: Mutation & Crossover Support** (Orange Decision Nodes)
For Genetic Algorithms:
1. **Parent Matching**: Find operations equal to parent (same type and hyperparameters)
2. **Mutation Point**: If `op_idx == mutation_idx`, filter out parent operation
3. **Inheritance**: Otherwise, reuse parent operation for stability

### **Phase 6: Selection** (Orange Decision Nodes)
1. **Selector-Based** (RL Optimizer):
   - Call `selector(choice_id, choices, weights, context)`
   - Policy network scores each operation
2. **Random** (RandomSearch, GA):
   - `np.random.choice(valid_partials, p=weights)`

### **Exception Handling** (Red Error Nodes)
- **Code 1**: Topology validation failed → Retry
- **Code 2**: No valid operation found → Retry
- **Code 3**: Max attempts exceeded → Abort

## Key Innovation

This algorithm **guarantees valid architectures in deterministic time** for well-configured search spaces, eliminating the need for:
- ❌ Brute-force rejection sampling
- ❌ Blanket zero-padding for shape mismatches
- ❌ Post-hoc architecture validation

The DFS-based shape propagation ensures **every sampled architecture is trainable** without modification.
