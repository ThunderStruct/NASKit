# Class Hierarchy & Composition Diagram

```mermaid
classDiagram
    %% ============================================================================
    %% ABSTRACT BASE CLASSES (Interfaces)
    %% ============================================================================

    class BaseSearchSpace {
        <<abstract>>
        #int num_vertices
        #set operations
        #str encoding
        #list _operation_weight_hooks
        +register_operation_weight_hook()
        +remove_operation_weight_hook()
        #_select_choice()
        +sample()* ⚡
        +mutate()* ⚡
        +compile()* ⚡
        +metadata
    }

    class BaseOptimizer {
        <<abstract>>
        #BaseTask _current_task
        #Network _best_candidate
        #list _candidate_cache
        #OptimizerMetrics metrics
        +assign_task()
        +ask()
        +tell()
        +reject()
        +candidate_selection()
        +add_results()
        #_candidate_scoring()
        +sample()* ⚡
        +top_metrics
    }

    class BaseEvaluator {
        <<abstract>>
        #device
        #bool save_training_logs
        #bool verbose
        #dict running_metrics
        +optimize()* ⚡
    }

    class BaseOperation {
        <<abstract>>
        #int id
        #tuple in_shape
        #tuple out_shape
        +OPERATION_TYPE
        +HYPERPARAMS
        +forward()* ⚡
        +get_all_partials()
        +op_name
        +op_color
        +metadata
    }

    class BaseTask {
        <<abstract>>
        #int id
        #int version
        #str name
        #DataSource datasource
        #BaseSearchSpace search_space
        #BaseObjective objective
        +loaders()* ⚡
        +metadata
        +save()
    }

    class BaseObjective {
        <<abstract>>
        #dict _objs
        +add_criterion()
        +min_threshold_met()
        +target_threshold_met()
        +score_weights
        +metadata_list
    }

    %% ============================================================================
    %% SEARCH SPACE IMPLEMENTATIONS
    %% ============================================================================

    class MacroSearchSpace {
        +_generate_topology()
        +_assign_operations()
        +_enforce_topology_constraints()
        +_architecture_is_valid()
        +sample()
        +mutate()
        +crossover()
        +compile()
    }

    class NASBenchSearchSpace {
        #int max_edges
        +_op_token()
        +_enforce_topology_constraints()
        +_architecture_is_valid()
    }

    class CellSearchSpace {
        #int num_cells
        #int nodes_per_cell
        #list reduction_cell_indices
        +_generate_topology()
        +_assign_operations()
        +_stack_cells()
        +sample()
        +mutate()
        +crossover()
        +compile()
    }

    BaseSearchSpace <|-- MacroSearchSpace : inherits
    MacroSearchSpace <|-- NASBenchSearchSpace : inherits
    BaseSearchSpace <|-- CellSearchSpace : inherits

    %% ============================================================================
    %% OPTIMIZER IMPLEMENTATIONS
    %% ============================================================================

    class RandomSearch {
        +sample()
    }

    class GeneticAlgorithms {
        #int population_size
        #int tournament_size
        #float crossover_rate
        #float mutation_rate
        -list __population
        -dict __fitness
        -dict __architectures
        -__select_parent()
        -__breed_architecture()
        -__create_generation()
        +candidate_selection()
        +sample()
    }

    class ReinforcementLearning {
        #PolicyNetwork policy_net
        #Adam policy_optimizer
        #deque experience_buffer
        #float baseline
        +_selector()
        -__replay_decisions()
        +_update_policy()
        +candidate_selection()
        +sample()
    }

    class PolicyNetwork {
        <<nn.Module>>
        +forward()
    }

    BaseOptimizer <|-- RandomSearch : inherits
    BaseOptimizer <|-- GeneticAlgorithms : inherits
    BaseOptimizer <|-- ReinforcementLearning : inherits
    ReinforcementLearning *-- PolicyNetwork : contains

    %% ============================================================================
    %% EVALUATOR IMPLEMENTATIONS
    %% ============================================================================

    class ImageClassificationEvaluator {
        #criterion
        +_train()
        +_validate()
        +_calculate_batch_metrics()
        +_calculate_epoch_metrics()
        +optimize()
        +evaluate()
    }

    class QueryableBenchmarkEvaluator {
        +optimize()
    }

    class ZeroCostEvaluator {
        +dict proxies
        +optimize()
    }

    BaseEvaluator <|-- ImageClassificationEvaluator : inherits
    BaseEvaluator <|-- QueryableBenchmarkEvaluator : inherits
    BaseEvaluator <|-- ZeroCostEvaluator : inherits

    %% ============================================================================
    %% OPERATION IMPLEMENTATIONS
    %% ============================================================================

    class SpatialOps {
        <<operations>>
        Conv2d
        Identity
        SeparableConv
    }

    class ReductionOps {
        <<operations>>
        MaxPool2d
        AvgPool2d
        StridedConv
    }

    class ActivationOps {
        <<operations>>
        ReLU
        ReLU6
        HSwish
    }

    class NormOps {
        <<operations>>
        BatchNorm2d
        GroupNorm
        LayerNorm
    }

    class CompositeOps {
        <<operations>>
        ConvBnReLU
        InceptionBlock
        ResidualBlock
    }

    class RoleSpecificOps {
        <<operations>>
        InputStem
        OutputStem
    }

    BaseOperation <|-- SpatialOps : inherits
    BaseOperation <|-- ReductionOps : inherits
    BaseOperation <|-- ActivationOps : inherits
    BaseOperation <|-- NormOps : inherits
    BaseOperation <|-- CompositeOps : inherits
    BaseOperation <|-- RoleSpecificOps : inherits

    %% ============================================================================
    %% TASK IMPLEMENTATIONS
    %% ============================================================================

    class VisionTask {
        #VisionDataSource datasource
        #int train_batch_size
        #int val_batch_size
        #int nas_epochs
        #int candidate_epochs
        #float learning_rate
        #list callbacks
        +loaders()
        +shapes
        +metadata
    }

    class AudioTask {
        +loaders()
    }

    class TextTask {
        +loaders()
    }

    BaseTask <|-- VisionTask : inherits
    BaseTask <|-- AudioTask : inherits
    BaseTask <|-- TextTask : inherits

    %% ============================================================================
    %% OBJECTIVE IMPLEMENTATIONS
    %% ============================================================================

    class ICObjective {
        +_DEFAULTS
        +Metric enum
    }

    BaseObjective <|-- ICObjective : inherits

    %% ============================================================================
    %% CORE COMPONENTS
    %% ============================================================================

    class Network {
        <<nn.Module + nx.DiGraph>>
        #int id
        #int version
        #dict task_map
        #list tasks_metadata
        #ModelMetrics metrics
        +compile()
        +activate_task()
        +forward()
        +__recursive_forward()
        +parameters()
        +cuda()
        +cpu()
        +get_output_layer()
        +visualize()
        +serialize()
        +adj_matrix
        +flops
        +total_params
        +learnable_params
        +wl_hash
        +metadata
    }

    class PartialWrapper {
        <<functools.partial>>
        +func
        +args
        +keywords
        +intersect_equals()
        +__eq__()
        +__hash__()
    }

    class NASController {
        #BaseOptimizer optimizer
        #BaseEvaluator evaluator
        #SystemMetrics sys_metrics
        #PipelineHooks hooks
        #bool visualize_candidates
        +run()
        +register_hook()
        +remove_hook()
        +sample_candidates()
        +optimize_candidates()
        +free_mem()
    }

    %% Multiple Inheritance for Network
    class nn_Module {
        <<PyTorch>>
        +parameters()
        +forward()
        +train()
        +eval()
    }

    class nx_DiGraph {
        <<NetworkX>>
        +nodes()
        +edges()
        +add_node()
        +add_edge()
        +successors()
        +predecessors()
    }

    nn_Module <|-- Network : inherits
    nx_DiGraph <|-- Network : inherits

    %% ============================================================================
    %% COMPOSITION RELATIONSHIPS
    %% ============================================================================

    NASController o-- BaseOptimizer : uses
    NASController o-- BaseEvaluator : uses

    BaseTask o-- BaseSearchSpace : contains
    BaseTask o-- BaseObjective : contains
    VisionTask o-- VisionDataSource : contains

    BaseOptimizer o-- BaseTask : assigned
    BaseOptimizer o-- Network : caches

    BaseSearchSpace o-- PartialWrapper : operations
    Network o-- BaseOperation : nodes
    Network o-- TaskMetadata : task_map

    MacroSearchSpace ..> Network : creates
    CellSearchSpace ..> Network : creates
    GeneticAlgorithms ..> BaseSearchSpace : mutates/crosses over via

    BaseEvaluator ..> Network : trains
    BaseEvaluator ..> BaseTask : evaluates on

    %% ============================================================================
    %% METRICS & METADATA
    %% ============================================================================

    class ModelMetrics {
        +add_eval_metrics()
        +aggregate()
        +save()
    }

    class OptimizerMetrics {
        +add_results()
        +model_exists()
        +save()
    }

    class EvaluationMetrics {
        +add_metrics()
        +aggregate()
    }

    class TaskMetadata {
        +t_type
        +id
        +version
        +objectives_metadata
    }

    Network *-- ModelMetrics : contains
    BaseOptimizer *-- OptimizerMetrics : contains
    BaseTask ..> TaskMetadata : produces

    %% ============================================================================
    %% DATA SOURCES
    %% ============================================================================

    class VisionDataSource {
        +Dataset enum
        +train_data
        +val_data
        +in_shape
        +num_classes
        +load()
        +metadata
    }

    class NASBenchDataSource {
        +load()
    }

    VisionTask o-- VisionDataSource : uses

    %% ============================================================================
    %% STYLING
    %% ============================================================================

    style BaseSearchSpace fill:#3498db,stroke:#2980b9,color:#fff
    style BaseOptimizer fill:#2ecc71,stroke:#27ae60,color:#fff
    style BaseEvaluator fill:#f39c12,stroke:#d68910,color:#fff
    style BaseOperation fill:#1abc9c,stroke:#16a085,color:#fff
    style BaseTask fill:#e67e22,stroke:#d35400,color:#fff
    style BaseObjective fill:#95a5a6,stroke:#7f8c8d,color:#000

    style Network fill:#9b59b6,stroke:#8e44ad,color:#fff
    style NASController fill:#e74c3c,stroke:#c0392b,color:#fff
    style PartialWrapper fill:#34495e,stroke:#2c3e50,color:#fff
```

## Class Hierarchy Overview

### **Extension Points** (Abstract Base Classes)

All core components follow the **Strategy Pattern**, enabling researchers to:

1. **BaseSearchSpace** → Define custom architecture encodings (graph, cell, hierarchical)
2. **BaseOptimizer** → Implement novel search algorithms (evolution, BO, RL)
3. **BaseEvaluator** → Add domain-specific evaluation (audio, NLP, multi-modal)
4. **BaseOperation** → Create new neural operations with automatic hyperparameter expansion
5. **BaseTask** → Support new modalities (audio, text, video)
6. **BaseObjective** → Define custom optimization criteria

### **Key Design Patterns**

#### **1. Multiple Inheritance (Network)**
```python
class Network(nn.Module, nx.DiGraph):
    # PyTorch compatibility + Graph structure
```
- **Benefits**:
  - Direct PyTorch integration (parameters, forward, cuda)
  - NetworkX graph algorithms (WL hash, isomorphism)
  - No parallel data structures to maintain

#### **2. Lazy Compilation (PartialWrapper)**
```python
operations = [PartialWrapper(Conv2d, kernel_size=3), ...]
# Not instantiated until compile()
```
- **Benefits**:
  - Memory-efficient search space exploration
  - Enables architecture mutations before instantiation
  - Hashable/comparable for duplicate detection

#### **3. Selector-Based Guidance**
```python
# SearchSpace exposes local choices
chosen = self._select_choice(
    choice_id='operation.node.3',
    choices=[Conv3x3, MaxPool, ReLU],
    weights=[0.5, 0.3, 0.2],
    context={'depth': 2, 'in_shape': (32, 16, 16)},
    selector=optimizer._selector  # Optional RL guidance
)
```
- **Decouples**: Search space structure from search algorithm
- **Enables**: Gradient-free policy learning over discrete choices

#### **4. Task-Aware Supergraphs**
```python
network.compile(adj_matrix_1, ops_1, task_metadata_1)
network.compile(adj_matrix_2, ops_2, task_metadata_2)
network.activate_task(task_id=1)  # Switch active subgraph
```
- **Supports**: Multi-task sub-graphs (experimental)
- **Benefits**: Operation reuse, weight preservation

### **Composition Relationships**

| Component | Contains | Purpose |
|-----------|----------|---------|
| NASController | Optimizer + Evaluator | Orchestration |
| Task | SearchSpace + Objective + DataSource | Task specification |
| Network | Operations (as nx.DiGraph nodes) | Executable model |
| SearchSpace | PartialWrappers (operations) | Sampling pool |
| Optimizer | Task + Candidate Cache + Metrics | Search state |

### **Abstract Methods** (⚡)

Subclasses **must implement**:
- `sample()` - Generate new architecture
- `optimize()` - Train/evaluate model
- `loaders()` - Provide data loaders
- `forward()` - Neural network forward pass
- `compile()` - Convert specification to executable model

### **Metadata System**

Every component exposes `.metadata` property for:
- **Serialization**: JSON export for experiment tracking
- **Hashing**: Unique identification (WL hash for graphs)
- **Equality**: Structural comparison (not instance-based)
- **Logging**: Automatic metric recording
