# NAS Pipeline Sequence Diagram

```mermaid
sequenceDiagram
    actor User
    participant Ctrl as NASController
    participant Opt as Optimizer
    participant SS as SearchSpace
    participant Net as Network
    participant Eval as Evaluator
    participant Task

    User->>Ctrl: controller.run(task)

    rect rgb(240, 240, 240)
        Note over Ctrl,Task: INITIALIZATION PHASE
        Ctrl->>Opt: assign_task(task)
        Opt->>Task: get shapes (in_shape, out_shape)
        Task-->>Opt: return shapes
        Opt->>Opt: initialize metrics
    end

    loop NAS Epoch Loop (until nas_epochs or threshold met)

        rect rgb(230, 250, 240)
            Note over Opt,SS: ARCHITECTURE SAMPLING PHASE
            Ctrl->>Opt: ask()
            Opt->>Opt: sample()

            alt Optimizer is RL-based
                Opt->>Opt: prepare selector function
                Opt->>SS: sample(in_shape, out_shape, selector=self._selector)
            else Random/GA Optimizer
                Opt->>SS: sample(in_shape, out_shape)
            end

            SS->>SS: _generate_topology(num_vertices)
            Note right of SS: Random binary matrix<br/>→ Upper triangular (DAG)<br/>→ Enforce connectivity

            SS->>SS: _assign_operations(adj_matrix)
            Note right of SS: DFS shape propagation<br/>Filter valid operations<br/>Apply weight hooks (incl. Hook.OPERATION_WEIGHTS)

            alt Selector provided (RL or Hook.SELECTOR)
                SS->>Opt: _select_choice(choice_id, choices, weights, context)
                Opt->>Opt: policy_net.forward(features)
                Opt-->>SS: selected_operation
            else No selector
                SS->>SS: weighted random choice
            end

            SS-->>Opt: return (adj_matrix, operations)

            Opt->>SS: compile(architecture, task.metadata)
            SS->>Net: Network()
            Net->>Net: compile(adj_matrix, operations, task_metadata)
            Note right of Net: Add nodes to nx.DiGraph<br/>Add edges<br/>Compute predecessors<br/>Register as nn.Modules
            SS-->>Opt: return model

            Opt->>Opt: check if model exists (WL hash)
            Opt-->>Ctrl: return [Candidate(model, epochs)]

            Ctrl->>Ctrl: Hook.CANDIDATE_FILTER
            Note right of Ctrl: Rejected candidates go back through reject()<br/>and are replaced by asking again
            Ctrl->>Ctrl: Hook.POST_SAMPLE
        end

        rect rgb(255, 245, 230)
            Note over Ctrl,Eval: EVALUATION PHASE
            Ctrl->>Ctrl: optimize_candidates([candidate])
            Ctrl->>Net: model.visualize()
            Ctrl->>Ctrl: Hook.TRAINING_BUDGET
            Ctrl->>Eval: optimize(model, task, epochs?, resumable?)

            Eval->>Net: model.to(device)
            Eval->>Net: model.activate_task(task.id)
            Eval->>Task: get loaders()
            Task-->>Eval: train_loader, val_loader

            loop candidate.epochs
                Eval->>Eval: _train(model, epoch, train_loader)

                loop Training Batches
                    Eval->>Net: forward(inputs)
                    Net->>Net: __recursive_forward(x)
                    Note right of Net: DFS through task subgraph<br/>Memoized intermediate tensors
                    Net-->>Eval: outputs
                    Eval->>Eval: loss.backward()
                    Eval->>Eval: optimizer.step()
                    Eval->>Eval: _calculate_batch_metrics()
                end

                Eval->>Eval: _validate(model, epoch, val_loader)

                loop Validation Batches
                    Eval->>Net: forward(inputs)
                    Net-->>Eval: outputs
                    Eval->>Eval: _calculate_batch_metrics()
                end

                Eval->>Eval: _calculate_epoch_metrics()
                Eval->>Eval: Hook.POST_EPOCH
                Eval->>Task: check objective.target_threshold_met()
                Eval->>Eval: task.callbacks, then Hook.EARLY_STOP

                alt Target threshold reached or stopped early
                    break Early stop
                    end
                end
            end

            Eval->>Net: model.metrics.add_eval_metrics()
            Eval->>Net: model.metrics.save()
            Eval-->>Ctrl: evaluation complete
            Ctrl->>Ctrl: Hook.POST_CANDIDATE
        end

        rect rgb(240, 250, 255)
            Note over Ctrl,Opt: SELECTION PHASE
            Ctrl->>Opt: tell([candidate])
            Opt->>Opt: add_results(candidate.results)
            Opt->>Opt: candidate_selection([model], [task])
            Opt->>Task: scoring_func([model, best_candidate], task)
            Task->>Task: normalize metrics<br/>apply weights<br/>compute scalar scores
            Task-->>Opt: [score_new, score_best]

            Opt->>Opt: sort by scores
            Opt->>Opt: update _candidate_cache (top-N)
            Opt->>Opt: update _best_candidate

            alt RL Optimizer
                Opt->>Opt: store experience(model, decisions)

                alt samples_since_update >= update_frequency
                    Opt->>Opt: _update_policy()
                    Note right of Opt: Score the batch (rewards)<br/>REINFORCE gradient<br/>Baseline update<br/>Entropy regularization
                end
            end

            Opt-->>Ctrl: selection complete
        end

        Ctrl->>Ctrl: free_mem() (gc.collect, cuda.empty_cache)
        Ctrl->>Ctrl: nas_epoch += 1

        Ctrl->>Task: check objective.min_threshold_met()
        Ctrl->>Task: check objective.target_threshold_met()

        alt Termination criteria met
            break Exit loop
            end
        end
    end

    rect rgb(250, 240, 240)
        Note over Ctrl,Opt: FINALIZATION PHASE
        Ctrl->>Opt: metrics.save('results.csv')
        Ctrl->>Ctrl: sys_metrics.save()
        Ctrl->>Ctrl: Hook.POST_SEARCH
        Ctrl-->>User: NAS complete, return top model
    end
```

## Key Interaction Patterns

### **1. Selector-Based Guidance** (RL Optimizer)
Any selector can be registered through `Hook.SELECTOR`. When the
`ReinforcementLearning` optimizer is used, its own takes precedence:
- Optimizer provides a `_selector` function to SearchSpace
- SearchSpace exposes local choices (`_select_choice`)
- Optimizer's policy network scores each choice based on the ones before it
- Decisions are stored as experiences for later policy updates

### **2. Shape-Aware Sampling**
SearchSpace performs DFS during `_assign_operations`:
- Propagates feature map shapes from input to output
- Filters operations based on input shape validity
- Ensures zero sampling failures for well-configured spaces

### **3. Graph-Based Forward Pass**
Network's `forward()` method:
- Activates task-specific subgraph via `activate_task(task.id)`
- Recursively computes outputs using DFS
- Memoizes intermediate tensors to avoid recomputation

### **4. Multi-Objective Scoring**
Task's `scoring_func`:
- Filters metrics by objective keys
- Normalizes across models (relative scoring)
- Applies polarity (+1 for max, -1 for min) and weights
- Returns scalar scores for ranking

### **5. Policy Learning Loop** (RL only)
- Experiences accumulate in buffer
- Policy updated every `update_frequency` samples
- Baseline decay smooths reward variance
- Entropy bonus encourages exploration
