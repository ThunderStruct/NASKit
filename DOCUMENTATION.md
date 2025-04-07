# NASKit: A Holistic, Modular, and Open-SourceNeural Architecture Search Framework

NASKit is designed with extensibility, reproducibility, and experimentation for researchers to design, test, and benchmark NAS algorithms across custom and prebuilt search spaces.

## Table of Contents

- Why NASKit?
- Key Features
- Architecture Overview
- Getting Started
- Core Concepts
  - Valid Architecture Sampling
  - Search Spaces
  - Search Algorithms
  - Evaluators
- Customization
- Experimentation and Logging
- Research Use Cases
- Contributing

---

## Why NASKit?

While tools like NASLib and DARTS provide building blocks for NAS, they are often tightly scoped, lacking full-pipeline research support or flexibility for macro-level experimentation. NASKit is designed to fill this gap:

- Built for **macro-level NAS**, where full architectures—not just cells—are explored.
- Provides a **constraint-aware architecture sampling algorithm** that produces **valid, executable neural networks**.
- Modular components for rapid prototyping of NAS strategies.
- Prioritizes **reproducibility**, with clean config systems and logging.

---

## Key Features

- [x] Constraint-based DAG sampling for valid architecture generation  
- [x] Modular search spaces and algorithms  
- [x] Dataset and evaluator abstraction  
- [x] Reproducible configurations and seeding  
- [x] Lightweight logging, visualization, and export options  
- [x] Built-in support for macro-architecture NAS
- [x] Support for NASBench-style datasets
- [x] Support for Continual Learning hooks

---

## Architecture Overview

High-level component layout:

NASKit Core  
  ├── Search Space  
  ├── Architecture Sampler  
  ├── Optimizer  
  ├── Evaluator  
  ├── Logger / Configs  

Each component is modular and customizable, allowing researchers to test different combinations of strategies and spaces.

---

## Getting Started

1. Clone the repository  
2. Install dependencies  
3. Run an example configuration

Example (do not run as a code block in markdown):  
`python run_experiment.py --config examples/macro_cnn.yaml`

---

## Core Concepts

### Valid Architecture Sampling

NASKit introduces a **principled sampling algorithm** for generating valid macro-level architectures as DAGs. Unlike approaches that randomly sample adjacency matrices and operations without constraint, NASKit ensures that:

- The graph is **acyclic** (no loops or invalid feedback).  
- There is a **single input and single output node**.  
- Operation assignments respect **data flow compatibility** (e.g., no shape mismatch).  
- Architectures avoid **zero padding**, which reduces noise and inefficiency in evaluation.  
- Sampling supports **deterministic generation** of reproducible graphs.

This enhances the **validity**, **diversity**, and **efficiency** of the architecture search space, especially in macro search settings where cell-based assumptions break down.

> This sampling method is a core innovation of NASKit and enables deeper exploration of non-trivial architecture topologies without relying on handcrafted priors.

### Search Spaces

NASKit supports:  
- Macro search spaces (e.g., full CNN/MLP backbones)  
- Custom operation libraries  
- Configurable topological constraints  

You can define your own search space or use built-in examples.

### Search Algorithms

Out of the box, NASKit provides:
- Random Search (`random_search.py`)
- Reinforcement Learning (`reinforcement_learning.py`)
- Genetic Algorithms (`genetic_algorithms.py`)
- Deterministic Sampling (supported via utilities like `deterministic_sampling_utilities.py`)

New algorithms can be added by extending the `BaseOptimizer` class (`base_optimizer.py`).

### Evaluators

Evaluators handle the training and scoring of architectures. Supports:
- Lightweight proxy training
- Full dataset training
- Custom metrics
- Specific implementation for Image Classification tasks (`image_classification_evaluator.py`)

The framework also includes support for defining vision-specific tasks (`vision_task.py`).

---

## Customization

Easily plug in your own:  
- Search spaces  
- Optimizers  
- Evaluation pipelines  
- Operation libraries  
- Datasets and tasks  

---

## Experimentation and Logging

NASKit supports:  
- Config-based experiment control  
- Reproducible seeding  
- Lightweight logging  
- TensorBoard/Weights & Biases integration  

---

## Research Use Cases

- Comparing macro search strategies  
- Evaluating architecture validity under constrained spaces  
- Testing performance tradeoffs in shape-safe vs. padded models  
- Benchmarking against NAS-Bench datasets  

---

## Contributing

We welcome contributions from the research community! Please see `CONTRIBUTING.md` for guidelines on how to add your own algorithms, datasets, or search spaces.

---
