# Contributing

NASKit is currently being prepared for an initial research release.

## Development Setup

```bash
pip install -e .[dev]
pytest -q
sphinx-build -b html docs /tmp/naskit-docs
```

## Scope

Before opening large changes, keep the release scope in mind:

- macro DAG search is first-class,
- NASBench-101 support is optional,
- cell search, genetic algorithms and reinforcement-learning optimization are
  experimental,
- text/audio tasks are placeholders unless explicitly promoted.

## Pull Request Checklist

- Add or update focused tests for behavior changes.
- Keep README/docs aligned with the supported public API.
- Do not commit generated results, datasets, notebook outputs, or paper build
  artifacts.
