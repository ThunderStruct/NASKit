# TODO

This file tracks the minimum work required before NASKit is made public.

## Release Blockers

- [ ] Decide the final PyPI distribution name for the NASKit release.
- [x] Align packaging metadata with the actual supported Python versions and
      dependency surface.
- [x] Add a proper `pyproject.toml` or otherwise finalize the packaging
      configuration for public distribution.
- [x] Clean up the public API and confirm the import surface is stable for
      both core and optional benchmark features.
- [x] Decide which modules are first-class public features and which are
      placeholders or internal scaffolding.

## Documentation

- [x] Fix broken README links and badges.
- [x] Add the missing README assets or remove placeholder references until
      the real figures are ready.
- [x] Keep the README aligned with the actual repo state, examples, and
      installation flow.
- [x] Review the Sphinx docs end to end and remove stale pages or references.
- [x] Add a public-facing scope statement so users understand what is
      supported now versus planned.

## Examples and Tutorials

- [ ] Clean all tutorial notebooks before release.
- [x] Remove committed traceback outputs and inconsistent execution states
      from notebooks.
- [ ] Verify all tutorial scripts and notebooks run in a clean environment.
- [ ] Confirm the custom-dataset tutorial works against a documented folder
      structure.
- [ ] Decide whether example notebooks should be fully self-contained,
      script-backed, or both, and keep the pattern consistent.

## Testing and CI

- [ ] Expand automated coverage beyond the current unit tests.
- [x] Ensure the default `pytest` command only collects maintained tests.
- [ ] Add smoke tests for:
      macro CIFAR-10,
      NASBench-101 query,
      cell architecture-specification sampling,
      and packaging/import sanity.
- [ ] Add a real CI workflow to run tests and basic install checks.
- [ ] Verify optional extras fail clearly when not installed and succeed when
      present.

## Codebase Cleanup

- [ ] Review placeholder modules such as `AudioTask` and `TextTask` and
      decide whether to remove them from the public tree or clearly mark them
      as future extensions only.
- [x] Define a representation-independent compilation contract shared by
      optimizers and search spaces.
- [x] Implement `CellSearchSpace.compile()` to lower the sampled cells into an
      executable multi-cell `Network` before exposing cell search through
      controller-driven optimizers.
- [x] Remove obsolete files and stale experimental artifacts from
      the top-level tree.
- [ ] Audit docstrings and comments for consistency with the final public
      surface.

## Benchmark Support

- [ ] Harden NASBench installation and import guidance for clean
      environments.
- [ ] Verify benchmark adapters, evaluators, and search-space constraints
      against the current `nasbenchapi` interface.
- [ ] Add clear benchmark setup instructions to the docs.

## Paper and Positioning

- [ ] Publish a preprint paper on NASKit before making the repository public.
- [ ] Finalize the toolkit paper figures, especially the system architecture
      diagram and sampled-architecture visualization.
- [x] Add reproducible static paper figures for the system architecture and
      sampled-architecture visualization.
- [x] Add a short project-positioning section that ties the codebase to the
      paper and clarifies what technical claims the repository is intended to
      support.
- [x] Add an initial reproducible experiment scaffold for paper evidence.
- [x] Wire the paper draft to the experiment outputs with figure/table slots
      and a concrete empirical protocol.

## Public Launch

- [ ] Add or finalize `CHANGELOG.md`, `CONTRIBUTING.md`, and the release
      process notes.
- [ ] Decide on a versioning policy for the initial public release.
- [ ] Test installation and quickstart from a fresh machine or clean virtual
      environment.
- [ ] Verify repository visibility, issue templates, and community-facing
      project settings before launch.
