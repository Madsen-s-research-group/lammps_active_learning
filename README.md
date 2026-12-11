# lammps_active_learning

LAMMPS-based active-learning (AL) actors built on
[`remote_handler`](https://github.com/nunglert/remote_handler).

`remote_handler` provides the generic parts: the orchestration loop, the
`Sampler`/`Selector`/`Evaluator`/`Trainer` interfaces, stock evaluators and
trainers, and remote execution over SSH/SLURM. This repo provides the
project-specific actors that plug into it, plus the cluster-side payload
scripts they ship.

```
lammps_active_learning   LAMMPS sampler, committee-uncertainty selector,
  │                      ROI embedding, VASP+D3 labelling, dashboard
  └──▶ remote_handler     AL loop, actor interfaces, remote execution
```

## Actors

| Loop role | Class | What it does |
|---|---|---|
| Sampler | `lammps_al.run.sampler.LammpsSampler` | Renders a jinja2 `lammps.in` template, runs LAMMPS MD on the cluster, and returns the trajectory as extxyz. The potential is chosen with `backend`: `"mace"` (default), `"ace"` or `"grace"`. |
| Selector | `lammps_al.select.selector.CommitteeUncertaintySelector` | Scores every frame against the training committee and returns the trajectory with a per-atom `uncertainty` array. It annotates frames and does not reduce the set. |
| Selector | `lammps_al.select.selector.PeakUncertaintySelector` | Host-side reducer that keeps the most uncertain frame in each of `bin_count` trajectory segments. |
| Selector | `lammps_al.embedding.extractor.ROIExtractor` | Finds regions of interest in an annotated trajectory and carves, orients and cleans a box around each one. |
| Sampler | `lammps_al.embedding.annealer.EmbeddingAnnealer` | Anneals each carved box in an amorphous matrix around a frozen ROI core. |
| Evaluator | `lammps_al.label.evaluator.VaspD3Evaluator` | `remote_handler`'s VASP evaluator, with DFT-D3 (including the three-body term) computed by `simple-dft-d3` instead of VASP's `IVDW`. |

You wire the actors together as `Stage`s of a
`remote_handler.workflows.staged_active_learning.StagedActiveLearningHandler`.
Each actor's JSON input contract to its cluster payload lives in the matching
`inputs.py`, and each payload lives in that package's `scripts/`. See the
module docstrings for the details.

Every actor accepts `stub=True`, which dry-runs it with mock outputs and no
cluster.

## Install

```bash
pip install -e ".[run]"        # host side: remote_handler + the actors
pip install -e ".[all]"        # everything except ace_tensorpot_gpu
```

| Extra | Provides |
|---|---|
| `run` | `remote_handler`, needed by every actor |
| `ace` / `grace` / `mace` | Committee backends (pacemaker, gracemaker, MACE) |
| `ace_tensorpot_gpu` | Old TensorPotential API for GPU ACE fitting and scoring. **Conflicts with `grace`**, so install it in its own environment. |
| `embedding` | `ovito`, for `ROIExtractor` in `"surface"`/`"interface"` topology mode. On headless nodes, install it via conda. |
| `label` | `dftd3`, for `VaspD3Evaluator` |
| `dashboard` | `alviz`, `matscipy`, `pyyaml` |
| `dev` | `pytest`, `pre-commit` |

The cluster environment that runs a payload needs `lammps_al` itself, plus
the stack for the backend you use. For MACE in production, that means a
LAMMPS build with ML-IAP and Kokkos-CUDA.

To develop against a local `remote_handler` checkout:

```bash
pip install -e ../remote_handler
pip install -e ".[dev]" --no-deps
```

With uv, `uv sync --extra all` works, but `--all-extras` does not because of
the `grace` / `ace_tensorpot_gpu` conflict. That conflict is declared under
`[tool.uv]` in `pyproject.toml`.

Versions come from git tags via `setuptools-scm`. See `CHANGELOG.md` for the
release procedure.

## Running a campaign

`examples/paper_example5_CuH2O_AME/` is the complete workflow behind the
paper's Cu/water interface example:

```
LammpsSampler → CommitteeUncertaintySelector → ROIExtractor
  → EmbeddingAnnealer → VaspD3Evaluator → AceModelTrainer
```

`run_al.py` sets up each cluster from a `ClusterConfig` JSON and a SLURM
template in `config/templates/`, and reaches it through an SSH alias. These
files, the conda environments and the data paths are all specific to our
group, so adapt them before running, and start with `STUB = True`.

To render a campaign's diagnostics as a multipage PDF (requires the
`[dashboard]` extra):

```bash
lammps-al dashboard <calchome> --help
```

## Tests

```bash
pytest                  # all tiers; each skips itself when its deps are missing
pytest -m local         # pure payload logic (ase, numpy, jinja2)
pytest -m integration   # actors + CPU committee scoring (remote_handler, mace)
pytest -m lammps        # end-to-end MD smoke test (needs a MACE-enabled lmp)
```

The `lammps` tier runs in CI inside the image built from
`docker/Dockerfile.lammps-mace`, and the same image reproduces it locally.
That tier uses `lammps_pair_style="mace"` (CPU, native `pair_style mace`)
rather than the production `"mliap"` coupling, which needs Kokkos-CUDA.

## Conventions

- pre-commit enforces formatting: black and isort, both at line length 79.
- Ground-truth labels are stored as `REF_energy` / `REF_forces`. Uncertainty
  annotations are stored as `uncertainty` (per atom) and `max_uncertainty` /
  `mean_uncertainty`.

## License

MIT. See `LICENSE.md`.
