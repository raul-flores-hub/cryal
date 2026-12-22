# CrYAL — Crystal Structure Prediction via Active Learning

Reference implementation of **BACH** (*Bayesian Active Crystal Hopping*), a blind
crystal-structure-prediction workflow for molecular organic crystals.

BACH couples three ingredients in a closed active-learning loop:

1. **Symmetry-aware random generation** of candidate crystals (PyXtal), with
   space groups drawn from their Cambridge Structural Database frequencies.
2. **Local relaxation and energy evaluation** on a machine-learned interatomic
   potential (MACE-OFF23) driven through LAMMPS.
3. A **Gaussian-process surrogate with Expected-Improvement acquisition** that
   learns online which regions of the crystallographic search space are
   energetically favorable and steers the next batch of candidates.

As in basin hopping, the search proceeds by jumps between locally relaxed
minima — but the jumps are *directed* by a Bayesian surrogate rather than driven
by random perturbations.

The search is **blind by design**: no information about the target structure —
not its space group, not its cell, not its `beta` angle — is supplied. The only
physical prior is a plausible density window for organic crystals
(0.8–1.6 g cm⁻³).

## Requirements

- Python 3.10+ with `numpy`, `scipy`, `scikit-learn`, `ase`, `pyxtal`, and
  `rdkit` (>= 2022.9) if you turn on the optional CH–π optimizer
- **LAMMPS** built with the ML-IAP package and **Kokkos** (GPU), plus the
  `lammps` Python module importable by the interpreter that runs CrYAL
- A **MACE-OFF** model exported for ML-IAP (e.g. `MACE-OFF23_small.model-mliap_lammps.pt`)

The Kokkos build is not optional: the MACE ML-IAP interface reaches
`forward_exchange`, which exists only on the Kokkos code path. A plain `lmp`
fails with `AttributeError: 'MLIAPDataPy' object has no attribute 'forward_exchange'`.

## Usage

```bash
python run_cryal.py [INPUT.txt]      # INPUT.txt is the default
python run_cryal.py --resume         # continue an interrupted run
```

A fixed `randomSeed` does not reproduce a run, not even on the same library
versions. PyXtal places the molecules with a generator of its own, seeded from
the operating system rather than from `randomSeed`, so the geometries differ
from the first structure on; and because a placement that fails is retried with
fresh draws from the seeded stream, the space groups and cells part ways too.
Two runs configured identically are independent trajectories, not replicas.

An interrupted run (power cut, walltime) resumes from `outputDir` without
recomputing: the database is checkpointed after every evaluation, and the
early-stopping state is reconstructed so a resumed run converges identically to
one that was never interrupted.

## Configuration

`INPUT.txt` uses a USPEX-style format — `% SECTION` headers and `KEY = VALUE`
assignments. The sections are `GENERAL`, `ACTIVE_LEARNING`, `SPACE_GROUPS`,
`VOLUME`, `CELL`, `BETA_MONOCLINIC`, `GP`, `CHPI_OPTIMIZER`, `CONTACTS`,
`SEEDS` and `INTEGRITY`; every key is documented inline in the shipped file.

Two settings deserve attention:

- `lammpsCommand` must carry the Kokkos flags, e.g.
  `lmp -k on g 1 -sf kk -pk kokkos newton on neigh half`
- `betaDistribution` must stay `uniform` for a genuinely blind search. The
  `triangular` option exists for informed runs and encodes prior knowledge.

Optional CIF seeds can be placed in `Seeds/`; if the folder is empty the run
starts from PyXtal alone.

## The shipped example and the article

`INPUT.txt` and `in_v3.lammps` are set up for benzene (`examples/benzene.xyz`,
ideal D6h geometry), a small example that anyone can run. To search your own
molecule, point `moleculeFile` at it, list its elements in `specOrder`, give the
LAMMPS script one `mass` line per element and the same elements in `pair_coeff`,
and scale `minCellAxis` to the molecule (5 Å suits benzene; a large planar
molecule needs much more).

`in_v3.lammps` is the relaxation protocol of the TMPA-An search reported in the
accompanying article: a staged *NPT* anneal on a triclinic cell, then a
conjugate-gradient minimization in which the cell is also relaxed isotropically
at 1 bar (`fix box/relax iso`). Its parameters were chosen
for that system; they relax benzene, but they are not tuned for it. The other
settings of `INPUT.txt` are those of that search too, except the ones that
depend on the molecule. The exact inputs of the TMPA-An search (molecule, input
file and LAMMPS script) are in its data deposit, DOI 10.5281/zenodo.22014958.

Version 1.0.0 of CrYAL shipped a different `in_v3.lammps` (`box/relax`
minimizations around a short *NPT* run), which is not the protocol of the
article, and did not have `useGP`.

## Layout

| path | role |
|---|---|
| `run_cryal.py` | entry point |
| `INPUT.txt`, `in_v3.lammps` | configuration and relaxation protocol, set up for the example |
| `examples/benzene.xyz` | the example molecule |
| `cryal/config.py` | `INPUT.txt` parser → configuration dataclass |
| `cryal/structure_gen.py` | symmetry-aware generation at a target volume |
| `cryal/lammps_runner.py` | LAMMPS/MACE-OFF relaxation and energy evaluation |
| `cryal/gp_model.py` | GP surrogate and Expected-Improvement acquisition |
| `cryal/active_learning.py` | the active-learning loop |
| `cryal/chpi_optimizer.py` | optional geometric CH–π contact optimizer |
| `cryal/utils.py` | structure I/O, integrity and contact checks |

## Notes on the method

- **Structure generation is top-down.** Cells are built *at* a target volume and
  expanded in small steps if PyXtal cannot place the molecules, rather than
  generated sparse and compressed. Compressing large planar molecules from low
  density is an NP-hard packing problem and fails in practice.
- **The surrogate acquires in seven dimensions but injects through two.** The GP
  is trained on `(a, b, c, alpha, beta, gamma, rho)` and EI is maximized over all
  seven, but suggestions reach the generator through their `(beta, V)`
  projection: the remaining cell parameters are re-drawn subject to the space
  group and target volume, because they are not independent once symmetry and
  volume are fixed, and constraining them all over-determines the packing.
- **The CH–π optimizer is off by design in production runs.** An ablation showed
  it does not improve the search. It remains available via `useChpiOptimizer`.
- **The Bayesian guidance can be ablated.** Setting `useGP = false` runs the same
  workflow with the surrogate switched off: candidates are generated without the
  Expected-Improvement bias, while the generator, the potential, the relaxation
  protocol and the stopping rule stay as they are. This is the control that
  separates what the GP contributes from what the structure generator does. Note
  that it is not a pure random search — the pool of perturbed incumbents is
  independent of the GP and remains active. Omitting the key leaves the surrogate
  on, so inputs written before this option behave exactly as before.

## Extending CrYAL

The relaxation backend is deliberately isolated. The active-learning loop
reaches the energy engine through a single call, in `cryal/active_learning.py`:

```python
relaxed, energy = evaluate_structure(
    atoms, cfg, step_dir, ref_bonds, mol_size, logger=logger)
```

The contract is narrow: take an ASE `Atoms` object, return a relaxed `Atoms`
and a total energy in eV, or `(None, None)` if the relaxation fails. Any engine
that honors it can stand in for LAMMPS — CP2K, Quantum ESPRESSO and DFTB+ all
ship ASE calculator interfaces that fit. Nothing else in the loop is aware of
the calculator: the surrogate consumes only cell parameters, density and energy.

The acquisition strategy is self-contained in the same way. `cryal/gp_model.py`
owns both the Gaussian process and the Expected-Improvement criterion, so other
surrogates or acquisition functions can replace them without touching the loop.

These alternative backends and algorithms are **not implemented**; this section
documents where they would attach.

## Citing

If you use CrYAL, please cite both the accompanying article and the software.

**Article**

Flores, R.; Campos Almazán, M. I.; Sánchez-Bojorge, N. A.; Landeros Martínez, L. L.;
Palomares Báez, J. P.; Rodríguez Valdez, L. M. Bayesian Active Crystal Hopping:
Machine-Learned Potentials and Surrogate-Guided Sampling for Crystal Structure
Prediction of π-Extended Organic Molecules. *J. Chem. Theory Comput.* **2026**,
*22* (24), 13768–13785. DOI: [10.1021/acs.jctc.6c01715](https://doi.org/10.1021/acs.jctc.6c01715).

**Software**

Flores Mena, R. R. CrYAL: Crystal Structure Prediction via Active Learning,
version 1.1.0; Zenodo, 2026. DOI:
[10.5281/zenodo.23933527](https://doi.org/10.5281/zenodo.23933527).

Version 1.1.0 is the version used in the article. To cite another release, use
its own DOI; the concept DOI
[10.5281/zenodo.21896732](https://doi.org/10.5281/zenodo.21896732) always
resolves to the latest release.

```bibtex
@article{Flores2026BACH,
  author  = {Flores, Raul and Campos Almaz{\'a}n, Mara Ibeth and
             S{\'a}nchez-Bojorge, Nora Ayde{\'e} and
             Landeros Mart{\'i}nez, Linda Lucila and
             Palomares B{\'a}ez, Juan Pedro and
             Rodr{\'i}guez Valdez, Luz Mar{\'i}a},
  title   = {Bayesian Active Crystal Hopping: Machine-Learned Potentials
             and Surrogate-Guided Sampling for Crystal Structure Prediction
             of $\pi$-Extended Organic Molecules},
  journal = {Journal of Chemical Theory and Computation},
  year    = {2026},
  volume  = {22},
  number  = {24},
  pages   = {13768--13785},
  doi     = {10.1021/acs.jctc.6c01715}
}

@software{FloresMena2026CrYAL,
  author    = {Flores Mena, Ra{\'u}l Rodolfo},
  title     = {{CrYAL}: Crystal Structure Prediction via Active Learning},
  version   = {1.1.0},
  publisher = {Zenodo},
  year      = {2026},
  doi       = {10.5281/zenodo.23933527}
}
```

## License

Apache License 2.0 — see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE).

CrYAL drives LAMMPS as a separate process and does not incorporate or link any
LAMMPS code. LAMMPS and the MACE-OFF models must be obtained separately, under
their own licenses.
