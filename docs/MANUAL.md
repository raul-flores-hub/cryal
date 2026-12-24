# CrYAL input manual

How to write `cryal.toml`: choosing and configuring each search algorithm, and
every option the input accepts.

- [1. The input file](#1-the-input-file)
- [2. A minimal input](#2-a-minimal-input)
- [3. Choosing a search algorithm](#3-choosing-a-search-algorithm)
- [4. The algorithms, one by one](#4-the-algorithms-one-by-one)
  - [4.1 BACH](#41-bach-algorithm--bach) · [4.2 BACH + GA](#42-bach--ga) ·
    [4.3 Pure random search](#43-pure-random-search-algorithm--random) ·
    [4.4 Genetic algorithm](#44-genetic-algorithm-algorithm--ga) ·
    [4.5 Basin hopping](#45-basin-hopping-algorithm--basin_hopping) ·
    [4.6 Particle swarm](#46-particle-swarm-algorithm--pso) ·
    [4.7 CMA-ES](#47-cma-es-algorithm--cmaes)
- [5. Comparing algorithms](#5-comparing-algorithms)
- [6. Option reference](#6-option-reference) — every table, every key
- [7. What a run writes](#7-what-a-run-writes)
- [8. Resuming, reproducibility, and common errors](#8-resuming-reproducibility-and-common-errors)

---

## 1. The input file

The input is a [TOML](https://toml.io) file, `cryal.toml` by default:

```bash
python run_cryal.py                 # reads ./cryal.toml
python run_cryal.py my_run.toml     # another file
python run_cryal.py --resume        # continue an interrupted run (see §8)
cryal my_run.toml                   # the same, once installed with pip
```

TOML in four rules: settings are grouped under `[tables]`; strings are quoted
(`"FIRE"`); `true`/`false` are booleans; lists go in brackets (`[0.8, 1.6]`) and
inline tables in braces (`{ 14 = 36, 2 = 24 }`). `#` starts a comment.

**Every key is checked when the file is read.** A misspelt key, a key in the
wrong table, or a value of the wrong type stops the run before anything is
computed, naming the entry and, where it can, the key that was meant:

```
active_learning.cycle: unknown key in [active_learning]; did you mean 'cycles'?
gp.cycles: unknown key in [gp]; 'cycles' belongs in [active_learning]
```

**A key left out takes its default** (listed in §6). The defaults are the
values in the code, and in a few places they differ from the values written in
the `cryal.toml` shipped with the repository, which is tuned for its benzene
example — §6 marks those keys with **(example: …)**. So deleting a line from
the shipped file can change the run.

**Old inputs.** Files in the format CrYAL used before TOML (`% SECTION`
headers, `INPUT.txt`, `cryal.in`) are no longer read. Convert one with:

```bash
cryal convert INPUT.txt cryal.toml
```

---

## 2. A minimal input

Only the molecule is truly required; everything else has a default.

```toml
[general]
molecule = "my_molecule.xyz"   # one molecule, XYZ
Z        = 4                   # molecules per cell

[backend.lammps]
command = "lmp -k on g 1 -sf kk -pk kokkos newton on neigh half"
species = ["C", "H", "N", "O"] # same elements, same order as pair_coeff in the LAMMPS script

[cell]
min_axis = 6.0                 # Å; scale with your molecule (§6, [cell])

[chpi]
enabled = false                # off, as in the article (also the default)
```

That runs BACH, the published method, with the LAMMPS/MACE-OFF23 backend and
the relaxation protocol of `in_v3.lammps`. Two things deserve thought for any
new molecule: `cell.min_axis` (the default,
9 Å, suits a large molecule and rejects every cell of a small one), and the
density window `volume.density` (0.8–1.6 g/cm³ suits most organic crystals).

---

## 3. Choosing a search algorithm

`[general] algorithm` chooses how candidate structures are **proposed**.
Everything that turns a candidate into an energy is shared by all of them:

| shared by every algorithm | where it is set |
|---|---|
| cycle 0: `initial_structures` random structures from the generator, plus the seeds | `[active_learning]`, `[space_groups]`, `[volume]`, `[cell]`, `[monoclinic_beta]`, `[orientation]`, `[seeds]` |
| the budget: number of cycles and of candidates per cycle | `[active_learning]` |
| the stopping rule: stop after `max_no_improve_cycles` cycles without a new best | `[active_learning]` |
| relaxation and energy, the pre-relaxation overlap gate, the integrity check | `[backend]`, `[relaxation]`, `[integrity]` |
| the optional CH–π step, the contact distances | `[chpi]`, `[contacts]` |
| distribution of the relaxations over machines | `[parallel]` |
| the database, the reports, `--resume` | — |

So two runs from the same file that differ only in `algorithm` spend the same
number of relaxations and differ only in the way they propose.

| `algorithm` | proposes each cycle | its own table |
|---|---|---|
| `"bach"` (default) | half the structures biased toward the GP's Expected Improvement, half random, plus perturbed copies of the best | `[gp]` |
| `"bach"` + `ga_fraction` | as BACH, with part of the random half bred by the GA | `[gp]`, `[ga]` |
| `"random"` | fresh random structures, learning nothing | — |
| `"ga"` | children of the best distinct structures: crossover, mutations, immigrants | `[ga]` |
| `"basin_hopping"` | Metropolis walks from minimum to minimum | `[basin_hopping]` |
| `"pso"` | a particle swarm (CALYPSO-like) | `[pso]` |
| `"cmaes"` | samples of an adapting multivariate normal (CMA-ES) | `[cmaes]` |

A table that belongs to another algorithm is read and checked but has no
effect, so one file can carry the settings of every algorithm and switch with
one key. The exception is `active_learning.ga_fraction`, which is refused with
any algorithm but `"bach"`.

All the algorithms except BACH write their children in space group P1: they
move molecules and cells without enforcing symmetry, and the relaxation decides
what the structure becomes. Their records have `space_group = null`.

---

## 4. The algorithms, one by one

### 4.1 BACH (`algorithm = "bach"`)

The method of the article. Each cycle a Gaussian process is trained on every
structure evaluated so far — features `(a, b, c, α, β, γ, ρ)` → energy — and
Expected Improvement is maximized over `gp.ei_candidates` random points. The
best `gp.ei_suggestions` points bias half of the next batch (their β and volume
are what the generator uses); the other half is random; and up to a quarter of
a batch more is perturbed copies of the `active_learning.pool_size` best
structures (the "pool").

```toml
[general]
algorithm = "bach"            # or leave it out

[active_learning]
cycles               = 10
initial_structures   = 100
structures_per_cycle = 50
pool_size            = 20
max_no_improve_cycles = 3

[gp]
enabled        = true
kernel         = "matern25"
ei_xi          = 0.01
ei_candidates  = 50000
ei_suggestions = 20
```

**The ablation control.** `gp.enabled = false` keeps everything but the GP:
candidates are generated without the Expected-Improvement bias. It is *not* a
pure random search — the pool of perturbed incumbents stays — which is what
`algorithm = "random"` is (§4.3).

**The anisotropy feature.** `gp.anisotropy = true` adds the longest/shortest
axis ratio as an eighth GP feature, and the biased half reproduces the
suggested ratio. Off by default.

**Variants of the acquisition.** Left out, these keys are the published method,
draw for draw (a test holds the default path to the published function).

| key | value | effect |
|---|---|---|
| `gp.acquisition` | `"ei"` (default) | Expected Improvement |
| | `"ucb"` | lower confidence bound μ − κσ, κ = `gp.ucb_kappa`: 0 picks the lowest predicted energy, larger values explore |
| | `"thompson"` | Thompson sampling: each suggestion is the minimum of one draw from the GP posterior, over `gp.pool` random candidates |
| `gp.batch` | `"diverse"` (default) | the best candidates, at least 0.5 apart in scaled feature space |
| | `"believer"` | kriging believer: picked one at a time, each believed at its predicted energy before the next is scored; works with `"ei"` and `"ucb"`, among the `gp.pool` best |

```toml
[gp]
acquisition = "ucb"
ucb_kappa   = 2.0
batch       = "believer"
pool        = 2000
```

`batch = "believer"` with `acquisition = "thompson"` is refused: Thompson
sampling makes its batch from separate posterior draws already.

**Blind search.** Keep `monoclinic_beta.distribution = "uniform"` and do not
set the volume window or the space groups from the known structure; the
`"triangular"` β distribution exists for informed runs and encodes prior
knowledge. Leave `orientation.sampling` at `"uniform"`, so that the orientation
of the molecule in `molecule.xyz` tells the search nothing: see
[`[orientation]`](#orientation).

### 4.2 BACH + GA

BACH, with a share of each cycle's random half bred by the genetic algorithm's
operators instead, from the best distinct structures found so far.

```toml
[general]
algorithm = "bach"

[active_learning]
structures_per_cycle = 50
ga_fraction          = 0.5     # 25 GP-biased, 12 bred by the GA, 13 random

[ga]                           # population, tournament and operator settings
population_size = 20
operators = { crossover = 0.5, strain = 0.1, rotation = 0.1, translation = 0.1 }
```

- `ga_fraction` is a share of the **random part**: with the GP making
  suggestions that is `structures_per_cycle − structures_per_cycle // 2`; with
  `gp.enabled = false` it is the whole batch. The count is rounded to the
  nearest integer (Python rounds 12.5 to 12).
- The GP-biased half, the pool perturbations and cycle 0 are unchanged.
- Immigrants get no share — the random structures left are the immigrants — so
  `ga.operators` needs a positive weight on at least one of crossover, strain,
  rotation or translation; otherwise the input is refused.
- A child that cannot be built is replaced by a random structure, so the
  number of relaxations per cycle does not change.
- `ga_fraction = 0`, the default, is BACH as published. `ga_fraction = 1`
  removes the random exploration altogether.
- What `[ga]` keys mean: §4.4. What "distinct" means: `[duplicates]`, §6.

### 4.3 Pure random search (`algorithm = "random"`)

Every cycle is `structures_per_cycle` fresh structures from the generator, as
in cycle 0; nothing evaluated is used to choose what comes next. This is the
baseline: a guided search has to beat it for its guidance to mean anything.

```toml
[general]
algorithm = "random"
```

It has no table of its own; the generator's settings (`[space_groups]`,
`[volume]`, `[cell]`, `[monoclinic_beta]`, `[orientation]`) shape what it draws.

### 4.4 Genetic algorithm (`algorithm = "ga"`)

Each generation (one cycle) breeds `structures_per_cycle` children from the
population: the `ga.population_size` lowest-energy distinct structures in the
database, over everything evaluated so far. Parents are drawn by tournament
(best of `ga.tournament_size` drawn at random). The operators, in fixed
proportions per generation:

| operator | what it does | its settings |
|---|---|---|
| `crossover` | cut-and-splice: both parents shifted at random, a plane cuts both along one axis, molecules on one side from each; the cell is the two cells blended in proportion, at their blended volume | — |
| `strain` | a random symmetric strain of the cell, at constant volume; molecular centres keep their fractional coordinates | `strain_sigma` |
| `rotation` | some molecules turn about their centres | `max_rotation`, `fraction_mutated` |
| `translation` | some molecules move | `max_translation`, `fraction_mutated` |
| `immigrant` | a fresh random structure from the generator, for diversity | — |

```toml
[general]
algorithm = "ga"

[ga]
population_size  = 20
tournament_size  = 3
operators        = { crossover = 0.5, strain = 0.1, rotation = 0.1, translation = 0.1, immigrant = 0.2 }
strain_sigma     = 0.10
max_rotation     = 45.0     # degrees
max_translation  = 1.0      # Å
fraction_mutated = 0.5
```

`operators` are weights, normalized; an operator left out of the table gets 0.
The counts per generation are fixed, not drawn (largest remainder), so every
generation has the same mix.

**Every child is repaired before it is relaxed**, as in all the P1 searches:
overlapping molecules are pushed apart as rigid bodies; a cell in which a
molecule meets its own periodic image is lengthened along that direction; and
the child is expanded by `volume.expansion_factors` until no contact is below
`[contacts]`. A child that fails is drawn again (up to 50 attempts per child).
Molecules stay rigid, in the conformation they relaxed to in their parent.

With a population of one structure, crossover slots go to the mutations.

### 4.5 Basin hopping (`algorithm = "basin_hopping"`)

`walkers` chains walk from relaxed minimum to relaxed minimum. They start from
the `walkers` lowest distinct structures of cycle 0. Each cycle, every walker
makes its share of the `structures_per_cycle` trial moves from its current
minimum — strain, rotation or translation, drawn by `moves` weight — and, once
the trials are relaxed, moves to its best trial if

```
ΔE = (E_trial − E_current) / Z  ≤ 0,   or else with probability exp(−ΔE / kT)
```

```toml
[general]
algorithm = "basin_hopping"

[basin_hopping]
walkers          = 10
temperature      = 0.01     # kT, eV per molecule (0.01 ≈ 1 kJ/mol); 0 = downhill only
moves            = { strain = 1, rotation = 1, translation = 1 }
strain_sigma     = 0.10
max_rotation     = 45.0
max_translation  = 1.0
fraction_mutated = 0.5
```

- **Temperature.** The scale of uphill moves the walk accepts. Of the order of
  the energy gaps between the polymorphs you expect (1–5 kJ/mol ≈ 0.01–0.05
  eV/molecule) lets walkers cross between them; 0 makes the walk greedy.
- **Walkers vs trials.** With `structures_per_cycle = 50` and 10 walkers each
  walker makes 5 trials per cycle and moves to the best of them; with 50
  walkers each makes one, which is the textbook walk. Fewer walkers explore
  each basin more thoroughly; more walkers explore more basins.
- **The moves keep their weights.** A trial whose molecules clash beyond repair
  is drawn again with the same move, up to 50 times; only then is another move
  tried, and the log says so. With large molecules some moves fit far less
  often than others (for TMPA-An, 84 atoms: 14 of 40 rotations, 30 of 40
  strains, all 40 translations).
- Trials that no move can build are replaced by random structures.

### 4.6 Particle swarm (`algorithm = "pso"`)

The form CALYPSO uses: a swarm of structures, each moving every cycle by a
velocity that keeps part of where it was going and is pulled toward the best
structure that particle has visited (pbest) and the best one found so far
(gbest):

```
v ← w·v + c1·r1·(pbest − x) + c2·r2·(gbest − x),      x ← relaxed(x + v)
```

`r1`, `r2` are uniform in [0, 1); the inertia `w` falls linearly from
`inertia[0]` in the first cycle to `inertia[1]` in the last. Each cycle,
`random_fraction` of the structures are fresh random ones (they belong to no
particle, but can become gbest); the rest are the particles, one step each.
With 50 structures per cycle and `random_fraction = 0.4`, the swarm has 30
particles.

```toml
[general]
algorithm = "pso"

[pso]
random_fraction = 0.4
inertia         = [0.9, 0.4]
c1              = 2.0       # pull toward the particle's own best
c2              = 2.0       # pull toward the swarm's best
max_strain      = 0.10      # per step: Frobenius norm of the cell strain
max_shift       = 1.0       # per step, per molecular centre, Å
max_turn        = 30.0      # per step, per molecule, degrees
```

A velocity has three parts — a strain of the cell, a shift of each molecular
centre, a turn of each molecule — and is clipped each step to `max_strain`,
`max_shift`, `max_turn`. To pull one crystal toward another, molecules are
matched between the two (also over origin shifts), and orientations are
compared up to the molecule's own symmetry (for benzene, a 60° turn about its
axis is no turn). The particles start from cycle 0's lowest distinct
structures, with a small random velocity.

- Larger `c2` relative to `c1` concentrates the swarm on the best structure
  sooner; larger `c1` keeps particles exploring around their own finds.
- Lower `max_*` caps make the swarm move in smaller, safer steps.
- **Steps that do not fit are shortened.** If the molecules clash beyond repair
  at the end of a step, the whole velocity is halved, down to 1/8, until the
  structure can be built, and the particle keeps that shorter velocity. Small
  molecules hardly need it; for TMPA-An (84 atoms, Z = 4) 1 of 40 full steps
  could be built, and 32 of 40 at a quarter. The log counts the shortened
  steps. A particle for which not even 1/8 fits stays where it is, and a
  random structure takes its place in the cycle.

### 4.7 CMA-ES (`algorithm = "cmaes"`)

The standard (μ/μ_w, λ) covariance matrix adaptation evolution strategy, with
its default internal parameters. Each cycle is one generation of
λ = `structures_per_cycle` samples from a multivariate normal; the mean, the
step size and the covariance adapt toward the samples that ranked best, so
the strategy learns which combinations of variables the energy depends on.

A sample is a crystal around a starting structure, written as a vector of
`6 + 6·Z` numbers: six for the cell (always a valid cell), three per molecular
centre, three per molecular orientation. Each block is scaled so that one unit
means a comparable change:

```toml
[general]
algorithm = "cmaes"

[cmaes]
sigma         = 1.0     # initial step size, in the units below
strain_scale  = 0.05    # one unit of cell coordinate = 5 % strain
shift_scale   = 0.5     # one unit of a molecular centre = 0.5 Å
turn_scale    = 10.0    # one unit of an orientation = 10 degrees
restart_sigma = 0.05    # restart once the distribution has shrunk below this
stall         = 5       # ... or the best has not improved for this many generations
```

Samples are repaired like GA children, relaxed, and ranked by relaxed energy;
the sample itself stays where it was drawn. The first instance starts from the
best structure of cycle 0; it restarts from the next lowest distinct structure
when it has converged (`restart_sigma`) or stalled (`stall`).

**Budget.** CMA-ES learns its covariance over generations, and with Z = 4 it
works in 30 dimensions. The default budget (10 cycles × 50) gives it 10
generations, too few to learn much. At the same cost, more cycles of fewer
structures suit it better, e.g.:

```toml
[active_learning]
cycles               = 50
structures_per_cycle = 10
max_no_improve_cycles = 15
```

---

## 5. Comparing algorithms

Run the same input once per algorithm, changing only `algorithm` and
`output_dir`, then count what each found:

```bash
python tools/distinct_minima.py run_bach/ run_ga/ run_random/ run_bh/ --window 5
```

For each run, the tool groups the structures within `--window` kJ/mol per
molecule of that run's best into distinct minima (by the `[duplicates]` rule)
and lists them, with how often and how early each was found and which source of
candidates found it first. The lowest energy says how deep a search went; the
number of distinct low-energy minima says how much of the landscape it saw.

Each run's log also lists, per cycle, what every source of candidates
contributed (`biased`, `random`, `perturb`, `seed`, each GA operator, `hop`,
`pso`, `cmaes`) and which one found a new best; `final_report.json` keeps the
totals under `source_stats`.

When the answer is known (a benchmark molecule), two more tools say whether a
search found it, and how fast. `tools/compack_like.py A.cif B.cif` is the
article's comparison: a reimplementation of COMPACK's 20-molecule cluster test,
and the two structures count as the same packing when all 20 molecules match
and their RMSD is at most 0.8 Å, both minimized with the same model. And
`engine = "oracle"` (`[backend.oracle]`) replaces the energy with the
fingerprint distance to the known structure, so searches can be compared on how
fast they approach it without paying for, or depending on, an energy model.

Two cautions. Change only the algorithm between runs, or the comparison
measures something else. And a fixed `random_seed` does not make two runs
replicas (§8): compare several runs per algorithm, not one.

---

## 6. Option reference

Every key the input accepts, by table. **Default** is the value used when the
key is left out. Where the shipped `cryal.toml` sets something else, it says
**(example: …)**.

### `[general]`

| key | type | default | meaning |
|---|---|---|---|
| `molecule` | string | `"molecule.xyz"` | XYZ file of **one** molecule. Its atom order is the order every crystal is written in. Must exist. (example: `"examples/benzene.xyz"`) |
| `Z` | integer | `4` | molecules per unit cell |
| `random_seed` | integer | `42` | seed of Python's and NumPy's generators (see §8 on what it does and does not fix). (example: `33936`) |
| `output_dir` | string | `"AL_results"` | where everything is written (§7) |
| `log_level` | string | `"INFO"` | `"DEBUG"`, `"INFO"`, `"WARNING"` or `"ERROR"` |
| `resume` | boolean | `false` | continue an interrupted run in `output_dir`; the same as `--resume` |
| `algorithm` | string | `"bach"` | `"bach"`, `"ga"`, `"random"`, `"basin_hopping"`, `"pso"` or `"cmaes"` (§3) |

### `[backend]`

| key | type | default | meaning |
|---|---|---|---|
| `engine` | string | `"lammps_mace"` | `"lammps_mace"` (external LAMMPS with MACE-OFF23, the published run), `"ase"` (any ASE calculator, in process), `"uma"` (Meta's UMA, in process), `"nvalchemi"` (NVIDIA ALCHEMI Toolkit, batches on one GPU, in its own environment), `"mlip_worker"` (a machine-learned potential in its own environment, through a preset per family; below), `"oracle"` (no energy: the distance to a known structure, to test searches; below) |
| `energy_sanity_max` | number or `false` | `-100.0` | total energies (eV per cell) above this count as a failed relaxation; `false` switches the check off. Calibrated for MACE-OFF: another potential's zero of energy may need another value |

Energies from different engines or potentials are not comparable: never merge
databases built with different backends, and keep the backend when resuming.

### `[backend.lammps]` — read when `engine = "lammps_mace"`

| key | type | default | meaning |
|---|---|---|---|
| `input` | string | `"in_v3.lammps"` | LAMMPS input script for the relaxation. The shipped one is the article's protocol: a staged NPT anneal on a triclinic cell (20 K at 3000 bar, then 20 → 10 K and 10 K at 1 bar; 0.4 fs, 12 000 steps), then a conjugate-gradient minimization in which the cell is also relaxed isotropically at 1 bar (`fix box/relax iso`) |
| `command` | string | `"lmp"` | how to start LAMMPS. MACE needs the Kokkos GPU build: e.g. `"lmp -k on g 1 -sf kk -pk kokkos newton on neigh half"` (that is the example's value) |
| `species` | list of strings | `["C", "H", "O", "N"]` | element order of the LAMMPS atom types; must match `pair_coeff` and `mass` in the script. (example: `["C", "H"]`) |

### `[backend.ase]` — read when `engine = "ase"`

| key | type | default | meaning |
|---|---|---|---|
| `calculator` | string | `""` | dotted path to an ASE calculator class or factory, e.g. `"mace.calculators.mace_off"`; required |
| `calculator_kwargs` | table | `{}` | keyword arguments for it, e.g. `{ model = "medium", device = "cuda" }` |

The calculator is built once and reused. The ASE backend relaxes locally
(optimizer + cell filter, `[relaxation]`), not with the MD-NPT protocol of the
LAMMPS script. With `[parallel]`, its local slots are limited to one.

### `[backend.uma]` — read when `engine = "uma"`

| key | type | default | meaning |
|---|---|---|---|
| `model` | string | `"uma-s-1p1"` | UMA checkpoint |
| `task` | string | `""` | **mandatory, no default**: `"omc"` (organic molecular crystals — the one for CSP), `"omat"`, `"oc20"`, `"omol"`, `"odac"`. Each head has its own zero of energy |
| `device` | string | `"cuda"` | `"cuda"` or `"cpu"` |
| `inference_settings` | string | `"single_point"` | the mode, by the name the installed fairchem gives it. 2.27 refuses the old `"default"`; versions such as 2.13 know only `"default"` and `"turbo"`. Checked when the run starts. Energies in different modes may differ slightly: keep one per run |

### `[backend.nvalchemi]` — read when `engine = "nvalchemi"`

NVIDIA ALCHEMI Toolkit relaxes many structures **together** on one GPU: each
step evaluates the whole batch in one model call. It brings its own torch,
CUDA libraries and mace-torch, so it is installed in an environment of its
own, never in the one CrYAL and LAMMPS run in:

```bash
python3.12 -m venv ~/nvalchemi
~/nvalchemi/bin/pip install --extra-index-url https://download.pytorch.org/whl/cu130 \
    --extra-index-url https://pypi.nvidia.com 'nvalchemi-toolkit[cu13,mace]' ase
```

CrYAL starts `python` (below) as a worker process for every batch, in
`steps/batch_<first candidate>/` (`task.json`, `result.json`, `worker.log`).
The protocol is a triclinic NPT anneal (`stages`), then L-BFGS with the cell
at zero pressure to `fmax`. With `dtype = "float32"` the model computes only
the interaction energy in float32 and the atomic reference energies are added
in float64: total energies in float32 cannot rank crystals (errors of 0.17 eV
per cell for organic crystals of 336 atoms), the split reproduces float64 to
2 meV per cell. A structure that explodes is set aside and its stage repeated
for the rest of the batch; a stage whose neighbour list overflows (a cell
squeezed by the 3000 bar stage) is repeated with room for more neighbours.

**It is a different engine, not a faster LAMMPS.** On 30 TMPA-An candidates,
LAMMPS run twice ended in the same structure 10 times out of 10; LAMMPS and
nvalchemi, once in 27. Keep one engine for a whole search. Not available with
`[parallel]`.

| key | type | default | meaning |
|---|---|---|---|
| `python` | string | `""` | **required**: the interpreter of the nvalchemi environment, e.g. `"/home/me/nvalchemi/bin/python"` |
| `model` | string | `""` | **required**: a MACE `.model` file with a single head, such as MACE-OFF23 or MACE-OFF24. Checked when the input is read: models with several heads (MACE-MH-1), that take charge and spin (MACE-OMol) or with long-range electrostatics (MACE-POLAR-1) are refused; `mlip_worker` runs them |
| `device` | string | `"cuda"` | |
| `dtype` | `"float32"` or `"float64"` | `"float32"` | `"float64"` is slower and uses more memory; for checking |
| `cueq` | boolean | `true` | cuEquivariance kernels |
| `batch_size` | integer ≥ 1 | `32` | structures relaxed together. Larger is faster but needs more GPU memory (32 × 336 atoms ≈ 4 GB) and an interruption repeats the whole batch in progress |
| `timestep` | number > 0 | `0.4` | fs, NPT time step |
| `thermostat_time` | number > 0 | `40.0` | fs |
| `barostat_time` | number > 0 | `400.0` | fs |
| `pressure_coupling` | `"triclinic"`, `"anisotropic"` or `"isotropic"` | `"triclinic"` | |
| `stages` | list of `{ temperature = K, pressure = bar, steps = n }` | `[{ temperature = 20, pressure = 3000, steps = 6000 }, { temperature = 10, pressure = 1, steps = 6000 }]` | the NPT stages, in order; `[]` minimizes only |
| `fmax` | number > 0 | `0.001` | eV/Å, L-BFGS stops when the largest force is below this |
| `max_steps` | integer ≥ 1 | `10000` | L-BFGS steps; a structure that does not reach `fmax` is kept, and the log counts them |
| `timeout` | integer ≥ 0 | `0` | seconds for one batch; `0` = no limit |

### `[backend.mlip_worker]` — read when `engine = "mlip_worker"`

A machine-learned potential that lives in an environment of its own. Every
family pins its own torch (UMA/fairchem, the MACE foundation models, SevenNet,
DeePMD), so none can share an environment with the others nor with the one
CrYAL and LAMMPS run in. CrYAL starts `python` (below) as a worker process that
imports nothing from CrYAL; a **preset** builds the ASE calculator of one family:

| preset | what it loads |
|---|---|
| `"ase"` | any ASE calculator installed in that environment: `kwargs = { calculator = "package.module.Name", calculator_kwargs = { ... } }` |
| `"mace"` | a MACE `.model` file: MACE-OFF, MACE-OMol, MACE-MH-1, a fine-tuned model. A multi-head model needs `head`; the worker checks it against the model's own heads, because `MACECalculator` silently uses the last head when the one asked for does not exist |
| `"mace_polar"` | MACE-POLAR-1, MACE with long-range electrostatics: `model` is `"polar-1-s"`, `"polar-1-m"` or `"polar-1-l"` (downloaded to the MACE cache on first use) or a file. Electrostatics by Ewald sums, `pbc_handling = "pbc"` by default (`kwargs = { pbc_handling = "..." }` chooses another); charge 0 and spin multiplicity 1 are set on every structure (`kwargs` `charge`, `spin`) and recorded. Trained on OMol25 (ωB97M-V, dispersion included): `dispersion = "none"`, `"d3bj"` is refused |
| `"deepmd"` | a DeePMD-kit model file, `.pt` checkpoint or frozen `.pt2` (DPA-4, DPA-3…). A multi-task model needs `head`; a single-task one refuses it, because `DP()` ignores a head it does not use. Charge 0 and spin multiplicity 1 go to `atoms.info["charge_spin"]` when the model has a charge/spin embedding (DPA-4 OMol25 models do; `kwargs` `charge`, `spin`); giving them to a model without one is an error. `kwargs = { freeze = true }` exports the checkpoint to `.pt2` first, much faster on a GPU. The network computes in the model's precision (float32 for DPA-4) and the energy comes back in float64; `dtype` does not apply. A model whose file name says OMol25 was trained on isolated molecules (no stress labels, dispersion included): relaxing the cell or adding D3 with it is warned about |
| `"sevennet"` | a SevenNet checkpoint: a keyword the installed `sevenn` knows (`"7net-omni"`, `"7net-0"`, `"7net-mf-ompa"`…; downloaded on first use) or a file. `head` is the modal of a multi-modal model (SevenNet-Omni has 13: `"mpa"`, `"omat24"`, `"omol25_low"`, `"spice"`…), required by it and refused by a single-modal model, which `SevenNetCalculator` would ignore with only a warning. The PBE modals (`mpa`, `omat24`, `matpes_pbe`) have no dispersion: without `"d3bj"` (`dispersion_xc = "pbe"`) the log warns; the `omol25_*` and `spice` modals include it, and `"d3bj"` is refused. The energy is float32 (2.4e-4 eV resolution for a 336-atom cell) |
| `"uma"` | Meta's UMA (`fairchem-core`): `model` is a registered name (`"uma-s-1p2p1"`) or a checkpoint file; `head` is the task, **required**: `"omc"` for organic molecular crystals (it was trained with dispersion, PBE+D3: `dispersion = "none"`, and `"d3bj"` is refused); `"omol"` was trained without stress labels, and relaxing the cell with it is warned about. fairchem has no default inference mode: `dtype = "float64"` selects `"single_point_fp64"`, `"float32"` `"single_point"`; `kwargs = { inference_settings = "..." }` chooses another. The identity hashes the checkpoint a name resolves to |

SevenNet's environment, as checked: `python3.12 -m venv ~/sevennet &&
~/sevennet/bin/pip install "torch<2.16" sevenn==0.13.0 torch-dftd ase`
(SevenNet-Nano is not in sevenn 0.13.0). Through the worker, SevenNet-Omni
(`mpa` + D3(BJ), PBE) gives exactly the energy of `SevenNetCalculator` plus
torch-dftd called directly on 336-atom TMPA-An cells.

DeePMD-kit's environment, as checked: `python3.12 -m venv ~/deepmd &&
~/deepmd/bin/pip install "deepmd-kit[torch]==3.2.1" ase` (it pins torch 2.11);
DPA-4 models from `deepmodelingcommunity` on Hugging Face, no registration.
Through the worker, DPA4-Neo-OMol25 gives the energy of `DP()` called directly
to within 5e-6 eV per 336-atom TMPA-An cell, which is DP's own run-to-run
spread (its float32 network). **A trap when checking by hand:** an ASE
calculator recomputes only when positions, cell or atoms change, not
`atoms.info`, so changing `charge_spin` on the same structure returns the
cached energy unless the calculator is reset.

MACE-POLAR-1's environment, as checked: `python3.12 -m venv ~/mace-foundations
&& ~/mace-foundations/bin/pip install mace-torch==0.3.17 "torch<2.16"
git+https://github.com/WillBaldwin0/graph_electrostatics.git@v0.4.4`. **torch
2.16 no longer has `torch.jit.script`, which e3nn 0.4.4 (pinned by mace-torch)
uses on import**: pip installs 2.16 unless told otherwise. Through the worker,
polar-1-m gives exactly the energy of `mace_polar()` called directly on
336-atom TMPA-An cells.

UMA's environment, as on the machine it was checked on (fairchem-core 2.27.0,
torch 2.13, RTX 5070): `python3.12 -m venv ~/fairchem && ~/fairchem/bin/pip
install fairchem-core`, plus access to `facebook/UMA` on Hugging Face and a
token saved with `huggingface-cli login` (the checkpoint downloads on first
use). Through the worker, uma-s-1p2p1 (`omc`, `single_point_fp64`) gives
exactly the energy of `FAIRChemCalculator` called directly on 336-atom TMPA-An
cells.

**How candidates reach the worker.** A serial run gives it a cycle's
candidates in batches of `batch_size`, one process per batch, in
`steps/batch_<first candidate>/` (`mlip_task.json`, `mlip_result.json`,
`mlip_worker.log`): the model is loaded once per batch and the structures are
relaxed one after another. With `[parallel]`, each slot relaxes one candidate in
a process of its own, in the candidate's step directory, like LAMMPS: so
`local_gpus` puts each slot on its GPU (the worker's log says which one it
saw), and a remote worker runs the potential from its own environment
(`python` may start with `~`, expanded on each machine; a weights file is
copied to the workers like a LAMMPS input). The model is then loaded once per
candidate; MACE-OFF23 small loads in about 2 s.

**GPU memory**, as measured for one 336-atom cell (TMPA-An) on a 12 GB RTX 5070,
desktop included: DPA4-Neo 3.9 GB, MACE-OFF24 medium 5.9, UMA-S `omc` 6.8,
MACE-MH-1 7.9, MACE-POLAR-1-M 10.2. MACE-OMol-0 runs out in float64; it fits with
`kwargs = { enable_cueq = true }` (8.3 GB, same energies; needs cuequivariance in
that environment) or with `dtype = "float32"` (9.6). SevenNet-Omni runs out, with
or without D3. With `[parallel]`, every slot loads a model of its own.

**The relaxation** is `stages`, in order, each from where the previous one
ended; the last must be a minimization, which uses `[relaxation]` (optimizer,
`fmax`, `max_stress`, `cell_factor`, `max_steps`, `relax_cell`), as for the
`ase` engine. A structure that has not reached `fmax` and `max_stress` in
`max_steps` is discarded, and the end of each cycle reports how much of the
budget the relaxations needed. An `npt` stage
(Berendsen, anisotropic cell, in ASE) is available but **not validated**
against the LAMMPS protocol of the article, and the log says so.

**One model per run.** The worker reports what ran: the preset, the model and
the sha256 of its weights file, the head, the dispersion, the dtype and the
version of the family's package (plus torch, ASE and Python). The first record
of a run writes it to `mlip_identity.json` in `output_dir`, every record keeps
a short id of it under `mlip` (keyed by `"backend"` or by its level's name), and
a record — or a resumed run, or a remote worker — with a different model, head,
dispersion, dtype or package version **stops the run** before its energy enters
the database. Different torch, ASE or Python versions only warn.

**Training data** (for fine-tuning a potential on the molecule at hand): with
`frames_every = n`, every n-th step of each relaxation and its last structure
go to `frames.extxyz` in the candidate's step directory, with the potential's
energy, forces and stress. `cryal export-training OUTPUT_DIR OUT.extxyz
[--level NAME] [--kept-only]` gathers them in one file, each frame labelled
with its step, its level and whether the candidate entered the database
(`kept`). CrYAL trains nothing: each family's own tool does
(`mace_run_train`, `dp --pt train ... --finetune`, SevenNet's), and the model
it produces comes back through `model`. With remote workers, set
`parallel.fetch_step = true`, or the frames stay on those machines.

Licences of the weights are the user's to accept: the MACE foundation models
and MACE-OFF are under the Academic Software Licence (non-commercial), DPA-4
under CC BY-NC 4.0, UMA under the FAIR Chemistry License (registration on
Hugging Face). SevenNet's code is MIT; its documentation states no licence for
the pretrained weights and asks users to cite its papers (SevenNet itself,
doi 10.1021/acs.jctc.4c00190; SevenNet-Omni, doi 10.1038/s41467-026-70195-8;
https://sevennet.readthedocs.io/en/latest/cite.html). CrYAL ships no weights.

| key | type | default | meaning |
|---|---|---|---|
| `python` | string | `""` | **required**: the interpreter of the potential's environment, e.g. `"~/mace-foundations/bin/python"` |
| `preset` | string | `""` | **required**: `"ase"`, `"mace"`, `"mace_polar"`, `"deepmd"`, `"sevennet"` or `"uma"` (above) |
| `model` | string | `""` | the weights file (for `"uma"`, `"mace_polar"` and `"sevennet"`, also a registered name); required by every preset but `"ase"` |
| `head` | string | `""` | the head of a multi-head model, required when the model has more than one (SevenNet: the modal); for `"uma"` the task, always required |
| `dispersion` | `"none"` or `"d3bj"` | — | **required, no default**: `"none"` when the training data already include dispersion (MACE-OFF, MACE-OMol, UMA `omc`) or none is wanted; `"d3bj"` adds D3(BJ) with torch-dftd, as `mace_mp` does |
| `dispersion_xc` | string | `""` | with `"d3bj"`, required: the functional the model was trained on (`"pbe"` for PBE-trained heads) |
| `device` | string | `"cuda"` | |
| `dtype` | `"float64"` or `"float32"` | `"float64"` | float32 total energies of a few hundred atoms are past its resolution (the log warns) |
| `kwargs` | table | `{}` | extra keyword arguments for the preset's calculator (for `"ase"`: `calculator` and `calculator_kwargs`) |
| `batch_size` | integer ≥ 1 | `16` | candidates per worker process in a serial run |
| `stages` | list of tables | `[{ type = "minimize" }]` | `{ type = "minimize" }` (settings from `[relaxation]`) or `{ type = "npt", temperature = K, pressure = bar, steps = n }` with optional `timestep` (fs, 0.5), `taut` (fs, 100), `taup` (fs, 1000), `compressibility` (1/bar, 1e-4); the last stage must be a minimization |
| `frames_every` | integer ≥ 0 | `0` | save every n-th step as training data; `0` = off |
| `timeout` | integer ≥ 0 | `0` | seconds for one worker process; `0` = no limit |

### `[backend.oracle]` — read when `engine = "oracle"`

A bench for searches, not a way to predict crystals. It relaxes nothing: a
structure's "energy" is its fingerprint distance (Oganov–Valle, intermolecular,
0 to 1; `cryal/fingerprint.py`) to a reference structure, times `scale`. A
search told how far it is from the answer can be compared with another on how
fast it gets there, without paying for an energy model and without the model's
errors deciding the outcome (the "oracle" fitness of GAmuza: Kadan et al.,
*J. Chem. Theory Comput.* 2023, doi 10.1021/acs.jctc.3c00853).

| key | type | default | meaning |
|---|---|---|---|
| `reference` | string | (required) | the structure to score against, any atom order (it is reordered molecule by molecule at start) |
| `scale` | number | `1.0` | eV per unit of distance |

- **Use the reference minimized with the model the search relaxes with.** The
  fingerprint moves with density, and a room-temperature structure is ~8 % less
  dense than the same packing at 0 K. On the benchmark's anthracene search, the
  score told the experimental packing from the rest with an AUC of 0.63 against
  the room-temperature CIF, and of 0.995 against that CIF minimized with
  MACE-OFF23 small.
- Alone, the bench is geometric: structures are scored as generated or bred,
  unrelaxed. As the last level of a `[[level]]` chain it scores the minimum
  the levels before it reached.
- Set `energy_sanity_max = false` (or at least `scale`): the scores are
  positive, and the default bound would reject them all.

### `[relaxation]` — read by the `ase`, `uma` and `mlip_worker` engines

| key | type | default | meaning |
|---|---|---|---|
| `optimizer` | string | `"LBFGS"` | `"LBFGS"`, `"FIRE"`, `"BFGS"`, `"BFGSLineSearch"` or `"GPMin"` |
| `fmax` | number | `0.05` | convergence: largest force, eV/Å |
| `max_stress` | number ≥ 0 | `0.05` | convergence: largest component of the stress left on the cell, GPa. `0`: not checked |
| `cell_factor` | number ≥ 0 | `30.0` | divides the force that ASE's cell filter makes of the stress: smaller moves the cell more. `0`: the number of atoms, ASE's default |
| `max_steps` | integer | `1000` | a relaxation not converged by then is discarded; the end of each cycle reports how much of this budget the relaxations needed |
| `relax_cell` | boolean | `true` | relax the cell as well as the positions |

**Why the stress has a limit of its own.** ASE's cell filter turns the stress
into a force, stress × volume ÷ `cell_factor`, and compares it with `fmax`.
With its default factor, the number of atoms, a molecular crystal (about 10 Å³
per atom) passes `fmax = 0.05` with up to ~0.8 GPa left on it. That was the
relaxation of these engines before `max_stress`. On 20 freshly generated
candidates (10 of naphthalene, 36 atoms; 10 of TMPA-An, 336; MACE-OFF23 small),
FIRE to `fmax = 0.05` called 18 converged. None was below 0.05 GPa, and the
median energy was 18 (naphthalene) and 29 kJ/mol per molecule (TMPA-An) above
the lowest found from the same start. With the defaults above, 18 of 20 ended
below 0.05 GPa, in a median of 120 (TMPA-An) and 300 steps (naphthalene), 582
at most. The other two: one was still oscillating at 1000 steps, and in one the
potential fused two carbons, whatever the optimizer. FIRE with the same
criteria converged 10 of 20.

A run started before `max_stress` existed must not be resumed with these
defaults: its energies would not be comparable. To continue it, write
`optimizer = "FIRE"`, `max_steps = 500`, `max_stress = 0` and `cell_factor = 0`
(`cryal convert` writes them for an old `ase` or `uma` input).

### `[[level]]` — several levels of theory, one after the other

Instead of `[backend]`, a run can relax every candidate through a chain of
levels, each a backend of its own, in the manner of USPEX's relaxation steps.
For example, a small model first, then a larger one, then DFT:

```toml
[[level]]
name   = "small"
engine = "lammps_mace"
[level.lammps]
input   = "in_small.lammps"
command = "lmp -k on g 1 -sf kk -pk kokkos newton on neigh half"

[[level]]
name   = "medium"
engine = "lammps_mace"
[level.lammps]
input   = "in_medium_minimize.lammps"
command = "lmp -k on g 1 -sf kk -pk kokkos newton on neigh half"

[[level]]
name   = "dft"
engine = "ase"
energy_sanity_max = false
[level.ase]
calculator        = "ase.calculators.cp2k.CP2K"
calculator_kwargs = { xc = "PBE" }
[level.relaxation]
fmax = 0.05
max_steps = 300
```

- **Order.** The levels run in the order they are written; there is no limit
  on how many. Each starts from the geometry the previous one ended with, and
  every candidate goes through all of them. The run summary lists them in
  order before anything is computed.
- **The energy that counts is the last level's.** The surrogate learns from
  it, the stopping rule compares it, the database ranks by it. Every level's
  energy is kept in the record, in order, as `level_energies`.
- **Each level is self-contained.** Its keys are those of `[backend]` (`engine`,
  `energy_sanity_max`), plus `name` and the tables `[level.lammps]`,
  `[level.ase]`, `[level.uma]`, `[level.nvalchemi]` and `[level.relaxation]`,
  with the same keys as `[backend.lammps]` … `[relaxation]` above. What a
  level does not set takes the engine's default — never another level's
  value. A file with `[[level]]` tables cannot also have `[backend]` or
  `[relaxation]`. A table such as `[level.lammps]` belongs to the `[[level]]`
  written just above it, so write each level whole before starting the next.
- **`name`** labels the level in the log, in rejection reasons and in its
  working directory (`steps/<candidate>/level<k>_<name>/`); it defaults to the
  engine's name, and two levels cannot share one. `energy_sanity_max` is per
  level, since it depends on that level's zero of energy.
- **Checks after every level.** The energy bound and molecular integrity are
  checked after each level, not only at the end: a candidate that fails a level
  is discarded there (the reason begins `level <k> (<name>):`), and never
  reaches the more expensive levels. The overlap gate runs once, before level 1.
- **Engines.** Any backend can be a level. DFT runs through `engine = "ase"`
  with the code's ASE calculator (SIESTA, CP2K, Quantum ESPRESSO, …): ASE's
  optimizer relaxes cell and positions, and the code computes each step's
  energy and forces. A later level usually only needs to minimize: give it an
  input script without MD (`[level.lammps] input`), or `stages = []` in
  `[level.nvalchemi]`.
- **Batches and parallel runs.** If any level is batched (`nvalchemi`), each
  group of candidates goes through level 1 together, the survivors through
  level 2, and so on; as with a single batched backend, `[parallel]` is then
  refused. Otherwise `[parallel]` works as usual: a worker receives every
  level's files and runs the whole chain for its candidate, so it needs every
  level's software installed. A chain runs several candidates at once in one
  process only if all of its levels can.
- **What is yours to check.** Whether the machines can run every level — two
  models in the GPU's memory, a DFT code on a worker's `PATH` — is not
  something CrYAL can know. It validates each level's configuration at start
  and warns about programs missing on a worker; the rest is up to you.
- **Resuming.** The levels are written to `levels.json` in `output_dir`. A
  resumed run whose levels differ in number, name or engine is refused, since
  its energies would not be comparable with the database's; a change in a
  level's settings alone is allowed, with a warning naming it.

### `[active_learning]` — the budget, for every algorithm

| key | type | default | meaning |
|---|---|---|---|
| `cycles` | integer | `10` | cycles (generations) after cycle 0. **(example: `20`, the article's search)** |
| `initial_structures` | integer | `100` | random structures in cycle 0 |
| `initial_design` | `"random"` or `"maximin"` | `"random"` | how cycle 0's generated structures are chosen (below) |
| `initial_pool_factor` | number ≥ 1 | `3.0` | with `"maximin"`: generate this many times `initial_structures` and keep `initial_structures` of them |
| `structures_per_cycle` | integer | `50` | candidates per cycle; λ for CMA-ES |
| `pool_size` | integer | `20` | BACH only: best structures whose perturbed copies join each cycle |
| `max_no_improve_cycles` | integer | `3` | stop when the best energy has not improved (by `improvement_threshold`) for this many cycles |
| `improvement_threshold` | number ≥ 0 | `1e-4` | eV per cell: a cycle whose best energy is within this of the previous cycle's counts as no improvement. `1e-4` is the published rule; a resumed run replays the rule with the value in the input |
| `stop_completeness` | number in [0, 1] | `0` | also stop when the low-energy landscape is estimated this complete (below); `0`: off |
| `completeness_estimator` | `"chao1"` or `"good_turing"` | `"chao1"` | which estimate `stop_completeness` is compared with |
| `completeness_window` | number > 0 | `10.0` | kJ/mol per molecule above the best within which structures count |
| `ga_fraction` | number in [0, 1] | `0.0` | BACH only: share of the random part bred by the GA (§4.2) |

**Maximin cycle 0.** With `initial_design = "maximin"`, cycle 0 generates
`initial_pool_factor × initial_structures` structures and keeps
`initial_structures` of them, spread out instead of clumped. Each space group
keeps its share of the draws, so the `[space_groups]` weights still decide how
many come from each group. Within a group, the structures are chosen greedily
to maximise the smallest distance between them (a maximin design) in the GP's
features (a, b, c, α, β, γ, density, and the anisotropy feature when
`gp.anisotropy` is on), standardised over the whole pool as the GP does. The
idea is Egorova et al.'s (*J. Phys. Chem. A* 2020, doi 10.1021/acs.jpca.0c05006),
who used maximin designs to choose the training structures of their Gaussian
process; there it beat random choice once the training set held more than about
30 % of the landscape. It applies to cycle 0 of every algorithm, not to later
cycles, and the seeds are added as before. Generating costs little (anthracene:
300 structures in about 9 s); only the kept ones are relaxed.

The choice is made before relaxation, while the GP learns from relaxed cells.
On the benchmark's cycle-0 structures, relaxation scrambles distances in these
features considerably (rank correlation 0.3–0.4 between distances before and
after), yet a maximin subset picked before relaxing was still more spread out
after it than random subsets of the same size. Whether that helps a search has
not been measured.

**Completeness.** Every cycle the log estimates how much of the low-energy
landscape the run has seen, and `final_report.json` keeps the last estimate
under `completeness`. Each evaluated structure within `completeness_window`
kJ/mol per molecule of the best is an observation; structures that are the
same by `[duplicates]` are one distinct structure; f₁ and f₂ count the distinct
structures seen once and twice. Two standard estimates follow:

- **`chao1`**: the share of the distinct structures already seen,
  S_obs / (S_obs + f₁(f₁ − 1) / (2(f₂ + 1))), the bias-corrected Chao1 estimate
  of how many there are. It is what Neumann and van de Streek (*Faraday
  Discuss.* 2018, doi 10.1039/C8FD00069G) stop on: search until 99 % of the
  structures are estimated to be found.
- **`good_turing`**: 1 − f₁ / n, the chance that the next structure is one
  already seen. It weighs structures by how often they come up, and reaches a
  high value sooner.

With `stop_completeness` set (0.99, say), a run stops when the chosen estimate
reaches it, or by `max_no_improve_cycles`, whichever comes first; to stop on
completeness alone, raise `max_no_improve_cycles`. It never stops on it before
cycle 1 has finished, nor with fewer than 20 observations in the window.

- **The window.** 10 kJ/mol per molecule suits a model whose ranking can be
  trusted to about that, such as MACE-OFF24 medium. With a small model the
  experimental structure can lie further up (the benchmark found phases that
  small put above that window): widen it.
- **Guided searches.** Both estimates assume the structures are drawn at random
  from a fixed distribution. `algorithm = "random"` comes close. BACH, the GA
  and basin hopping return on purpose to what they have found, repeat
  structures more often than chance would, and so look more complete than
  they are: for them the estimate is indicative.

**Choosing `improvement_threshold`.** The default, `1e-4` eV per cell, is below
the noise of both engines, so a structure found again with a slightly lower
energy resets the count of cycles without improvement. The noise differs by
engine:
- **`lammps_mace`.** The full protocol is not deterministic (its MD stage), and
  the same basin comes back a few meV per cell apart. In 24 benchmark searches,
  more than half of the resets were the same structure found again, less than
  0.1 kJ/mol per molecule lower. A threshold of **1–5 meV per cell** would have
  saved 15–20 % of the relaxations and lost nothing.
- **`nvalchemi`.** It converges more finely: such resets were rare (4 of 24). In
  one search, a reset caused by noise kept the search alive for the cycle that
  then found a real improvement and the experimental structure. Any threshold
  of 1 meV per cell or more would have stopped it a cycle earlier. Keep the
  default unless the budget matters more.

A larger threshold only ever stops a search earlier. With 3 cycles of patience
the rule is already close to the limit: a real improvement sometimes comes
right after 3 cycles without one. Raising the threshold therefore trades cost
for that risk.

### `[space_groups]`

| key | type | default | meaning |
|---|---|---|---|
| `weights` | table `{ group = weight }` | `{ 14 = 36, 2 = 24, 19 = 11, 15 = 7, 4 = 6, 9 = 4, 33 = 2, 61 = 2 }` | space groups the generator draws from (1–230) and their weights, the CSD frequencies for organic crystals by default |

The cell is drawn for each group's crystal system (trigonal and rhombohedral in
the hexagonal setting). Above group 74 a group usually needs `Z` to match its
Wyckoff multiplicities; a group that never yields a structure is named in the
log with PyXtal's reason.

### `[volume]`

| key | type | default | meaning |
|---|---|---|---|
| `min`, `max` | number | — | volume window in Å³. Left out, it is computed from `density` and the molecular weight |
| `density` | `[low, high]` | `[0.8, 1.6]` | g/cm³: the only physical prior of a blind search |
| `expansion_factors` | list of numbers | `[1.0, 1.05, 1.10, 1.15, 1.20, 1.35, 1.50]` | when molecules cannot be placed (generator) or still clash (repair of P1 children), the cell is expanded by these factors in turn |

### `[cell]`

| key | type | default | meaning |
|---|---|---|---|
| `min_axis` | number | `9.0` | Å; cells with an axis shorter than this are rejected. Scale it with the molecule: benzene needs about 5. **(example: `5.0`)** |

### `[monoclinic_beta]`

| key | type | default | meaning |
|---|---|---|---|
| `range` | `[low, high]` | `[90.0, 150.0]` | degrees, the β window for monoclinic groups (also the β range of BACH's candidates) |
| `distribution` | string | `"uniform"` | `"uniform"` (blind) or `"triangular"` (informed) |
| `mode` | number | — | the peak of the triangular distribution; without it `"triangular"` falls back to uniform, with a warning |

### `[orientation]`

| key | type | default | meaning |
|---|---|---|---|
| `sampling` | string | `"uniform"` | how the generator orients the molecules: `"uniform"`, or `"pyxtal"` for PyXtal's own turns, the only behaviour up to CrYAL 1.1 |

PyXtal does not reorient the molecule: it starts from the orientation the
molecule has in `molecule.xyz`. For a molecule in a general position it then
turns it about an axis drawn in a cube by an angle drawn uniformly, and half
of the time by a further 90°, 180° or 270° about x, y or z. That is not
uniform over orientations. It favours small turns, so the molecules tend to
keep the orientation of the input file. Measured with PyXtal 1.1.4 on
anthracene: 8–12 % of the generated structures have the molecule within 30°
of the file's orientation, against 0.75 % for uniform orientations.

If `molecule.xyz` was cut out of an experimental CIF without changing its
Cartesian coordinates, that orientation is the experimental one relative to
the cell axes (in monoclinic cells, up to a turn of β − 90° about b), and the
generator leans towards it.

`"uniform"` turns the molecule by a uniformly random rotation before every
PyXtal call. PyXtal's own turn then acts on a uniformly random orientation, so
the result is uniform and no longer depends on the file. A molecule on a
special position keeps the orientations the site allows; its free angle about
the site axis was uniform already. It applies wherever the generator is used:
cycle 0, the random half of BACH's cycles, the random search, and the random
structures of the other algorithms. `"pyxtal"` takes no extra random numbers.

`"uniform"` is the default so that a search does not depend on the orientation
in its input file. `cryal convert` writes `"pyxtal"`, which is what an old input
meant; write it too to resume a run started before the default changed.

### `[gp]` — BACH only

| key | type | default | meaning |
|---|---|---|---|
| `enabled` | boolean | `true` | `false` is the ablation control: no GP bias (the pool stays) |
| `anisotropy` | boolean | `false` | add the longest/shortest axis ratio as a feature |
| `kernel` | string | `"matern25"` | `"matern25"` or `"rbf"` |
| `n_restarts` | integer | `5` | restarts of the hyperparameter optimizer |
| `ei_xi` | number | `0.01` | EI's exploration margin (eV); larger explores more |
| `ei_candidates` | integer | `50000` | random points the acquisition is evaluated on |
| `ei_suggestions` | integer | `20` | suggestions that bias the next batch |
| `acquisition` | string | `"ei"` | `"ei"`, `"ucb"` or `"thompson"` (§4.1) |
| `ucb_kappa` | number ≥ 0 | `2.0` | `"ucb"` only: weight on σ |
| `batch` | string | `"diverse"` | `"diverse"` or `"believer"` (§4.1) |
| `pool` | integer ≥ 1 | `2000` | candidates `"thompson"` and `"believer"` work on |

### `[ga]` — the GA, and BACH + GA

| key | type | default | meaning |
|---|---|---|---|
| `population_size` | integer ≥ 1 | `20` | distinct structures eligible as parents |
| `tournament_size` | integer ≥ 1 | `3` | a parent is the best of this many drawn at random |
| `operators` | table | `{ crossover = 0.5, strain = 0.1, rotation = 0.1, translation = 0.1, immigrant = 0.2 }` | weights; one left out is 0; at least one positive. BACH + GA ignores `immigrant` |
| `strain_sigma` | number ≥ 0 | `0.10` | std of each component of the strain tensor |
| `max_rotation` | number ≥ 0 | `45.0` | degrees, largest turn of a molecule |
| `max_translation` | number ≥ 0 | `1.0` | Å, largest shift of a molecule |
| `fraction_mutated` | number in (0, 1] | `0.5` | share of the molecules a rotation or translation moves (at least one) |
| `selection` | `"energy"` or `"niches"` | `"energy"` | how the tournament picks a parent: the lowest energy, or the highest shared fitness (below) |
| `niche_by` | `"fingerprint"` or `"space_group"` | `"fingerprint"` | with `selection = "niches"`: what makes a niche |
| `keep_symmetry` | boolean | `false` | operators that keep the parent's space group (below) |

**Niches** (GAtor's fitness sharing: Curtis, Rose and Marom, *Faraday Discuss.*
2018, doi 10.1039/C8FD00067K). Each parent's fitness is its energy scaled to
[0, 1] across the population, best = 1, divided by the size of its niche, so a
packing the search keeps finding breeds less. With `niche_by = "fingerprint"`
the niches are clusters of the population by fingerprint distance, found by
affinity propagation as in GAtor; with `"space_group"`, the relaxed space group
at 0.1 Å (`space_group_relaxed`). A parent whose fingerprint or group is
unknown is a niche of its own. Each generation's log gives the niches' sizes.
Whether niching helps a search has not been measured in CrYAL yet.

**Operators that keep the space group** (`keep_symmetry = true`; GAmuza: Kadan
et al., *J. Chem. Theory Comput.* 2023, doi 10.1021/acs.jctc.3c00853). The
default operators work on all Z molecules and write the child in P1. With this
option, a parent whose relaxed structure has one independent molecule in a
general position (Z' = 1: spglib finds, at 0.1 Å, exactly Z operations, and
they rebuild every molecule of the parent within 0.3 Å) is bred through that
molecule: rotation and translation move it, strain deforms the cell averaged
over the group's operations, crossover (two parents of the same group and the
same point operations) blends the cells and takes the molecule's orientation
from one parent and its position from the other. The rest of the cell is
rebuilt by the group, so the child has exactly the parent's group; it is
recorded as `ga_<operator>_sym`, with that group as its `space_group`.
Contacts are relieved only by expanding the cell isotropically, which keeps
the symmetry. A parent outside that case (a molecule on a special position,
Z' < 1, or a structure whose symmetry was lost) breeds with the default P1
operators, recorded as `ga_<operator>`; each generation's log says how many
parents qualified. The relaxation that follows is free: it may lower the
symmetry. Whether this helps a search has not been measured in CrYAL yet.

### `[duplicates]` — the GA, BACH + GA, basin hopping, PSO, CMA-ES and `tools/distinct_minima.py`

When two relaxed structures count as the same minimum, wherever a search needs
distinct structures (the GA's population, basin hopping's and PSO's starting
points, CMA-ES's restarts).

| key | type | default | meaning |
|---|---|---|---|
| `energy` | number ≥ 0 | `0.002` | eV per molecule: energies must agree within this |
| `fingerprint` | number in [0, 1] | `0.02` | and the packings within this Oganov–Valle cosine distance, over intermolecular distances. `0` compares densities instead |
| `density` | number ≥ 0 | `0.005` | g/cm³, used only when `fingerprint = 0` |

On benzene, one crystal reached twice (0.01 Å of noise, 0.2 % on the cell) gave
fingerprint distances ≤ 0.007, and crystals differing only in how the molecules
are turned ≥ 0.032; the default sits between. Calibrate it on your own run:
`python tools/distinct_minima.py run/ --calibrate` prints the distances between
every two structures of equal energy, and the threshold goes in the gap.

### `[basin_hopping]` — `algorithm = "basin_hopping"` only

| key | type | default | meaning |
|---|---|---|---|
| `walkers` | integer ≥ 1 | `10` | independent chains |
| `temperature` | number ≥ 0 | `0.01` | kT in eV per molecule; 0 accepts only downhill moves |
| `moves` | table | `{ strain = 1, rotation = 1, translation = 1 }` | weights of the moves; one left out is 0 |
| `strain_sigma` | number ≥ 0 | `0.10` | as in `[ga]` |
| `max_rotation` | number ≥ 0 | `45.0` | degrees |
| `max_translation` | number ≥ 0 | `1.0` | Å |
| `fraction_mutated` | number in (0, 1] | `0.5` | share of the molecules a rotation or translation moves |
| `keep_symmetry` | boolean | `false` | moves on the independent molecule that keep the space group (below) |
| `prune` | boolean | `false` | cut a trajectory that reaches a minimum an older one already visited (below) |
| `trajectory_length` | integer ≥ 0 | `0` | cut every trajectory after this many cycles; 0: never |

The last three come from quasi-random basin hopping (QR-BH: Yang and Day,
*J. Chem. Theory Comput.* 2021, 17, 1988, doi 10.1021/acs.jctc.0c01101), which
found minima sooner than quasi-random sampling alone, best with a high
temperature and many short trajectories.

- **`keep_symmetry`**: as `[ga] keep_symmetry`. A walker whose minimum has one
  independent molecule in a general position moves that molecule, and the
  group rebuilds the cell; trials are `hop_<move>_sym`, with their group. Other
  walkers make the P1 moves.
- **`prune`**: after each cycle, a trajectory that has just accepted a minimum
  visited (as its start or an accepted minimum, same structure by
  `[duplicates]`) by an **older** trajectory of **another** walker is cut. A walker
  returning to its own history, earlier trajectories included, is not cut, and
  of two trajectories that meet the older is kept.
- **`trajectory_length`**: every trajectory is cut after that many cycles.
- **Restarts.** A cut walker spends its next cycle's trials on fresh structures
  from the generator (`hop_restart`), and the lowest of them, relaxed, becomes
  the start of its new trajectory without the Metropolis test. QR-BH restarts
  from a new quasi-random (Sobol) structure; CrYAL's generator places molecules
  through PyXtal, whose draws cannot follow a Sobol sequence, so the restarts
  are random.
- The minimum where a trajectory was cut carries `cut` (the reason) in the
  database, and the log names each cut, so a resumed run continues the same
  trajectories.

Whether these options help has not been measured in CrYAL yet.

### `[pso]` — `algorithm = "pso"` only

| key | type | default | meaning |
|---|---|---|---|
| `random_fraction` | number in [0, 1] | `0.4` | share of each cycle that is fresh random structures; the rest are the particles |
| `inertia` | `[start, end]` | `[0.9, 0.4]` | inertia weight, falling linearly over the run |
| `c1` | number ≥ 0 | `2.0` | pull toward the particle's own best |
| `c2` | number ≥ 0 | `2.0` | pull toward the swarm's best |
| `max_strain` | number ≥ 0 | `0.10` | per step, Frobenius norm of the cell strain |
| `max_shift` | number ≥ 0 | `1.0` | Å per step, per molecular centre |
| `max_turn` | number ≥ 0 | `30.0` | degrees per step, per molecule |

### `[cmaes]` — `algorithm = "cmaes"` only

| key | type | default | meaning |
|---|---|---|---|
| `sigma` | number ≥ 0 | `1.0` | initial step size, in the scaled units |
| `strain_scale` | number ≥ 0 | `0.05` | one unit of a cell coordinate |
| `shift_scale` | number ≥ 0 | `0.5` | Å, one unit of a molecular centre |
| `turn_scale` | number ≥ 0 | `10.0` | degrees, one unit of an orientation |
| `restart_sigma` | number ≥ 0 | `0.05` | restart when σ × the longest axis of the distribution falls below this |
| `stall` | integer ≥ 1 | `5` | restart when the instance's best has not improved for this many generations |

### `[chpi]` — the CH–π contact optimizer

A greedy geometric step, applied to every candidate before relaxation, that
moves molecules to bring H atoms to `d_target` from aromatic ring centroids.
Needs RDKit. An ablation found that it does not improve the search, and the
article's search ran with it off, and it is off unless `enabled = true`.
An input converted by `cryal convert` from the old format, which turned it on
when left out, gets `enabled = true` written into it, so the converted run is
the old one.

| key | type | default | meaning |
|---|---|---|---|
| `enabled` | boolean | `false` | run the optimizer. The article's search ran without it |
| `d_range` | `[low, high]` | `[2.6, 3.5]` | Å, H···centroid distances counted as a contact |
| `d_target` | number | `3.0` | Å, the distance a move aims for |
| `d_search` | number | `5.0` | Å, search radius when listing contacts. **(example: `6.0`)** |
| `angle_ch_centroid_min` | number | `110.0` | degrees, smallest C–H···centroid angle of a contact |
| `angle_from_normal_max` | number | `55.0` | degrees, largest angle from the ring normal |
| `max_iter` | integer | `1000` | iterations per structure. **(example: `100`)** |
| `max_no_improve` | integer | `50` | stop after this many iterations without more contacts. **(example: `10`)** |

### `[contacts]`

Smallest intermolecular distances a structure may have before relaxation: used
to filter seed perturbations and, for the P1 searches, by the repair of every
child.

| key | type | default | meaning |
|---|---|---|---|
| `min_hh` | number | `1.8` | Å, H···H |
| `min_heavy` | number | `2.5` | Å, between two non-H atoms |
| `min_hx` | number | `1.8` | Å, H···non-H |

### `[seeds]`

| key | type | default | meaning |
|---|---|---|---|
| `enabled` | boolean | `true` | load structures from `folder` into cycle 0 |
| `folder` | string | `"Seeds"` | CIF or POSCAR files; empty or missing means none |
| `perturbations_per_seed` | integer | `30` | perturbed copies added per seed (BACH's pool uses a third of this, at least 2) |
| `max_rotation` | number | `30.0` | degrees, largest turn of a perturbed molecule |
| `max_translation` | number | `1.5` | Å, largest shift of a perturbed molecule. **(example: `0.1`)** |
| `fraction_perturbed` | number | `0.5` | share of the molecules perturbed per copy |

These settings also shape BACH's pool perturbations from cycle 1 on. Seeding a
blind search with the known structure makes it an informed one.

### `[integrity]`

| key | type | default | meaning |
|---|---|---|---|
| `enabled` | boolean | `true` | reject relaxations that broke or formed covalent bonds |
| `bonds` | `"graph"` or `"stretch"` | `"graph"` | `"graph"`: the relaxed crystal's bonds (1.2 × the sum of covalent radii, periodic) must be exactly the molecule's, once per molecule; a broken bond, a new one or a hydrogen on another atom fails. `"stretch"`: only a molecule bond longer than `max_bond_ratio` × the sum of covalent radii fails (CrYAL ≤ 1.1 and the published runs) |
| `max_bond_ratio` | number | `2.0` | `"stretch"` only: a bond is broken when longer than this × the sum of covalent radii |

`"stretch"` lets through what a machine-learned potential can do to a molecule
without pulling it apart: a ring that opens (its C–C at 2.1–2.9 Å, still below
the 3.0 Å limit) or closes, a hydrogen that moves to another atom. In a
22-system benchmark, 1.1 % of the relaxations that `"stretch"` accepted had
such molecules, with LAMMPS and with nvalchemi alike, and one of them was the
lowest-energy structure of its search. `cryal convert` writes `bonds =
"stretch"`, the check the old format ran.

### `[parallel]`

Relaxes a cycle's candidates on several machines at once (whole candidates;
one relaxation is never split). Results enter the database in candidate order,
so a parallel run records exactly what a serial one would.

| key | type | default | meaning |
|---|---|---|---|
| `enabled` | boolean | `false` | distribute the relaxations |
| `workers` | list of strings | `[]` | one per machine: `"user@host:slots"`, or `"user@host:slots:/path/to/python"` when the interpreter that can import cryal is not `python3`. `"local:N"` names this machine with N slots |
| `local_slots` | integer | `1` | slots on this machine; `0` dispatches everything. Ignored when `workers` names `local` |
| `local_gpus` | list of GPU numbers or UUIDs | `[]` | spread this machine's slots over these GPUs (below); empty: every slot on GPU 0 |
| `remote_dir` | string | `"~/.cryal_work"` | per-run work directory on each worker |
| `python` | string | `"python3"` | default interpreter on the workers |
| `ssh_key` | string | `""` | private key, if not the default one |
| `ssh_timeout` | integer | `30` | seconds to give up connecting |
| `task_timeout` | integer | `0` | seconds for one remote candidate; 0 means the backend's own timeout + 600 s |
| `max_failures` | integer | `3` | drop a machine after this many consecutive transport failures |
| `keep_remote` | boolean | `false` | leave the remote work directory for debugging |
| `fetch_on_failure` | boolean | `true` | copy a failed candidate's files back |
| `fetch_step` | boolean | `false` | copy every candidate's files back |

Every worker needs passwordless `ssh`, CrYAL and its dependencies, and the
engine reachable from a non-interactive session (`~/.bashrc` is not read, so
`backend.lammps.command` may need an absolute path). Each worker is checked
before the run; one that fails is dropped with the reason. The `ase` backend
can use only one local slot.

**Several GPUs in one machine.** Without `local_gpus`, every local slot's
relaxation runs on GPU 0. With it, the local slots take the listed GPUs in
turn and keep them: with `local_slots = 4` and `local_gpus = [0, 1]`, slots 1
and 3 run on GPU 0 and slots 2 and 4 on GPU 1 — two relaxations per GPU.
`local_slots` stays the total; when it is not a multiple of the number of GPUs
some GPUs get one relaxation more, and the run says so. Each value is passed
as `CUDA_VISIBLE_DEVICES` to the engine's process, so it is a number as
`nvidia-smi` counts the GPUs, or a GPU UUID. If `CUDA_VISIBLE_DEVICES` is
already set where `cryal` runs (some containers do this), each slot's value
replaces it, so the numbers still count the machine's GPUs, not the ones that
environment sees; the run warns about it. The run log lists which slot runs on
which GPU.

It needs an engine that starts every relaxation as a process of its own:
`lammps_mace`, `mlip_worker`, or a `[[level]]` chain whose levels all are. The in-process
engines (`ase`, `uma`) and `nvalchemi` are refused. Remote workers are not
affected; for a remote machine with several GPUs, declare each GPU as a worker
of its own whose interpreter sets `CUDA_VISIBLE_DEVICES`.

---

## 7. What a run writes

Everything goes to `general.output_dir`:

| path | contents |
|---|---|
| `cryal.log` | the run's log: configuration summary, every candidate, per-cycle summaries |
| `database.json` | one record per relaxed structure (below); saved after every evaluation (a parallel batch: at its end) |
| `steps/batch_*/` | `nvalchemi` and `mlip_worker` (serial runs): each batch's task, result and worker log |
| `mlip_identity.json` | `mlip_worker`: what model ran, per level, which every later record and a resume are checked against |
| `steps/*/frames.extxyz` | `mlip_worker` with `frames_every`: labelled frames for fine-tuning (`cryal export-training`) |
| `cycle_in_progress.json` | while a cycle runs: its candidates, written before any is evaluated, and each one's outcome as it arrives. Removed when the cycle ends |
| `cycles.json` | every finished cycle, with how many candidates it planned and kept |
| `structures/` | the relaxed structure of every record, as CIF |
| `steps/` | each candidate's working directory (backend input and output); with `[[level]]`, one subdirectory per level, `level<k>_<name>/` |
| `levels.json` | with `[[level]]`: the levels the run used, which a resume is checked against |
| `cycleNNN_report.json` | per cycle: best structure, energy, density and β statistics |
| `cycleNNN_suggestions.json` | BACH: the GP's suggestions for that cycle |
| `pool_cycleNNN/` | BACH: the pool structures of that cycle |
| `final_report.json` | totals, the 10 best, the configuration, `source_stats` per source of candidates |

Every record has `id`, `cycle`, `source`, `space_group`, `energy` (eV per
cell), `density`, `volume`, `a`, `b`, `c`, `alpha`, `beta`, `gamma`, `cif_path`,
`n_chpi` and `space_group_relaxed`; with `[[level]]`, also `level_energies`
(every level's energy, in order; `energy` is the last); with `mlip_worker`, `mlip`
(a short id of the model that relaxed it, per level; the full identity is in
`mlip_identity.json`).

`space_group` is the group the candidate was **generated** in (`null` for
seeds, perturbations and the other searches' candidates).
`space_group_relaxed` is the group spglib finds in the **relaxed** structure,
at three tolerances: `{"0.01": n, "0.1": n, "0.2": n}` (Å; `null` where spglib
finds none). The two often differ: relaxation lowers or raises the symmetry,
and with a fixed Z a group that forces molecules onto special positions is
seldom kept. Start from the 0.1 Å reading, and look at the other two before
trusting it: an annealed structure keeps a residue of its generation group
that a loose tolerance can mistake for that group, and a tight one misses
symmetry the relaxation left only approximately exact. Only `space_group`
steers the search; `space_group_relaxed` is a description of the result. The
final summary in the log shows both, as `generated→relaxed` at 0.1 Å. Databases
written before this field existed lack it, and are read as before.

Records made by the other searches add:

| key | written by | meaning |
|---|---|---|
| `parents` | GA, BACH + GA, basin hopping, PSO, CMA-ES | ids of the records the candidate was made from |
| `walker`, `accepted` | basin hopping | the walker, and whether it moved there |
| `particle`, `velocity` | PSO | the particle, and the velocity that moved it there |
| `cma` | CMA-ES | the instance, and the sample vector drawn |

`source` says what made a candidate: `random_sgN`, `biased_sgN…`,
`perturb_…`, `seed_…`, `ga_crossover`, `ga_strain`, `ga_rotation`,
`ga_translation`, `ga_immigrant_sgN`, `hop_<move>`, `pso`, `cmaes`.

---

## 8. Resuming, reproducibility, and common errors

**Resuming.** `python run_cryal.py --resume` (or `resume = true`) continues an
interrupted run from `output_dir` without recomputing anything: the stopping
rule's state is rebuilt, and every search rebuilds its own state from the
database — the GA's population, the basin-hopping walkers, the swarm, CMA-ES's
distribution. The cycle the run was interrupted in, cycle 0 included, is
completed first: its candidates were written to `cycle_in_progress.json`
before any was evaluated, with each outcome as it arrived, so the resumed run
evaluates the ones left — not new ones — and the cycle ends as it would have
without the interruption. This holds for every algorithm and for parallel
evaluation, where the relaxations that finished are kept although the batch
was not yet in the database. Keep the input file, the backend and the
potential the same when resuming.

A run made before `cycles.json` existed has no record of which cycles
finished: its last cycle is taken as finished, as it always was, and the log
says so.

**Reproducibility.** `random_seed` fixes CrYAL's own random draws (space groups,
volumes, cells, the searches' choices), but PyXtal places the molecules with a
generator seeded from the operating system. So two runs with the same seed are
**not** replicas, even on the same machine and versions: they are independent
trajectories. Do not report a run as reproducible from its seed; compare
algorithms over several runs each.

**Common errors.**

| message (abridged) | cause | fix |
|---|---|---|
| `unknown key in [x]; did you mean 'y'?` | a misspelt key | use the suggested name |
| `'k' belongs in [t]` | a key in the wrong table | move it |
| `expected an integer, got 7.5` | wrong type | integers have no decimal point; strings need quotes |
| `general.molecule not found` | the XYZ path | relative paths are relative to where the run is started |
| `nothing sampled from SG N with Z = 4` (warning) | the group's Wyckoff positions do not fit Z | drop the group or change Z |
| `ga_fraction: ... algorithm = "bach"` | `ga_fraction` with another algorithm | set it to 0 |
| `ga.operators gives no weight to crossover, ...` | BACH + GA with only immigrants | give a breeding operator a weight |
| `batch = "believer" applies to ... "ei" or "ucb"` | believer with Thompson sampling | leave `gp.batch` out |
| `backend.uma.task ...` | UMA without a task | set `task = "omc"` for molecular crystals |
| `AttributeError: 'MLIAPDataPy' object has no attribute 'forward_exchange'` | LAMMPS without Kokkos | use the Kokkos command (see INSTALL.md) |
| every candidate `FAILED (unrealistic energy ...)` | `energy_sanity_max` set for another potential's zero | adjust it, or `false` |
| many `FAILED (... max_steps ...)` | relaxation budget too small for this engine | raise `relaxation.max_steps` |
