# Copyright 2026 Raúl Rodolfo Flores Mena
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
config.py — cryal.toml loader and configuration container.

The input is TOML: [tables] group the settings, values carry their own
types, and the file is read with the standard library's tomllib. Every
key is checked against the schema below, so a misspelt key or a value of
the wrong type stops the load with the path of the offending entry,
instead of leaving a default silently in its place. Files in the format
CrYAL used before (% SECTION headers) are turned into cryal.toml by
`cryal convert`; see legacy.py.

Provides a Config dataclass with typed fields and sensible defaults.
"""

import copy
import dataclasses
import difflib
import os
import tomllib
import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


# ---------------------------------------------------------------------------
# Config dataclass
# ---------------------------------------------------------------------------

@dataclass
class Config:
    # --- GENERAL ---
    molecule_file:       str   = "molecule.xyz"
    Z:                   int   = 4
    random_seed:         int   = 42
    output_dir:          str   = "AL_results"
    log_level:           str   = "INFO"
    resume:              bool  = False   # continue from an existing output_dir
    # The search that proposes candidates. "bach" is the GP + Expected
    # Improvement loop of the article and the default, so every input written
    # before alternatives existed keeps its meaning; "ga" is the genetic
    # algorithm in cryal/genetic.py.
    algorithm:           str   = "bach"

    # --- ENERGY BACKEND ---
    # Which engine relaxes a candidate and returns its energy. The default is
    # the LAMMPS/MACE-OFF path used for the published run, so an input file
    # written before backends existed keeps its exact meaning.
    energy_backend:      str   = "lammps_mace"
    # Total energies above this (eV, whole cell) are treated as a failed
    # relaxation. Only meaningful against a given potential's zero of energy;
    # false in the input switches the check off.
    energy_sanity_max:   Optional[float] = -100.0

    # --- BACKEND: lammps_mace ---
    lammps_input:        str   = "in_v3.lammps"
    lammps_command:      str   = "lmp"
    spec_order:          List[str] = field(default_factory=lambda: ["C", "H", "O", "N"])

    # --- BACKEND: ase ---
    # Dotted path to a calculator class or factory, called once with
    # ase_calculator_kwargs and reused for the whole run.
    ase_calculator:      str   = ""
    ase_calculator_kwargs: Dict[str, Any] = field(default_factory=dict)
    ase_optimizer:       str   = "LBFGS"
    ase_fmax:            float = 0.05     # eV/Å
    # The cell has a criterion of its own, in GPa (0: none): fmax alone accepts
    # cells far from relaxed. The factor divides the force ASE's cell filter
    # makes of the stress: smaller moves the cell more; 0 is ASE's default, the
    # number of atoms. See backends/_mlip_worker.minimize.
    ase_max_stress:      float = 0.05
    ase_cell_factor:     float = 30.0
    ase_max_steps:       int   = 1000
    ase_relax_cell:      bool  = True

    # --- BACKEND: uma ---
    # UMA carries a task, and each head has its own zero of energy. There is
    # deliberately no default for it: see cryal/backends/uma.py.
    uma_model:           str  = "uma-s-1p1"
    uma_task:            str  = ""
    uma_device:          str  = "cuda"
    uma_inference_settings: str = "single_point"

    # --- BACKEND: nvalchemi ---
    # NVIDIA ALCHEMI Toolkit, run by a worker process in its own environment
    # (cryal/backends/nvalchemi.py). The defaults are the protocol validated
    # against LAMMPS: two triclinic NPT stages, then L-BFGS with the cell.
    nva_python:          str   = ""          # interpreter of the nvalchemi venv
    nva_model:           str   = ""          # MACE .model file
    nva_device:          str   = "cuda"
    nva_dtype:           str   = "float32"
    nva_cueq:            bool  = True
    nva_batch_size:      int   = 32          # structures relaxed together
    nva_timestep:        float = 0.4         # fs
    nva_thermostat_time: float = 40.0        # fs
    nva_barostat_time:   float = 400.0       # fs
    nva_pressure_coupling: str = "triclinic"
    nva_stages:          List[Dict[str, float]] = field(default_factory=lambda: [
        {"temperature": 20.0, "pressure": 3000.0, "steps": 6000},
        {"temperature": 10.0, "pressure": 1.0, "steps": 6000}])
    nva_fmax:            float = 1e-3        # eV/Å, L-BFGS criterion
    nva_max_steps:       int   = 10000       # L-BFGS steps
    nva_timeout:         int   = 0           # s per batch; 0 = no limit

    # --- BACKEND: mlip_worker ---
    # A machine-learned potential in an environment of its own, run by a worker
    # process (cryal/backends/mlip_worker.py). A preset builds the calculator
    # of one family. Dispersion has no default on purpose: "none" or "d3bj".
    mlw_python:          str   = ""          # interpreter of the potential's venv
    mlw_preset:          str   = ""          # ase, mace (see mlip_worker.PRESETS)
    mlw_model:           str   = ""          # weights file
    mlw_head:            str   = ""          # head/task of a multi-head model
    mlw_dispersion:      str   = ""          # "none" or "d3bj" — mandatory
    mlw_dispersion_xc:   str   = ""          # functional for d3bj (e.g. "pbe")
    mlw_device:          str   = "cuda"
    mlw_dtype:           str   = "float64"
    mlw_kwargs:          Dict[str, Any] = field(default_factory=dict)
    mlw_batch_size:      int   = 16          # structures per worker process (serial runs)
    mlw_stages:          List[Dict[str, Any]] = field(default_factory=lambda: [
        {"type": "minimize"}])
    mlw_frames_every:    int   = 0           # save every n-th step as training data; 0 = off
    mlw_timeout:         int   = 0           # s per worker process; 0 = no limit

    # --- BACKEND: oracle ---
    # Scores a structure by its fingerprint distance to a reference, to test
    # searches without an energy model (cryal/backends/oracle.py).
    oracle_reference:    str   = ""
    oracle_scale:        float = 1.0         # eV per unit of distance (0..1)

    # --- RELAXATION LEVELS ---
    # [[level]] tables, in the order written: each a whole backend
    # configuration, {"name": str, "set": {Config field: value}} with every
    # backend field (see level_config). Empty: one backend, from [backend].
    levels:              List[Dict[str, Any]] = field(default_factory=list)

    # --- ACTIVE LEARNING ---
    num_cycles:          int   = 10
    initial_structures:  int   = 100
    # Cycle 0 design. "random": the generator's draws as they come. "maximin":
    # generate initial_pool_factor times as many and keep, within each space
    # group (in proportion to its draws), a greedy maximin subset in the GP's
    # standardised features -- spread out instead of clumped. Off by default.
    initial_design:      str   = "random"
    initial_pool_factor: float = 3.0
    structures_per_cycle:int   = 50
    pool_size:           int   = 20
    max_no_improve_cycles:int  = 3
    # eV per cell: a cycle whose best energy differs from the previous one's
    # by less than this counts as no improvement. 1e-4 is the published rule.
    improvement_threshold:float = 1e-4
    # Stop also when the low-energy landscape is estimated complete
    # (cryal/completeness.py): the share of distinct structures seen (chao1)
    # or the chance the next one is known (good_turing), counted within
    # completeness_window kJ/mol per molecule of the best. 0: off; the
    # estimate is logged every cycle either way.
    stop_completeness:   float = 0.0
    completeness_estimator: str = "chao1"
    completeness_window: float = 10.0
    # BACH + GA: the share of each cycle's random (unbiased) structures that
    # is bred instead by the genetic operators of [ga], from the best
    # structures found so far. 0 is BACH as published.
    ga_fraction:         float = 0.0

    # --- SPACE GROUPS ---
    space_groups:        List[int]   = field(default_factory=lambda: [14,2,19,15,4,9,33,61])
    sg_weights:          List[float] = field(default_factory=lambda: [36,24,11,7,6,4,2,2])

    # --- VOLUME ---
    target_volume_min:   Optional[float] = None   # None → auto from density range
    target_volume_max:   Optional[float] = None
    density_min:         float = 0.8
    density_max:         float = 1.6
    volume_expansion_factors: List[float] = field(
        default_factory=lambda: [1.0, 1.05, 1.10, 1.15, 1.20, 1.35, 1.50])

    # --- CELL ---
    min_cell_axis:       float = 9.0

    # --- BETA MONOCLINIC ---
    beta_min:            float = 90.0
    beta_max:            float = 150.0
    beta_distribution:   str   = "uniform"   # 'uniform' or 'triangular'
    beta_mode:           Optional[float] = None  # only for triangular

    # --- MOLECULAR ORIENTATION ---
    # "pyxtal" leaves the orientations to PyXtal, which does not sample them
    # uniformly and favours the orientation the molecule has in the input file.
    # "uniform" turns the molecule by a uniformly random (Haar) rotation before
    # every PyXtal call, which makes the orientations uniform and independent
    # of the file. "pyxtal" was the only behaviour until 1.2 (and the article's).
    orientation_sampling: str = "uniform"

    # --- GP ---
    # [gp] enabled = false runs the identical workflow with the surrogate
    # switched off: candidates are generated at random instead of half-biased
    # by Expected Improvement. It is the ablation control for the Bayesian guidance --
    # same generator, same potential, same relaxation protocol, same stopping
    # rule -- and isolates the contribution of the GP from that of the
    # structure generator.
    #
    # This is NOT a pure random search: the pool of perturbed incumbents is
    # independent of the GP and stays active, so the local refinement of the
    # best structures found so far still happens. What is removed is only the
    # Expected-Improvement bias on where new candidates are generated.
    use_gp:              bool  = True
    # [gp] anisotropy: append longest/shortest cell axis to the GP features and
    # make the GP-biased half of each batch reproduce the suggested
    # anisotropy. Off by default, so every input written before the key
    # existed keeps meaning the 7-feature surrogate it was run with.
    gp_anisotropy:       bool  = False
    gp_kernel:           str   = "matern25"
    gp_n_restarts:       int   = 5
    ei_xi:               float = 0.01
    num_ei_candidates:   int   = 50000
    num_ei_suggestions:  int   = 20
    # Variants of the Bayesian optimization (cryal/gp_model.py). The defaults
    # are the published method: Expected Improvement, and a batch of its best
    # candidates kept apart by a fixed distance.
    gp_acquisition:      str   = "ei"      # "ei", "ucb" or "thompson"
    ucb_kappa:           float = 2.0       # "ucb": exploration weight on sigma
    gp_batch:            str   = "diverse" # "diverse" or "believer" (ei, ucb)
    gp_pool:             int   = 2000      # candidates "thompson"/"believer" work on

    # --- GENETIC ALGORITHM (algorithm = "ga") ---
    # Read only by cryal/genetic.py. The budget is not here: a GA run spends
    # [active_learning] cycles / initial_structures / structures_per_cycle /
    # max_no_improve_cycles exactly as BACH does, so the two searches run from
    # one file evaluate the same number of candidates.
    ga_population_size:  int   = 20      # distinct structures eligible as parents
    ga_tournament_size:  int   = 3
    ga_operators:        Dict[str, float] = field(default_factory=lambda: dict(
        crossover=0.5, strain=0.1, rotation=0.1, translation=0.1, immigrant=0.2))
    ga_strain_sigma:     float = 0.10    # std of each strain-tensor component
    ga_max_rotation:     float = 45.0    # degrees
    ga_max_translation:  float = 1.0     # Å
    ga_fraction_mutated: float = 0.5     # of the molecules, in rotation/translation
    # How parents are chosen. "energy": the tournament takes the lowest energy.
    # "niches": GAtor's fitness sharing (Curtis, Rose and Marom, Faraday
    # Discuss. 2018): the population is clustered, and a structure's fitness
    # is divided by the size of its cluster, so a packing found many times
    # breeds less. ga_niche_by: cluster by fingerprint (affinity propagation,
    # as GAtor) or by relaxed space group (ParetoCSP2's group diversity).
    ga_selection:        str   = "energy"
    ga_niche_by:         str   = "fingerprint"
    # Operators that keep the parent's space group (cryal/ga_symmetry.py):
    # for parents with Z' = 1 in a general position; the others keep the P1
    # operators.
    ga_keep_symmetry:    bool  = False

    # --- DUPLICATES ---
    # When two relaxed structures are the same minimum: energies per molecule
    # within dup_energy, and fingerprints within dup_fingerprint (cosine
    # distance, cryal/fingerprint.py) -- or, with dup_fingerprint = 0,
    # densities within dup_density. Used wherever a search needs distinct
    # structures: the GA's population, BACH + GA's, basin hopping's start.
    dup_energy:          float = 0.002   # eV per molecule
    dup_density:         float = 0.005   # g/cm³, only when dup_fingerprint = 0
    dup_fingerprint:     float = 0.02

    # --- BASIN HOPPING (algorithm = "basin_hopping") ---
    # Read only by cryal/basin_hopping.py; the budget is [active_learning]'s.
    bh_walkers:          int   = 10      # independent chains, from cycle 0's best
    bh_temperature:      float = 0.01    # kT, eV per molecule; 0 = downhill only
    bh_moves:            Dict[str, float] = field(default_factory=lambda: dict(
        strain=1.0, rotation=1.0, translation=1.0))
    bh_strain_sigma:     float = 0.10
    bh_max_rotation:     float = 45.0    # degrees
    bh_max_translation:  float = 1.0     # Å
    bh_fraction_mutated: float = 0.5
    # QR-BH (Yang and Day, J. Chem. Theory Comput. 2021, 17, 1988): moves on
    # the independent molecule that keep the space group (as ga.keep_symmetry);
    # cutting a trajectory that reaches a minimum an older one already visited;
    # and restarting every trajectory after trajectory_length cycles (0: never).
    # A cut or finished walker restarts from fresh structures of the generator.
    bh_keep_symmetry:    bool  = False
    bh_prune:            bool  = False
    bh_trajectory_length: int  = 0

    # --- PARTICLE SWARM (algorithm = "pso") ---
    # Read only by cryal/pso.py; the budget is [active_learning]'s.
    pso_random_fraction: float = 0.4     # of each cycle: fresh random structures
    pso_inertia:         List[float] = field(default_factory=lambda: [0.9, 0.4])
    pso_c1:              float = 2.0     # pull toward the particle's own best
    pso_c2:              float = 2.0     # pull toward the swarm's best
    pso_max_strain:      float = 0.10    # per cycle, Frobenius norm of the strain
    pso_max_shift:       float = 1.0     # Å per cycle, per molecular centre
    pso_max_turn:        float = 30.0    # degrees per cycle, per molecule

    # --- CMA-ES (algorithm = "cmaes") ---
    # Read only by cryal/cmaes.py; lambda is structures_per_cycle.
    cma_sigma:           float = 1.0     # initial step size, in the scaled units below
    cma_strain_scale:    float = 0.05    # one unit of the cell's coordinates: 5 % strain
    cma_shift_scale:     float = 0.5     # one unit of a centre: 0.5 Å
    cma_turn_scale:      float = 10.0    # one unit of an orientation: 10 degrees
    cma_restart_sigma:   float = 0.05    # restart when the distribution has shrunk below this
    cma_stall:           int   = 5       # or when the best has not improved for this many

    # --- CHPI OPTIMIZER ---
    # Off: the article's search ran without it, and an ablation found it does
    # not improve the search. `cryal convert` writes `enabled = true` for an
    # old input that left it out, since the old loader turned it on.
    use_chpi_optimizer:  bool  = False
    d_min:               float = 2.6
    d_max:               float = 3.5
    d_target:            float = 3.0
    d_search:            float = 5.0
    angle_ch_centroid_min: float = 110.0
    angle_from_normal_max: float = 55.0
    max_chpi_iter:       int   = 1000
    max_no_improve:      int   = 50

    # --- CONTACTS ---
    min_hh_distance:     float = 1.8
    min_heavy_distance:  float = 2.5
    min_hx_distance:     float = 1.8

    # --- SEEDS ---
    use_seeds_folder:    bool  = True
    seeds_folder:        str   = "Seeds"
    num_perturbations_per_seed: int = 30
    max_rot_perturb:     float = 30.0
    max_trans_perturb:   float = 1.5
    frac_mols_perturb:   float = 0.5

    # --- INTEGRITY ---
    check_molecular_integrity: bool  = True
    integrity_max_bond_ratio:  float = 2.0      # "stretch" mode only
    # "graph": the crystal's bonds must be exactly the molecule's (the default
    # since 1.2). "stretch": only broken reference bonds count — CrYAL ≤ 1.1 and
    # the published runs. See backends.base.integrity_problem.
    integrity_bonds:           str   = "graph"

    # --- PARALLEL EVALUATION ---
    # Candidates within a cycle are independent, so they can be relaxed on
    # several machines at once. See cryal/parallel.py for what is and is not
    # distributed. Off by default: a run that says nothing about this keeps
    # the exact serial behaviour it had before the feature existed.
    use_parallel:         bool = False
    # One entry per machine: user@host:slots, optionally :interpreter.
    parallel_workers:     List[str] = field(default_factory=list)
    # Slots on the server itself. Ignored when the list above names
    # `local` explicitly, which is the more specific statement.
    parallel_local_slots: int  = 1
    # GPUs the local slots are spread over, in turn (slot 1 on the first, slot
    # 2 on the second, ...), as CUDA_VISIBLE_DEVICES values: numbers as
    # nvidia-smi counts them, or UUIDs. Empty: no choice, every slot on the
    # device the engine picks (GPU 0).
    parallel_local_gpus:  List[str] = field(default_factory=list)
    parallel_remote_dir:  str  = "~/.cryal_work"
    # The interpreter that can `import cryal` on a worker — on a machine set
    # up for MACE this is usually a virtual environment, not the PATH python3.
    parallel_python:      str  = "python3"
    parallel_ssh_key:     str  = ""
    parallel_ssh_timeout: int  = 30    # seconds to give up on connecting
    # Outer bound on one remote candidate. 0 derives it from the backend's own
    # per-structure timeout, which is what actually stops a runaway relaxation.
    parallel_task_timeout: int = 0
    # Consecutive transport failures before a machine is dropped from the run.
    parallel_max_failures: int = 3
    parallel_keep_remote:  bool = False  # leave the remote work dir in place
    parallel_fetch_on_failure: bool = True   # bring a failed task's files back
    parallel_fetch_step:   bool = False      # bring every task's files back

    # --- Derived (computed after load) ---
    # Why the backend refused this machine, when the run is dispatching every
    # candidate elsewhere and so is allowed not to care. Empty otherwise.
    _local_backend_error: str = ""
    mol_weight:          float = 0.0   # computed from molecule.xyz
    _volume_min_computed: float = 0.0
    _volume_max_computed: float = 0.0

    def volume_min(self) -> float:
        return self.target_volume_min if self.target_volume_min else self._volume_min_computed

    def volume_max(self) -> float:
        return self.target_volume_max if self.target_volume_max else self._volume_max_computed



# ---------------------------------------------------------------------------
# Schema: where each value lives in cryal.toml, and what type it must have
# ---------------------------------------------------------------------------

def _fail(path, value, what):
    raise ValueError(f"{path}: expected {what}, got {value!r}")


def _str(path, v):
    return v if isinstance(v, str) else _fail(path, v, "a string")


def _int(path, v):
    ok = isinstance(v, int) and not isinstance(v, bool)
    return v if ok else _fail(path, v, "an integer")


def _float(path, v):
    ok = isinstance(v, (int, float)) and not isinstance(v, bool)
    return float(v) if ok else _fail(path, v, "a number")


def _bool(path, v):
    return v if isinstance(v, bool) else _fail(path, v, "true or false")


def _list_of(item, what):
    def conv(path, v):
        if not isinstance(v, list):
            _fail(path, v, f"a list of {what}")
        return [item(f"{path}[{i}]", x) for i, x in enumerate(v)]
    return conv


def _gpus(path, v):
    """[parallel] local_gpus: GPU numbers or UUIDs, each once."""
    if not isinstance(v, list) or not v:
        _fail(path, v, "a list of GPUs, e.g. [0, 1] or [\"GPU-…\"]")
    out = []
    for i, x in enumerate(v):
        if isinstance(x, bool) or not isinstance(x, (int, str)) or \
                (isinstance(x, int) and x < 0) or (isinstance(x, str) and not x.strip()):
            _fail(f"{path}[{i}]", x, "a GPU number (0, 1, ...) or a GPU UUID")
        out.append(str(x).strip())
    if len(set(out)) != len(out):
        raise ValueError(f"{path}: each GPU once; to put more relaxations on a GPU, "
                         "raise parallel.local_slots")
    return out


def _table(path, v):
    return dict(v) if isinstance(v, dict) else _fail(path, v, "a table { name = value, ... }")


def _choice(*options):
    def conv(path, v):
        if v not in options:
            _fail(path, v, " or ".join(repr(o) for o in options))
        return v
    return conv


_LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR")


def _log_level(path, v):
    if not (isinstance(v, str) and v.upper() in _LOG_LEVELS):
        _fail(path, v, " or ".join(repr(l) for l in _LOG_LEVELS))
    return v.upper()


def _range(path, v):
    """[low, high] -> (low, high), low <= high."""
    if not (isinstance(v, list) and len(v) == 2):
        _fail(path, v, "[low, high]")
    lo, hi = _float(f"{path}[0]", v[0]), _float(f"{path}[1]", v[1])
    if lo > hi:
        raise ValueError(f"{path}: low {lo} is above high {hi}")
    return lo, hi


def _optfloat(path, v):
    """A number, or false to switch the check off (TOML has no null)."""
    if v is False:
        return None
    if v is True:
        _fail(path, v, "a number, or false to switch the check off")
    return _float(path, v)


def _sg_weights(path, v):
    """{ 14 = 36, 2 = 24, ... } -> ([14, 2, ...], [36.0, 24.0, ...]), in file order."""
    if not isinstance(v, dict) or not v:
        _fail(path, v, "a table { group = weight, ... } with at least one group")
    groups, weights = [], []
    for k, w in v.items():
        if not (k.isdigit() and 1 <= int(k) <= 230):
            raise ValueError(f"{path}: {k!r} is not a space group: valid numbers are 1-230")
        w = _float(f"{path}.{k}", w)
        if w <= 0:
            raise ValueError(f"{path}.{k}: weight must be positive, got {w}")
        groups.append(int(k))
        weights.append(w)
    return groups, weights


def _positive_int(path, v):
    v = _int(path, v)
    if v < 1:
        raise ValueError(f"{path}: must be at least 1, got {v}")
    return v


def _stages(path, v):
    """[backend.nvalchemi] stages: a list of {temperature, pressure, steps}."""
    if not isinstance(v, list):
        _fail(path, v, "a list of tables { temperature = K, pressure = bar, steps = n }")
    out = []
    for i, st in enumerate(v):
        here = f"{path}[{i}]"
        if not isinstance(st, dict):
            _fail(here, st, "a table { temperature = K, pressure = bar, steps = n }")
        extra = sorted(set(st) - {"temperature", "pressure", "steps"})
        missing = sorted({"temperature", "pressure", "steps"} - set(st))
        if extra or missing:
            raise ValueError(f"{here}: needs exactly temperature, pressure and steps"
                             + (f"; unknown: {', '.join(extra)}" if extra else "")
                             + (f"; missing: {', '.join(missing)}" if missing else ""))
        t = _float(f"{here}.temperature", st["temperature"])
        if t <= 0:
            raise ValueError(f"{here}.temperature: must be positive, got {t}")
        n = _int(f"{here}.steps", st["steps"])
        if n < 0:
            raise ValueError(f"{here}.steps: must not be negative, got {n}")
        out.append({"temperature": t,
                    "pressure": _float(f"{here}.pressure", st["pressure"]),
                    "steps": n})
    return out


_MLW_NPT = {"temperature", "pressure", "steps", "timestep", "taut", "taup",
            "compressibility"}


def _mlw_stages(path, v):
    """[backend.mlip_worker] stages: { type = "minimize" } or { type = "npt", ... }."""
    if not isinstance(v, list) or not v:
        _fail(path, v, "a list of tables, e.g. [{ type = \"minimize\" }]")
    out = []
    for i, st in enumerate(v):
        here = f"{path}[{i}]"
        if not isinstance(st, dict) or "type" not in st:
            _fail(here, st, "a table with type = \"minimize\" or \"npt\"")
        kind = st["type"]
        if kind == "minimize":
            extra = sorted(set(st) - {"type"})
            if extra:
                raise ValueError(f"{here}: a minimize stage takes no other key (its "
                                 f"settings are [relaxation]'s); unknown: {', '.join(extra)}")
            out.append({"type": "minimize"})
        elif kind == "npt":
            extra = sorted(set(st) - _MLW_NPT - {"type"})
            missing = sorted({"temperature", "pressure", "steps"} - set(st))
            if extra or missing:
                raise ValueError(f"{here}: an npt stage needs temperature, pressure and "
                                 "steps, and may give timestep, taut, taup, compressibility"
                                 + (f"; unknown: {', '.join(extra)}" if extra else "")
                                 + (f"; missing: {', '.join(missing)}" if missing else ""))
            d = {"type": "npt", "steps": _positive_int(f"{here}.steps", st["steps"]),
                 "pressure": _float(f"{here}.pressure", st["pressure"])}
            for k in ("temperature", "timestep", "taut", "taup", "compressibility"):
                if k in st:
                    d[k] = _positive(f"{here}.{k}", st[k])
            out.append(d)
        else:
            _fail(f"{here}.type", kind, "\"minimize\" or \"npt\"")
    return out


def _positive_int_or_zero(path, v):
    v = _int(path, v)
    if v < 0:
        raise ValueError(f"{path}: must not be negative, got {v}")
    return v


def _positive(path, v):
    v = _float(path, v)
    if v <= 0:
        raise ValueError(f"{path}: must be positive, got {v}")
    return v


def _at_least_one(path, v):
    v = _float(path, v)
    if v < 1.0:
        raise ValueError(f"{path}: must be at least 1, got {v}")
    return v


def _nonneg(path, v):
    v = _float(path, v)
    if v < 0:
        raise ValueError(f"{path}: must not be negative, got {v}")
    return v


def _unit(path, v):
    v = _float(path, v)
    if not 0.0 <= v <= 1.0:
        raise ValueError(f"{path}: must be in [0, 1], got {v}")
    return v


def _fraction(path, v):
    v = _float(path, v)
    if not 0.0 < v <= 1.0:
        raise ValueError(f"{path}: must be in (0, 1], got {v}")
    return v


#: general.algorithm: BACH (active_learning.py), and the searches of search.py.
ALGORITHMS = ("bach", "ga", "random", "basin_hopping", "pso", "cmaes")

#: The variation operators of cryal/genetic.py, in the order it reports them.
GA_OPERATORS = ("crossover", "strain", "rotation", "translation", "immigrant")
#: The ones that breed from parents, which is all the BACH + GA hybrid uses.
GA_BREEDING = GA_OPERATORS[:4]


def _weights(names, what):
    """{ name = weight, ... } over `names` -> a weight for every one; one left out is 0."""
    def conv(path, v):
        if not isinstance(v, dict) or not v:
            _fail(path, v, f"a table {{ {what} = weight, ... }}")
        out = dict.fromkeys(names, 0.0)
        for k, w in v.items():
            if k not in names:
                close = difflib.get_close_matches(k, names, n=1)
                hint = f"; did you mean '{close[0]}'?" if close else \
                       f"; the {what}s are {', '.join(names)}"
                raise ValueError(f"{path}.{k}: unknown {what}{hint}")
            out[k] = _nonneg(f"{path}.{k}", w)
        if sum(out.values()) <= 0:
            raise ValueError(f"{path}: at least one {what} needs a positive weight")
        return out
    return conv


def _inertia(path, v):
    """[start, end]: the inertia weight, falling linearly over the run."""
    if not (isinstance(v, list) and len(v) == 2):
        _fail(path, v, "[start, end]")
    return [_nonneg(f"{path}[0]", v[0]), _nonneg(f"{path}[1]", v[1])]


#: The moves of cryal/basin_hopping.py: the GA's mutations, from one parent.
BH_MOVES = ("strain", "rotation", "translation")

_ga_operators = _weights(GA_OPERATORS, "operator")
_bh_moves = _weights(BH_MOVES, "move")


_LIST_STR   = _list_of(_str, "strings")
_LIST_FLOAT = _list_of(_float, "numbers")

# section -> key -> (Config field, or a tuple of fields the value fills; converter)
_SCHEMA = {
    "general": {
        "molecule":             ("molecule_file", _str),
        "Z":                    ("Z", _int),
        "random_seed":          ("random_seed", _int),
        "output_dir":           ("output_dir", _str),
        "log_level":            ("log_level", _log_level),
        "resume":               ("resume", _bool),
        "algorithm":            ("algorithm", _choice(*ALGORITHMS)),
    },
    "backend": {
        "engine":               ("energy_backend", _str),
        "energy_sanity_max":    ("energy_sanity_max", _optfloat),
    },
    "backend.lammps": {
        "input":                ("lammps_input", _str),
        "command":              ("lammps_command", _str),
        "species":              ("spec_order", _LIST_STR),
    },
    "backend.ase": {
        "calculator":           ("ase_calculator", _str),
        "calculator_kwargs":    ("ase_calculator_kwargs", _table),
    },
    "backend.uma": {
        "model":                ("uma_model", _str),
        "task":                 ("uma_task", _str),
        "device":               ("uma_device", _str),
        "inference_settings":   ("uma_inference_settings", _str),
    },
    "backend.nvalchemi": {
        "python":               ("nva_python", _str),
        "model":                ("nva_model", _str),
        "device":               ("nva_device", _str),
        "dtype":                ("nva_dtype", _choice("float32", "float64")),
        "cueq":                 ("nva_cueq", _bool),
        "batch_size":           ("nva_batch_size", _positive_int),
        "timestep":             ("nva_timestep", _positive),
        "thermostat_time":      ("nva_thermostat_time", _positive),
        "barostat_time":        ("nva_barostat_time", _positive),
        "pressure_coupling":    ("nva_pressure_coupling",
                                 _choice("triclinic", "anisotropic", "isotropic")),
        "stages":               ("nva_stages", _stages),
        "fmax":                 ("nva_fmax", _positive),
        "max_steps":            ("nva_max_steps", _positive_int),
        "timeout":              ("nva_timeout", _positive_int_or_zero),
    },
    "backend.mlip_worker": {
        "python":               ("mlw_python", _str),
        "preset":               ("mlw_preset", _str),
        "model":                ("mlw_model", _str),
        "head":                 ("mlw_head", _str),
        "dispersion":           ("mlw_dispersion", _choice("none", "d3bj")),
        "dispersion_xc":        ("mlw_dispersion_xc", _str),
        "device":               ("mlw_device", _str),
        "dtype":                ("mlw_dtype", _choice("float64", "float32")),
        "kwargs":               ("mlw_kwargs", _table),
        "batch_size":           ("mlw_batch_size", _positive_int),
        "stages":               ("mlw_stages", _mlw_stages),
        "frames_every":         ("mlw_frames_every", _positive_int_or_zero),
        "timeout":              ("mlw_timeout", _positive_int_or_zero),
    },
    "backend.oracle": {
        "reference":            ("oracle_reference", _str),
        "scale":                ("oracle_scale", _positive),
    },
    # In-process relaxation, shared by the ase and uma engines.
    "relaxation": {
        "optimizer":            ("ase_optimizer", _str),
        "fmax":                 ("ase_fmax", _float),
        "max_stress":           ("ase_max_stress", _nonneg),
        "cell_factor":          ("ase_cell_factor", _nonneg),
        "max_steps":            ("ase_max_steps", _int),
        "relax_cell":           ("ase_relax_cell", _bool),
    },
    "active_learning": {
        "cycles":               ("num_cycles", _int),
        "initial_structures":   ("initial_structures", _int),
        "initial_design":       ("initial_design", _choice("random", "maximin")),
        "initial_pool_factor":  ("initial_pool_factor", _at_least_one),
        "structures_per_cycle": ("structures_per_cycle", _int),
        "pool_size":            ("pool_size", _int),
        "max_no_improve_cycles": ("max_no_improve_cycles", _int),
        "improvement_threshold": ("improvement_threshold", _nonneg),
        "stop_completeness":    ("stop_completeness", _unit),
        "completeness_estimator": ("completeness_estimator", _choice("chao1", "good_turing")),
        "completeness_window":  ("completeness_window", _positive),
        "ga_fraction":          ("ga_fraction", _unit),
    },
    "space_groups": {
        "weights":              (("space_groups", "sg_weights"), _sg_weights),
    },
    "volume": {
        "min":                  ("target_volume_min", _float),
        "max":                  ("target_volume_max", _float),
        "density":              (("density_min", "density_max"), _range),
        "expansion_factors":    ("volume_expansion_factors", _LIST_FLOAT),
    },
    "cell": {
        "min_axis":             ("min_cell_axis", _float),
    },
    "monoclinic_beta": {
        "range":                (("beta_min", "beta_max"), _range),
        "distribution":         ("beta_distribution", _choice("uniform", "triangular")),
        "mode":                 ("beta_mode", _float),
    },
    "orientation": {
        "sampling":             ("orientation_sampling", _choice("pyxtal", "uniform")),
    },
    "gp": {
        "enabled":              ("use_gp", _bool),
        "anisotropy":           ("gp_anisotropy", _bool),
        "kernel":               ("gp_kernel", _choice("matern25", "rbf")),
        "n_restarts":           ("gp_n_restarts", _int),
        "ei_xi":                ("ei_xi", _float),
        "ei_candidates":        ("num_ei_candidates", _int),
        "ei_suggestions":       ("num_ei_suggestions", _int),
        "acquisition":          ("gp_acquisition", _choice("ei", "ucb", "thompson")),
        "ucb_kappa":            ("ucb_kappa", _nonneg),
        "batch":                ("gp_batch", _choice("diverse", "believer")),
        "pool":                 ("gp_pool", _positive_int),
    },
    "ga": {
        "population_size":      ("ga_population_size", _positive_int),
        "tournament_size":      ("ga_tournament_size", _positive_int),
        "operators":            ("ga_operators", _ga_operators),
        "strain_sigma":         ("ga_strain_sigma", _nonneg),
        "max_rotation":         ("ga_max_rotation", _nonneg),
        "max_translation":      ("ga_max_translation", _nonneg),
        "fraction_mutated":     ("ga_fraction_mutated", _fraction),
        "selection":            ("ga_selection", _choice("energy", "niches")),
        "niche_by":             ("ga_niche_by", _choice("fingerprint", "space_group")),
        "keep_symmetry":        ("ga_keep_symmetry", _bool),
    },
    "duplicates": {
        "energy":               ("dup_energy", _nonneg),
        "density":              ("dup_density", _nonneg),
        "fingerprint":          ("dup_fingerprint", _unit),
    },
    "basin_hopping": {
        "walkers":              ("bh_walkers", _positive_int),
        "temperature":          ("bh_temperature", _nonneg),
        "moves":                ("bh_moves", _bh_moves),
        "strain_sigma":         ("bh_strain_sigma", _nonneg),
        "max_rotation":         ("bh_max_rotation", _nonneg),
        "max_translation":      ("bh_max_translation", _nonneg),
        "fraction_mutated":     ("bh_fraction_mutated", _fraction),
        "keep_symmetry":        ("bh_keep_symmetry", _bool),
        "prune":                ("bh_prune", _bool),
        "trajectory_length":    ("bh_trajectory_length", _positive_int_or_zero),
    },
    "pso": {
        "random_fraction":      ("pso_random_fraction", _unit),
        "inertia":              ("pso_inertia", _inertia),
        "c1":                   ("pso_c1", _nonneg),
        "c2":                   ("pso_c2", _nonneg),
        "max_strain":           ("pso_max_strain", _nonneg),
        "max_shift":            ("pso_max_shift", _nonneg),
        "max_turn":             ("pso_max_turn", _nonneg),
    },
    "cmaes": {
        "sigma":                ("cma_sigma", _nonneg),
        "strain_scale":         ("cma_strain_scale", _nonneg),
        "shift_scale":          ("cma_shift_scale", _nonneg),
        "turn_scale":           ("cma_turn_scale", _nonneg),
        "restart_sigma":        ("cma_restart_sigma", _nonneg),
        "stall":                ("cma_stall", _positive_int),
    },
    "chpi": {
        "enabled":              ("use_chpi_optimizer", _bool),
        "d_range":              (("d_min", "d_max"), _range),
        "d_target":             ("d_target", _float),
        "d_search":             ("d_search", _float),
        "angle_ch_centroid_min": ("angle_ch_centroid_min", _float),
        "angle_from_normal_max": ("angle_from_normal_max", _float),
        "max_iter":             ("max_chpi_iter", _int),
        "max_no_improve":       ("max_no_improve", _int),
    },
    "contacts": {
        "min_hh":               ("min_hh_distance", _float),
        "min_heavy":            ("min_heavy_distance", _float),
        "min_hx":               ("min_hx_distance", _float),
    },
    "seeds": {
        "enabled":              ("use_seeds_folder", _bool),
        "folder":               ("seeds_folder", _str),
        "perturbations_per_seed": ("num_perturbations_per_seed", _int),
        "max_rotation":         ("max_rot_perturb", _float),
        "max_translation":      ("max_trans_perturb", _float),
        "fraction_perturbed":   ("frac_mols_perturb", _float),
    },
    "integrity": {
        "enabled":              ("check_molecular_integrity", _bool),
        "max_bond_ratio":       ("integrity_max_bond_ratio", _float),
        "bonds":                ("integrity_bonds", _choice("graph", "stretch")),
    },
    "parallel": {
        "enabled":              ("use_parallel", _bool),
        "workers":              ("parallel_workers", _LIST_STR),
        "local_slots":          ("parallel_local_slots", _int),
        "local_gpus":           ("parallel_local_gpus", _gpus),
        "remote_dir":           ("parallel_remote_dir", _str),
        "python":               ("parallel_python", _str),
        "ssh_key":              ("parallel_ssh_key", _str),
        "ssh_timeout":          ("parallel_ssh_timeout", _int),
        "task_timeout":         ("parallel_task_timeout", _int),
        "max_failures":         ("parallel_max_failures", _int),
        "keep_remote":          ("parallel_keep_remote", _bool),
        "fetch_on_failure":     ("parallel_fetch_on_failure", _bool),
        "fetch_step":           ("parallel_fetch_step", _bool),
    },
}


def _unknown(path: str, section: Optional[str], is_table: bool) -> ValueError:
    """An unknown key or table, with the nearest real one when there is one."""
    name = path.rsplit(".", 1)[-1]
    if is_table:
        what = "table"
        homes = [s for s in _SCHEMA if s.rsplit(".", 1)[-1] == name]
        known = [s.rsplit(".", 1)[-1] for s in _SCHEMA]
    else:
        what = f"key in [{section}]" if section else "key outside any table"
        homes = [s for s, keys in _SCHEMA.items() if name in keys and s != section]
        known = list(_SCHEMA.get(section, {}))
    if homes:
        hint = f"; '{name}' belongs in " + " or ".join(f"[{s}]" for s in homes)
    else:
        close = difflib.get_close_matches(name, known, n=1)
        hint = f"; did you mean '{close[0]}'?" if close else ""
    return ValueError(f"{path}: unknown {what}{hint}")


def _apply(doc: dict, cfg: Config, prefix: str = "") -> None:
    """Walk the parsed document, typing every value into cfg."""
    section = prefix.rstrip(".") or None
    keys = _SCHEMA.get(section, {})
    for name, value in doc.items():
        path = prefix + name
        if isinstance(value, dict) and path in _SCHEMA:
            _apply(value, cfg, path + ".")
        elif name in keys:
            fields, conv = keys[name]
            converted = conv(path, value)
            if isinstance(fields, tuple):
                for f, v in zip(fields, converted):
                    setattr(cfg, f, v)
            else:
                setattr(cfg, fields, converted)
        elif isinstance(value, dict) and any(s.startswith(path + ".") for s in _SCHEMA):
            _apply(value, cfg, path + ".")
        else:
            raise _unknown(path, section, isinstance(value, dict))


# ---------------------------------------------------------------------------
# [[level]]: several backends, one after the other
# ---------------------------------------------------------------------------

#: The sections whose keys configure a backend. A level sets all of them.
_BACKEND_SECTIONS = ("backend", "backend.lammps", "backend.ase", "backend.uma",
                     "backend.nvalchemi", "backend.mlip_worker", "backend.oracle",
                     "relaxation")

#: [level.<table>] -> the section whose keys it takes.
_LEVEL_TABLES = {"lammps": "backend.lammps", "ase": "backend.ase",
                 "uma": "backend.uma", "nvalchemi": "backend.nvalchemi",
                 "mlip_worker": "backend.mlip_worker",
                 "oracle": "backend.oracle", "relaxation": "relaxation"}


def _backend_fields():
    out = []
    for section in _BACKEND_SECTIONS:
        for fields_, _ in _SCHEMA[section].values():
            for f in (fields_ if isinstance(fields_, tuple) else (fields_,)):
                if f not in out:
                    out.append(f)
    return out


BACKEND_FIELDS = _backend_fields()


def _parse_levels(value) -> List[Dict[str, Any]]:
    """The [[level]] array, in file order, each level typed and complete."""
    if isinstance(value, dict):
        raise ValueError("level: write each level as a [[level]] table (double "
                         "brackets), one per level, in the order they run")
    if not isinstance(value, list) or not value:
        raise ValueError("level: needs at least one [[level]] table")
    levels, names = [], []
    for i, doc in enumerate(value):
        here = f"level[{i + 1}]"
        if not isinstance(doc, dict):
            raise ValueError(f"{here}: must be a table")
        if "engine" not in doc:
            raise ValueError(f"{here}: needs engine = \"...\" (the backend this level runs)")
        tmp = Config()
        top = {"engine": _SCHEMA["backend"]["engine"],
               "energy_sanity_max": _SCHEMA["backend"]["energy_sanity_max"]}
        name = None
        for key, v in doc.items():
            path = f"{here}.{key}"
            if key == "name":
                name = _str(path, v)
            elif key in top:
                f, conv = top[key]
                setattr(tmp, f, conv(path, v))
            elif key in _LEVEL_TABLES:
                if not isinstance(v, dict):
                    raise ValueError(f"{path}: must be a table, [level.{key}]")
                schema = _SCHEMA[_LEVEL_TABLES[key]]
                for k2, v2 in v.items():
                    if k2 not in schema:
                        close = difflib.get_close_matches(k2, list(schema), n=1)
                        raise ValueError(f"{path}.{k2}: unknown key in [level.{key}]"
                                         + (f"; did you mean '{close[0]}'?" if close else ""))
                    f, conv = schema[k2]
                    setattr(tmp, f, conv(f"{path}.{k2}", v2))
            else:
                known = ["name"] + list(top) + list(_LEVEL_TABLES)
                close = difflib.get_close_matches(key, known, n=1)
                raise ValueError(f"{path}: unknown key in [[level]]"
                                 + (f"; did you mean '{close[0]}'?" if close else ""))
        name = name or tmp.energy_backend
        if not name.replace("_", "").replace("-", "").isalnum():
            raise ValueError(f"{here}.name: {name!r} names a directory; use letters, "
                             "digits, '-' and '_'")
        if name in names:
            raise ValueError(f"{here}: two levels are named {name!r}; give each a "
                             "different name = \"...\"")
        names.append(name)
        levels.append({"name": name,
                       "set": {f: copy.deepcopy(getattr(tmp, f)) for f in BACKEND_FIELDS}})
    return levels


def level_config(cfg: "Config", i: int) -> "Config":
    """The configuration level i (0-based) runs with.

    Everything outside the backend is the run's; the backend fields are the
    level's own, which is to say its table's values over the engine defaults.
    Nothing comes from another level, nor from [backend], which a file with
    [[level]] tables does not have.
    """
    return dataclasses.replace(cfg, levels=[], **copy.deepcopy(cfg.levels[i]["set"]))


# ---------------------------------------------------------------------------
# Factory function
# ---------------------------------------------------------------------------

def load_config(filepath: str = "cryal.toml") -> Config:
    """
    Load and validate configuration from cryal.toml.
    Without [volume] min/max, the volume range comes from the density range.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"input file not found: {filepath}")
    with open(filepath, "rb") as f:
        try:
            doc = tomllib.load(f)
        except tomllib.TOMLDecodeError as exc:
            from .legacy import looks_legacy
            if looks_legacy(filepath):
                raise ValueError(
                    f"{filepath} is in the old pre-TOML format (% SECTION, "
                    f"key = value); convert it with: cryal convert {filepath} "
                    "cryal.toml") from exc
            raise ValueError(f"{filepath}: {exc}") from exc

    levels = doc.pop("level", None)
    if levels is not None:
        clash = [s for s in ("backend", "relaxation") if s in doc]
        if clash:
            raise ValueError(f"[[level]] and [{clash[0]}] cannot both be given: each "
                             "level carries its own engine and settings, so move "
                             f"[{clash[0]}] into the levels that need it")
    cfg = Config()
    _apply(doc, cfg)
    if levels is not None:
        cfg.levels = _parse_levels(levels)
        cfg.energy_backend = "levels"
        # The run-wide bound means nothing here: each level checks its own.
        cfg.energy_sanity_max = None

    if cfg.gp_acquisition == "thompson" and cfg.gp_batch == "believer":
        raise ValueError('gp.batch = "believer" applies to gp.acquisition = "ei" or '
                         '"ucb"; Thompson sampling makes its batch from separate '
                         'posterior draws, so leave gp.batch out')

    if cfg.ga_fraction > 0:
        if cfg.algorithm != "bach":
            raise ValueError("active_learning.ga_fraction: mixes the genetic "
                             "operators into BACH's cycles, and general.algorithm "
                             f"= \"{cfg.algorithm}\" runs none. Set it to 0 or "
                             "use algorithm = \"bach\"")
        if not any(cfg.ga_operators[k] > 0 for k in GA_BREEDING):
            raise ValueError("active_learning.ga_fraction: ga.operators gives "
                             "no weight to " + ", ".join(GA_BREEDING) + "; "
                             "immigrants alone would only be more random "
                             "structures")

    breeds = cfg.algorithm == "ga" or cfg.ga_fraction > 0
    for key, set_ in (("selection", cfg.ga_selection != "energy"),
                      ("keep_symmetry", cfg.ga_keep_symmetry)):
        if set_ and not breeds:
            raise ValueError(f"ga.{key} applies to the GA's children, and this run "
                             f'breeds none (general.algorithm = "{cfg.algorithm}", '
                             "active_learning.ga_fraction = 0)")

    if cfg.beta_distribution == "triangular" and cfg.beta_mode is None:
        warnings.warn("monoclinic_beta.distribution = triangular requires "
                      "monoclinic_beta.mode; falling back to uniform")
        cfg.beta_distribution = "uniform"

    # Fail on a malformed worker entry now, not when the first cycle tries to
    # reach a machine whose name was a typo.
    if cfg.use_parallel:
        from .parallel import parse_workers
        parse_workers(cfg.parallel_workers, cfg.parallel_python)

    # A backend that relaxes a whole batch on one GPU has no use for slots, and
    # sending its batches to other machines is a design of its own.
    if cfg.use_parallel:
        from .backends import is_batched
        if is_batched(cfg):
            what = ("a [[level]] relaxes" if cfg.levels else
                    f'backend.engine = "{cfg.energy_backend}" relaxes')
            raise ValueError(f'parallel.enabled: {what} its candidates in batches on '
                             'one GPU and does not run on [parallel] slots or workers; '
                             'set parallel.enabled = false')

    if cfg.parallel_local_gpus:
        if not cfg.use_parallel:
            raise ValueError("parallel.local_gpus: spreads the local slots over GPUs, "
                             "and parallel.enabled is false; enable it or remove the key")
        from .backends import local_gpu_problem
        why = local_gpu_problem(cfg)
        if why:
            raise ValueError(f"parallel.local_gpus: {why} — it needs an engine that "
                             "starts each relaxation as a process of its own "
                             '(engine = "lammps_mace" or "mlip_worker")')

    # --- Validate required files ---
    if not os.path.exists(cfg.molecule_file):
        raise FileNotFoundError(f"general.molecule not found: {cfg.molecule_file}")

    # Everything else the run needs depends on which engine will run it: the
    # LAMMPS input script is mandatory for lammps_mace and meaningless to the
    # ASE backend. Ask the selected backend, and fail here rather than after a
    # hundred structures have been generated. Imported locally to keep the
    # config module free of any dependency on the backends package.
    from .backends import backend_class
    from .parallel import runs_entirely_on_workers
    try:
        backend_class(cfg.energy_backend).validate_config(cfg)
    except Exception as exc:
        # A run that relaxes everything on its workers never calls the backend
        # here, so requiring it here would mean installing a second potential
        # beside the one this machine already has, for nothing. Nothing is lost
        # by deferring: cryal.parallel runs this very same validate_config() on
        # every worker during preflight, so a wrong task or a missing model is
        # still caught in the first seconds — just by the machines that will
        # actually feel it. Recorded rather than discarded, because evaluation
        # can still fall back here, and build_pool refuses to let it.
        if not runs_entirely_on_workers(cfg):
            raise
        cfg._local_backend_error = str(exc)

    # --- Compute molecular weight and auto volume range ---
    cfg.mol_weight = _compute_mol_weight(cfg.molecule_file)
    NA = 6.02214076e23
    cfg._volume_min_computed = (cfg.Z * cfg.mol_weight / NA) / (cfg.density_max * 1e-24)
    cfg._volume_max_computed = (cfg.Z * cfg.mol_weight / NA) / (cfg.density_min * 1e-24)

    return cfg



def _compute_mol_weight(xyz_file: str) -> float:
    """Compute molecular weight in g/mol from an XYZ file."""
    masses = {'H': 1.008, 'C': 12.011, 'N': 14.007, 'O': 15.999,
              'F': 18.998, 'S': 32.06,  'P': 30.974, 'Cl': 35.45,
              'Br': 79.904, 'I': 126.904}
    mw = 0.0
    with open(xyz_file) as f:
        lines = f.readlines()
    for line in lines[2:]:
        parts = line.split()
        if len(parts) >= 4:
            sym = parts[0].capitalize()
            mw += masses.get(sym, 12.0)
    return mw


def _backend_line(cfg: Config) -> str:
    """One-line description of the selected backend, for the run summary."""
    try:
        from .backends import backend_class
        return backend_class(cfg.energy_backend)(cfg).describe()
    except Exception:
        return cfg.energy_backend


def _parallel_line(cfg: Config) -> str:
    """One line on where this run's candidates will be relaxed."""
    if not cfg.use_parallel:
        return "OFF (serial, this machine)"
    machines = list(cfg.parallel_workers) or []
    where = " ".join(machines) if machines else "this machine only"
    return f"ON — local slots {cfg.parallel_local_slots}; workers: {where}"


def print_config_summary(cfg: Config, logger=None):
    """Print a summary of the active configuration."""
    lines = [
        "=" * 60,
        "CrYAL Configuration Summary",
        "=" * 60,
        f"  Molecule:        {cfg.molecule_file}  (MW={cfg.mol_weight:.2f} g/mol)",
        f"  Z:               {cfg.Z}",
        f"  Energy backend:  {_backend_line(cfg)}",
        f"  Output dir:      {cfg.output_dir}",
        f"  Random seed:     {cfg.random_seed}",
        f"  Resume:          {'ON' if cfg.resume else 'OFF'}",
        "",
    ]
    if cfg.algorithm == "bach":
        # The published run prints exactly what it always did.
        lines += [
            f"  AL cycles:       {cfg.num_cycles}",
            f"  Initial structs: {cfg.initial_structures}"
            + (f" (maximin of {cfg.initial_pool_factor:g}x)" if cfg.initial_design == "maximin" else ""),
            f"  Per-cycle structs:{cfg.structures_per_cycle}",
            f"  Pool size:       {cfg.pool_size}",
        ]
    else:
        # No pool outside BACH; GA and CMA-ES count generations.
        unit = "Generations:" if cfg.algorithm in ("ga", "cmaes") else "Cycles:"
        lines += [
            f"  {unit:<17}{cfg.num_cycles}",
            f"  Initial structs: {cfg.initial_structures}"
            + (f" (maximin of {cfg.initial_pool_factor:g}x)" if cfg.initial_design == "maximin" else ""),
            f"  Per-cycle structs:{cfg.structures_per_cycle}",
        ]
    lines += [
        "",
        f"  Volume range:    [{cfg.volume_min():.0f}, {cfg.volume_max():.0f}] Å³",
        f"  (density prior:  [{cfg.density_min}, {cfg.density_max}] g/cm³)",
        f"  Beta dist:       {cfg.beta_distribution}  [{cfg.beta_min}°, {cfg.beta_max}°]",
        f"  Orientations:    {cfg.orientation_sampling}",
        "",
        f"  Space groups:    {cfg.space_groups}",
        f"  SG weights:      {cfg.sg_weights}",
        "",
        f"  GP surrogate:    {'ON' if cfg.use_gp else 'OFF — no EI bias (ablation control)'}"
        + (" + anisotropy feature" if cfg.use_gp and cfg.gp_anisotropy else ""),
    ]
    if cfg.algorithm == "bach" and cfg.use_gp and (cfg.gp_acquisition != "ei"
                                                   or cfg.gp_batch != "diverse"):
        # Only when a variant is chosen: the published run prints as it did.
        what = {"ei": "Expected Improvement", "ucb": f"UCB (kappa {cfg.ucb_kappa:g})",
                "thompson": f"Thompson sampling (pool {cfg.gp_pool})"}[cfg.gp_acquisition]
        if cfg.gp_acquisition != "thompson":
            what += (f", kriging-believer batch (pool {cfg.gp_pool})"
                     if cfg.gp_batch == "believer" else ", diverse batch")
        lines.append(f"  Acquisition:     {what}")
    if cfg.algorithm == "bach" and cfg.ga_fraction > 0:
        # Only for a hybrid run: a run without it prints what it always did.
        ops = ", ".join(f"{k} {cfg.ga_operators[k]:g}" for k in GA_BREEDING
                        if cfg.ga_operators[k] > 0)
        lines.append(f"  GA in BACH:      {cfg.ga_fraction:g} of the random part "
                     f"bred by GA ({ops}); population {cfg.ga_population_size}")
    if cfg.algorithm == "random":
        # In place of the GP line, which this run does not read.
        lines[-1] = "  Search:          pure random search (no GP, no pool, no breeding)"
    if cfg.algorithm == "cmaes":
        lines[-1] = (f"  Search:          CMA-ES — lambda {cfg.structures_per_cycle}, "
                     f"sigma {cfg.cma_sigma:g} (strain {cfg.cma_strain_scale:g}, shift "
                     f"{cfg.cma_shift_scale:g} Å, turn {cfg.cma_turn_scale:g}°)")
    if cfg.algorithm == "pso":
        lines[-1] = (f"  Search:          particle swarm — {cfg.pso_random_fraction:g} of each "
                     f"cycle random, inertia {cfg.pso_inertia[0]:g} → "
                     f"{cfg.pso_inertia[1]:g}, c1 {cfg.pso_c1:g}, c2 {cfg.pso_c2:g}")
    if cfg.algorithm == "basin_hopping":
        moves = ", ".join(f"{k} {w:g}" for k, w in cfg.bh_moves.items() if w > 0)
        lines[-1] = (f"  Search:          basin hopping — {cfg.bh_walkers} walkers, "
                     f"kT {cfg.bh_temperature:g} eV/molecule ({moves})")
    if cfg.algorithm == "ga":
        # Said in place of the GP line, which a GA run does not read. A BACH
        # run prints exactly the summary it printed before the GA existed.
        ops = ", ".join(f"{k} {w:g}" for k, w in cfg.ga_operators.items() if w > 0)
        lines[-1] = (f"  Search:          genetic algorithm — population "
                     f"{cfg.ga_population_size}, tournament {cfg.ga_tournament_size}")
        lines.append(f"  GA operators:    {ops}")
    lines += [
        f"  CH-pi optimizer: {'ON' if cfg.use_chpi_optimizer else 'OFF'}",
        f"  Seeds folder:    {'ON — ' + cfg.seeds_folder if cfg.use_seeds_folder else 'OFF'}",
        f"  Integrity check: "
        f"{'ON (' + cfg.integrity_bonds + ')' if cfg.check_molecular_integrity else 'OFF'}",
        f"  Parallel eval:   {_parallel_line(cfg)}",
        "=" * 60,
    ]
    if logger:
        for l in lines:
            logger.info(l)
    else:
        for l in lines:
            print(l)
