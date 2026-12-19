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
active_learning.py — Main active learning orchestrator.

Active Learning CSP Loop
========================
Cycle 0 (initialization):
  1. Generate initial_structures random crystal structures (blind, no prior knowledge)
  2. Load seeds from Seeds/ folder if available (optional)
  3. Apply CH-pi optimizer to each structure (optional)
  4. Evaluate all structures with LAMMPS/MACE-OFF23
  5. Save results to database

Cycle k (k = 1 ... num_cycles):
  1. Train GP surrogate on all evaluated structures
  2. Maximize Expected Improvement to identify promising regions
     (the GP autonomously discovers favorable beta/density combinations)
  3. Generate new structures: half biased toward EI suggestions,
     half random (to maintain exploration). With active_learning.ga_fraction
     > 0, that share of the random half is bred instead from the best
     structures so far by the genetic operators of [ga] (cryal/genetic.py)
  4. Apply CH-pi optimizer (optional)
  5. Evaluate with LAMMPS
  6. Update database
  7. Report: best energy, GP feature importance, coverage

Convergence:
  Stop early if the best energy does not improve for max_no_improve_cycles
  consecutive cycles.

The pool mechanism copies the best pool_size structures from each cycle
into the Seeds/ working folder so they can bias the next cycle's generation.
"""

import os
import json
import glob
import time
import random
import shutil
import numpy as np
from typing import List, Dict, Optional

from ase.io import write

from .config import Config, print_config_summary
from .completeness import assess, log_line, should_stop
from .utils import (setup_logger, get_molecules_robust,
                    compute_density, cell_params_dict, check_bond_integrity,
                    relaxed_space_groups)
from .structure_gen import generate_structures, generate_initial, load_seeds
from .backends import get_backend, get_reference_bonds
from .parallel import atoms_from_dict, atoms_to_dict, build_pool
from .gp_model import GPSurrogate, maximize_ei, gp_report

try:
    from .chpi_optimizer import analyze_molecule, optimize_ch_pi
    _CHPI_AVAILABLE = True
except ImportError:
    _CHPI_AVAILABLE = False


# ---------------------------------------------------------------------------
# Database
# ---------------------------------------------------------------------------

class CrystalDatabase:
    """
    In-memory + on-disk database of evaluated crystal structures.

    Each record:
      id, cycle, source, space_group, space_group_relaxed,
      a, b, c, alpha, beta, gamma, volume, density,
      energy, n_chpi_contacts (optional),
      cif_path
    """

    def __init__(self, db_path: str, cif_dir: str):
        self.db_path = db_path
        self.cif_dir = cif_dir
        self.records: List[Dict] = []
        os.makedirs(cif_dir, exist_ok=True)
        if os.path.exists(db_path):
            self._load()

    def _load(self):
        with open(self.db_path) as f:
            self.records = json.load(f)

    def save(self):
        with open(self.db_path, 'w') as f:
            json.dump(self.records, f, indent=2)

    def add(self, record: Dict):
        self.records.append(record)

    def best_energy(self) -> Optional[float]:
        if not self.records:
            return None
        return min(r['energy'] for r in self.records)

    def best_record(self) -> Optional[Dict]:
        if not self.records:
            return None
        return min(self.records, key=lambda r: r['energy'])

    def top_n(self, n: int) -> List[Dict]:
        return sorted(self.records, key=lambda r: r['energy'])[:n]

    def __len__(self):
        return len(self.records)


# ---------------------------------------------------------------------------
# The cycle being evaluated
# ---------------------------------------------------------------------------

PLAN_FILE = "cycle_in_progress.json"
LEDGER_FILE = "cycles.json"


def _json_safe(v):
    """numpy scalars and arrays as plain JSON values."""
    if isinstance(v, dict):
        return {k: _json_safe(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_json_safe(x) for x in v]
    if isinstance(v, np.ndarray):
        return _json_safe(v.tolist())
    if isinstance(v, np.generic):
        return v.item()
    return v


class CyclePlan:
    """
    A cycle's candidates, written down before any is evaluated, and what
    became of each one as it finishes.

    This is what lets --resume complete an interrupted cycle instead of
    counting it as done: the candidates that were not evaluated are the ones
    the cycle proposed, so the completed cycle is the one an uninterrupted run
    would have evaluated, for every algorithm. A candidate's outcome is kept
    here until its record is in the database, which a parallel batch writes
    only at its end.

    The file (PLAN_FILE in the output directory) exists only while a cycle is
    in progress. A finished cycle is removed from it and added to LEDGER_FILE,
    which lists every finished cycle with how many candidates it planned and
    kept. With path None nothing is written (a batch evaluated outside a run).
    """

    #: What a candidate carries into its record besides the structure.
    KEYS = ('source', 'space_group', 'n_chpi_contacts', 'parents', 'walker',
            'cma', 'particle', 'velocity')

    def __init__(self, path: Optional[str], cycle: int, batch_start: int,
                 candidates: List[Dict], outcomes: Optional[List] = None):
        self.path = path
        self.cycle = cycle
        self.batch_start = batch_start
        self.candidates = candidates
        self.outcomes = outcomes if outcomes is not None else [None] * len(candidates)
        self._relaxed: Dict[int, object] = {}

    # -- making and finding one --------------------------------------------

    @classmethod
    def create(cls, output_dir: Optional[str], cycle: int, batch_start: int,
               structs: List[Dict]) -> "CyclePlan":
        candidates = []
        for s in structs:
            c = {k: _json_safe(s[k]) for k in cls.KEYS if k in s}
            c['atoms'] = atoms_to_dict(s['atoms'])
            candidates.append(c)
        path = os.path.join(output_dir, PLAN_FILE) if output_dir else None
        plan = cls(path, cycle, batch_start, candidates)
        plan._structs = structs
        plan._write()
        return plan

    @classmethod
    def load(cls, output_dir: str) -> Optional["CyclePlan"]:
        """The cycle that was in progress, or None if the last one finished."""
        path = os.path.join(output_dir, PLAN_FILE)
        if not os.path.exists(path):
            return None
        with open(path) as f:
            d = json.load(f)
        if d['cycle'] in finished_cycles(output_dir):
            # Stopped between adding it to the ledger and removing this file.
            os.remove(path)
            return None
        return cls(path, d['cycle'], d['batch_start'], d['candidates'], d['outcomes'])

    @staticmethod
    def discard(output_dir: str) -> None:
        path = os.path.join(output_dir, PLAN_FILE)
        if os.path.exists(path):
            os.remove(path)

    # -- the candidates and their outcomes ---------------------------------

    def __len__(self):
        return len(self.candidates)

    def structs(self) -> List[Dict]:
        """The candidates as the evaluation pipeline takes them."""
        if getattr(self, '_structs', None) is None:
            out = []
            for c in self.candidates:
                s = {k: v for k, v in c.items() if k != 'atoms'}
                s['atoms'] = atoms_from_dict(c['atoms'])
                out.append(s)
            self._structs = out
        return self._structs

    def pending(self) -> List[int]:
        """Positions of the candidates not evaluated yet."""
        return [i for i, o in enumerate(self.outcomes) if o is None]

    def note(self, i: int, relaxed, energy, reason: Optional[str] = None) -> None:
        """Candidate i finished: relaxed to `energy`, or rejected for `reason`."""
        if relaxed is None or energy is None:
            self.outcomes[i] = {'failed': reason or ''}
        else:
            self.outcomes[i] = {'energy': float(energy), 'atoms': atoms_to_dict(relaxed)}
            self._relaxed[i] = relaxed
        self._write()

    def result(self, i: int):
        """(relaxed, energy, reason) of an evaluated candidate."""
        o = self.outcomes[i]
        if 'failed' in o:
            return None, None, o['failed'] or None
        relaxed = self._relaxed.get(i)
        if relaxed is None:
            relaxed = atoms_from_dict(o['atoms'])
        return relaxed, o['energy'], None

    def finish(self, n_ok: int) -> None:
        """The cycle is over: add it to the ledger, then forget it."""
        if self.path is None:
            return
        output_dir = os.path.dirname(self.path)
        ledger = os.path.join(output_dir, LEDGER_FILE)
        cycles = _read_ledger(output_dir)
        cycles.append({'cycle': self.cycle, 'planned': len(self), 'kept': n_ok})
        _write_atomic(ledger, cycles)
        os.remove(self.path)

    def _write(self):
        if self.path is None:
            return
        _write_atomic(self.path, {'cycle': self.cycle, 'batch_start': self.batch_start,
                                  'candidates': self.candidates,
                                  'outcomes': self.outcomes})


def _write_atomic(path: str, data) -> None:
    tmp = path + ".tmp"
    with open(tmp, 'w') as f:
        json.dump(data, f)
    os.replace(tmp, path)


def _read_ledger(output_dir: str) -> List[Dict]:
    path = os.path.join(output_dir, LEDGER_FILE)
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return json.load(f)


def finished_cycles(output_dir: str) -> set:
    """The cycles the ledger lists as finished."""
    return {c['cycle'] for c in _read_ledger(output_dir)}


def resume_point(cfg: Config, db: "CrystalDatabase", logger):
    """
    Where a run starts: (resume, unfinished, start_cycle).

    `unfinished` is the CyclePlan of a cycle that was interrupted, to be
    completed before cycle start_cycle; None when the last cycle finished.
    A database from before the ledger existed has no record of which cycles
    finished, and its last cycle is taken as finished, as it always was.
    A plan left by an earlier run is discarded when the run does not resume.
    """
    plan = CyclePlan.load(cfg.output_dir)
    resume = bool(cfg.resume) and (len(db) > 0 or plan is not None)
    if not resume:
        if plan is not None:
            logger.warning(f"Discarding cycle {plan.cycle} in progress from an earlier "
                           f"run ({PLAN_FILE}): this run does not resume")
            CyclePlan.discard(cfg.output_dir)
        return False, None, 1
    if plan is not None:
        return True, plan, plan.cycle + 1
    last_cycle = max(r['cycle'] for r in db.records)
    if not os.path.exists(os.path.join(cfg.output_dir, LEDGER_FILE)):
        logger.warning(f"No {LEDGER_FILE} in {cfg.output_dir} (a run from before cycles "
                       f"were recorded): cycle {last_cycle} is taken as finished, "
                       "even if it was interrupted")
    return True, None, last_cycle + 1


LEVELS_FILE = "levels.json"


def check_levels(cfg: Config, db: "CrystalDatabase", logger) -> None:
    """Keep a database to one relaxation scheme.

    The energies in a database are only comparable if every record went
    through the same levels. A resumed run whose [[level]] list differs in
    number, names or engines from the one that wrote the database is refused;
    a change only in a level's settings (a path, a step limit) is allowed,
    with a warning listing it. A run with levels writes its list to
    levels.json in output_dir, which is what the next resume compares with.
    """
    path = os.path.join(cfg.output_dir, LEVELS_FILE)
    current = json.loads(json.dumps([
        {"name": lv["name"], "engine": lv["set"]["energy_backend"], "set": lv["set"]}
        for lv in cfg.levels]))
    saved = None
    if os.path.exists(path):
        with open(path) as f:
            saved = json.load(f)
    if cfg.resume and len(db):
        before = saved or []
        def plan(levels):
            return [f"{lv['name']} ({lv['engine']})" for lv in levels]
        if plan(before) != plan(current):
            raise ValueError(
                f"resume: {db.db_path} was written with "
                + (" → ".join(plan(before)) if before else "a single backend, no [[level]]")
                + ", and this input asks for "
                + (" → ".join(plan(current)) if current else "a single backend")
                + ". Its energies would not be comparable with the new ones; "
                "start a new output_dir, or restore the levels it was run with")
        changed = [f"{lv['name']}.{k}" for old, lv in zip(before, current)
                   for k in lv["set"] if old["set"].get(k) != lv["set"].get(k)]
        if changed:
            logger.warning("resume: these level settings differ from the run being "
                           "continued: " + ", ".join(changed) + " — if any of them "
                           "changes the energies, the database now mixes two schemes")
    if current:
        with open(path, "w") as f:
            json.dump(current, f, indent=2)
    elif saved is not None and not (cfg.resume and len(db)):
        os.remove(path)


def _best_up_to(db: "CrystalDatabase", cycle: int) -> Optional[float]:
    """The best energy over the records of cycles <= cycle."""
    vals = [r['energy'] for r in db.records if r['cycle'] <= cycle]
    return min(vals) if vals else None


# ---------------------------------------------------------------------------
# Evaluation pipeline
# ---------------------------------------------------------------------------

def _apply_chpi(struct_list, mol_ring_info, ch_pairs, mol_size, cfg, logger):
    """Apply CH-pi optimizer to a list of structures. Returns updated list."""
    if not cfg.use_chpi_optimizer or not _CHPI_AVAILABLE:
        return struct_list
    optimized = []
    n_reverted = 0
    for i, s in enumerate(struct_list):
        orig_atoms = s['atoms']
        try:
            opt_atoms, n_contacts, history = optimize_ch_pi(
                orig_atoms, mol_ring_info, ch_pairs, cfg,
                mol_size=mol_size, verbose=False, logger=logger)
            # The CH-pi optimizer's overlap guard / push_apart use MIC distances
            # (get_all_distances(mic=True)), which can miss periodic-image
            # overlaps in skewed triclinic cells. As a result it can return a
            # structure with sub-Ångström atomic clashes that make MACE-OFF
            # explode in LAMMPS. Never forward a structure that the optimizer
            # broke: if the input was clean and the result is not, keep the
            # input geometry. check_bond_integrity uses a PBC-correct
            # NeighborList and reliably catches these clashes.
            if check_bond_integrity(opt_atoms) or not check_bond_integrity(orig_atoms):
                use_atoms = opt_atoms
            else:
                use_atoms = orig_atoms
                n_contacts = 0
                n_reverted += 1
            s = dict(s)
            s['atoms']           = use_atoms
            s['n_chpi_contacts'] = n_contacts
        except Exception as e:
            logger.debug(f"  CH-pi error on structure {i+1}: {e}")
            s = dict(s)
            s['n_chpi_contacts'] = 0
        optimized.append(s)
    if n_reverted and logger:
        logger.info(f"  CH-pi: reverted {n_reverted}/{len(struct_list)} structures "
                    f"that developed atomic overlaps (kept pre-optimization geometry)")
    return optimized


def _step_name(cycle: int, idx: int) -> str:
    return f"cycle{cycle:03d}_struct{idx:05d}"


def _report_step_budget(backend, logger):
    """Say, once per cycle, how close the relaxations came to their step limit.

    A structure discarded for running out of steps is recorded exactly like a
    structure that lost on its merits, and the limit does not carry between
    engines — MACE converged these candidates in about 25 steps where UMA
    needed up to 582. This tally is the only place that difference shows, so
    a cycle that is losing structures to the budget says so in its own log.

    The pool merges its workers' numbers into the backend's own tally, so a
    distributed cycle reports what a local one would have reported.
    """
    budget = backend.relaxation_budget()
    if budget is None:
        return
    report = budget.report()
    if report:
        logger.log(*report)
    budget.reset()          # each cycle answers for itself


def _record_result(s, relaxed, energy, cfg, cycle: int, step_name: str,
                   db: CrystalDatabase, logger, reason: str = None) -> bool:
    """
    Turn one successful evaluation into a database record. Returns False for a
    candidate that was rejected, so the caller can count it.

    This is the whole of what a result means, and both the serial loop and the
    parallel pool go through it: distributing the relaxations must not change
    what gets written down about them.
    """
    if relaxed is None or energy is None:
        logger.info(f"    → FAILED ({reason or 'relaxation or integrity'})")
        return False

    # Which model relaxed it (mlip_worker), checked against the run's first
    # before anything is written: a different one stops the run here.
    mlip_ids = None
    if relaxed.info.get('mlip_identity'):
        from .backends.mlip_worker import note_identity
        mlip_ids = note_identity(cfg, relaxed.info['mlip_identity'], logger)

    cp   = cell_params_dict(relaxed)
    rho  = compute_density(relaxed, cfg.Z, cfg.mol_weight)
    rec_id = len(db) + 1

    # Save CIF
    cif_path = os.path.join(db.cif_dir, f"{step_name}.cif")
    relaxed.wrap()
    write(cif_path, relaxed)

    record = {
        'id':           rec_id,
        'cycle':        cycle,
        'source':       s.get('source', 'unknown'),
        # The group the candidate was generated in (None outside the
        # generator), and the groups spglib finds once it has relaxed, by
        # tolerance. The two often differ; only the first steers the search.
        'space_group':  s.get('space_group'),
        'space_group_relaxed': relaxed_space_groups(relaxed),
        'n_chpi':       s.get('n_chpi_contacts', None),
        'energy':       round(energy, 6),
        'density':      round(rho, 4),
        'volume':       round(cp['volume'], 2),
        'a':            round(cp['a'], 4),
        'b':            round(cp['b'], 4),
        'c':            round(cp['c'], 4),
        'alpha':        round(cp['alpha'], 3),
        'beta':         round(cp['beta'], 3),
        'gamma':        round(cp['gamma'], 3),
        'cif_path':     cif_path,
    }
    # A [[level]] chain: every level's energy, in order. `energy` is the last.
    if relaxed.info.get('level_energies'):
        record['level_energies'] = [round(e, 6) for e in relaxed.info['level_energies']]
    if mlip_ids:
        record['mlip'] = mlip_ids
    # Which records a genetic-algorithm child was bred from (cryal/genetic.py),
    # and which basin-hopping walker a trial belongs to (basin_hopping.py).
    # BACH candidates carry none of these keys, and their records are unchanged.
    if 'parents' in s:
        record['parents'] = list(s['parents'])
    if 'walker' in s:
        record['walker'] = int(s['walker'])
    # A CMA-ES sample: its instance and the vector drawn (cryal/cmaes.py).
    if 'cma' in s:
        record['cma'] = s['cma']
    # A PSO particle and the velocity that moved it here (cryal/pso.py).
    if 'particle' in s:
        record['particle'] = int(s['particle'])
        record['velocity'] = s['velocity']
    db.add(record)
    db.save()

    logger.info(f"    → E={energy:.4f} eV  rho={rho:.3f} g/cm³  "
                f"beta={cp['beta']:.1f}°  V={cp['volume']:.0f} Å³")
    return True


def _sg_transition(record: Dict) -> str:
    """'14→14': generated group → relaxed group at 0.1 Å ('—' where unknown).

    A record from before space_group_relaxed existed shows only the first.
    """
    gen = record.get('space_group')
    rel = (record.get('space_group_relaxed') or {}).get('0.1')
    return f"{gen if gen is not None else '—'}→{rel if rel is not None else '—'}"


def _evaluate_batch(struct_list, cfg, backend, cycle: int, batch_start: int,
                    ref_bonds, mol_size: int,
                    db: CrystalDatabase, logger, pool=None,
                    plan: Optional[CyclePlan] = None) -> int:
    """
    Evaluate a batch of structures with the energy backend and add the results
    to the database. Returns the number of successful evaluations.

    With a WorkerPool the candidates are relaxed concurrently, possibly on
    other machines, but they are still recorded in candidate order — so the
    database a parallel run produces is the one a serial run would have
    produced for the same structures.

    With a CyclePlan the batch is the plan's candidates (struct_list is not
    read): each outcome is written to the plan as it arrives, and only the
    candidates without one are evaluated, which is how a resumed run completes
    an interrupted cycle. Those already evaluated count toward the result.
    """
    if plan is None:
        plan = CyclePlan.create(None, cycle, batch_start, struct_list)
    if pool is not None:
        n_ok = _evaluate_batch_parallel(plan, cfg, ref_bonds, mol_size, db, logger, pool)
        _report_step_budget(backend, logger)
        return n_ok
    if getattr(backend, "batched", False):
        n_ok = _evaluate_batch_batched(plan, cfg, backend, ref_bonds, mol_size, db, logger)
        _report_step_budget(backend, logger)
        return n_ok

    structs = plan.structs()
    recorded = _recorded_steps(db)
    n_ok = 0
    for i, s in enumerate(structs):
        idx       = plan.batch_start + i
        step_name = _step_name(cycle, idx)
        step_dir  = os.path.join(cfg.output_dir, "steps", step_name)

        if plan.outcomes[i] is not None:
            n_ok += _record_earlier(plan, i, s, cfg, cycle, step_name, recorded, db, logger)
            continue

        logger.info(f"  Evaluating {step_name}  source={s.get('source','?')}  "
                    f"SG={s.get('space_group','?')}")

        relaxed, energy = backend.evaluate(
            s['atoms'], step_dir, ref_bonds, mol_size, logger=logger)
        # The plan first: a candidate in the plan and not in the database is
        # recorded on resume, one in the database and not in the plan would
        # be evaluated, and recorded, twice.
        plan.note(i, relaxed, energy, backend.last_rejection)

        if _record_result(s, relaxed, energy, cfg, cycle, step_name, db, logger,
                          reason=backend.last_rejection):
            n_ok += 1

    _report_step_budget(backend, logger)
    return n_ok


def _recorded_steps(db: CrystalDatabase) -> set:
    """Step names that already have a record (a record's CIF is named after its step)."""
    return {os.path.splitext(os.path.basename(r['cif_path']))[0]
            for r in db.records if r.get('cif_path')}


def _record_earlier(plan: CyclePlan, i: int, s: Dict, cfg, cycle: int, step_name: str,
                    recorded: set, db: CrystalDatabase, logger) -> int:
    """
    A candidate evaluated before the run stopped: recorded now if it was kept
    and its record never reached the database. Returns 1 if it was kept.
    """
    relaxed, energy, reason = plan.result(i)
    if relaxed is None:
        return 0
    if step_name in recorded:
        return 1
    logger.info(f"  {step_name}  source={s.get('source','?')}  "
                f"SG={s.get('space_group','?')}  (evaluated before the run stopped)")
    return int(_record_result(s, relaxed, energy, cfg, cycle, step_name, db, logger))


def _evaluate_batch_batched(plan: CyclePlan, cfg, backend, ref_bonds, mol_size: int,
                            db: CrystalDatabase, logger) -> int:
    """
    Relax the plan's pending candidates in groups of backend.batch_size(), each
    group in one evaluate_batch() call, then record them in candidate order.

    Each group's outcomes go to the plan as soon as it returns, so an
    interruption loses at most the group in progress.
    """
    cycle = plan.cycle
    structs = plan.structs()
    todo = plan.pending()
    size = max(1, backend.batch_size())
    n_groups = -(-len(todo) // size)
    t0 = time.time()
    for g, k in enumerate(range(0, len(todo), size), 1):
        chunk = todo[k:k + size]
        names = [_step_name(cycle, plan.batch_start + i) for i in chunk]
        logger.info(f"  Relaxing {len(chunk)} candidates together, batch {g}/{n_groups} "
                    f"({names[0]} … {names[-1]})")
        tg = time.time()
        results = backend.evaluate_batch(
            [structs[i]['atoms'] for i in chunk],
            [os.path.join(cfg.output_dir, "steps", n) for n in names],
            ref_bonds, mol_size, logger=logger)
        for i, (relaxed, energy, reason) in zip(chunk, results):
            plan.note(i, relaxed, energy, reason)
        logger.info(f"  Batch {g}/{n_groups} done in {(time.time() - tg) / 60:.1f} min")
    elapsed = time.time() - t0

    recorded = _recorded_steps(db)
    todo = set(todo)
    n_ok = 0
    for i, s in enumerate(structs):
        step_name = _step_name(cycle, plan.batch_start + i)
        if i not in todo:
            n_ok += _record_earlier(plan, i, s, cfg, cycle, step_name, recorded, db, logger)
            continue
        relaxed, energy, reason = plan.result(i)
        logger.info(f"  {step_name}  source={s.get('source','?')}  "
                    f"SG={s.get('space_group','?')}")
        if _record_result(s, relaxed, energy, cfg, cycle, step_name, db, logger,
                          reason=reason):
            n_ok += 1

    rate = elapsed / len(todo) if todo else 0.0
    logger.info(f"  {len(todo)} candidates relaxed in {elapsed/60:.1f} min "
                f"({rate:.1f} s/candidate wall-clock, {n_ok}/{len(structs)} kept)")
    return n_ok


def _evaluate_batch_parallel(plan: CyclePlan, cfg, ref_bonds, mol_size: int,
                             db: CrystalDatabase, logger, pool) -> int:
    """Relax a batch across the pool's slots, then record it in order."""
    cycle = plan.cycle
    structs = plan.structs()
    todo = plan.pending()
    tasks = []
    for i in todo:
        idx       = plan.batch_start + i
        step_name = _step_name(cycle, idx)
        step_dir  = os.path.join(cfg.output_dir, "steps", step_name)
        tasks.append((idx, step_dir, structs[i]['atoms']))

    def on_result(index, relaxed, energy, message):
        plan.note(index - plan.batch_start, relaxed, energy, message)

    t0 = time.time()
    if tasks:
        logger.info(f"  Evaluating {len(tasks)} candidates on {pool.n_slots} slots "
                    f"({pool.describe()})")
        pool.evaluate_all(tasks, ref_bonds, mol_size, on_result=on_result)
    elapsed = time.time() - t0

    recorded = _recorded_steps(db)
    todo = set(todo)
    n_ok = 0
    for i, s in enumerate(structs):
        idx       = plan.batch_start + i
        step_name = _step_name(cycle, idx)
        if i not in todo:
            n_ok += _record_earlier(plan, i, s, cfg, cycle, step_name, recorded, db, logger)
            continue
        relaxed, energy, reason = plan.result(i)
        logger.info(f"  {step_name}  source={s.get('source','?')}  "
                    f"SG={s.get('space_group','?')}")
        if _record_result(s, relaxed, energy, cfg, cycle, step_name, db, logger,
                          reason=reason):
            n_ok += 1

    rate = elapsed / len(tasks) if tasks else 0.0
    logger.info(f"  Batch done in {elapsed/60:.1f} min "
                f"({rate:.1f} s/candidate wall-clock, {n_ok}/{len(structs)} kept)")
    return n_ok


# ---------------------------------------------------------------------------
# Main active learning runner
# ---------------------------------------------------------------------------

def run(cfg: Config):
    """
    Execute the full active learning CSP loop.
    """
    # --- Setup ---
    os.makedirs(cfg.output_dir, exist_ok=True)
    os.makedirs(os.path.join(cfg.output_dir, "steps"), exist_ok=True)
    os.makedirs(os.path.join(cfg.output_dir, "structures"), exist_ok=True)

    logger = setup_logger(
        "cryal",
        os.path.join(cfg.output_dir, "cryal.log"),
        cfg.log_level
    )
    print_config_summary(cfg, logger)

    # Initialize database (loads existing records if database.json is present)
    db = CrystalDatabase(
        db_path=os.path.join(cfg.output_dir, "database.json"),
        cif_dir=os.path.join(cfg.output_dir, "structures")
    )

    # --- Resume detection ---------------------------------------------------
    # When cfg.resume is set and an earlier run is found, skip every cycle it
    # finished. A cycle it interrupted (its plan is on disk) is completed
    # first: the candidates it proposed and did not evaluate are evaluated,
    # so it ends as it would have without the interruption.
    check_levels(cfg, db, logger)
    resume, unfinished, start_cycle = resume_point(cfg, db, logger)
    best_energy_prev = None
    no_improve_count = 0
    if cfg.resume and not resume:
        logger.warning(f"resume=True but no existing database in {db.db_path} — "
                       "starting a fresh run from cycle 0")
    if resume:
        # The stopping state at the start of start_cycle. For a cycle being
        # completed, its own check was made before it was interrupted, and
        # passed, so the state replayed through it is the one to carry on with.
        best_energy_prev, no_improve_count = _reconstruct_resume_state(
            db, start_cycle, cfg.improvement_threshold)
        br = db.best_record()
        logger.info("=" * 60)
        logger.info("RESUME — continuing an existing run")
        logger.info("=" * 60)
        logger.info(f"Loaded {len(db)} evaluated structures from {db.db_path}")
        if unfinished is not None:
            logger.info(f"Cycle {unfinished.cycle} was interrupted: "
                        f"{len(unfinished.pending())} of its {len(unfinished)} candidates "
                        f"left to evaluate, then cycle {start_cycle}")
        else:
            logger.info(f"Last cycle on disk = {start_cycle - 1}  →  "
                        f"continuing at cycle {start_cycle}")
        if br is not None:
            logger.info(f"Best so far: E={br['energy']:.4f} eV  rho={br['density']:.3f}  "
                        f"beta={br['beta']:.1f}°  V={br['volume']:.0f} Å³  "
                        f"(cycle {br['cycle']})")
        logger.info(f"Reconstructed no_improve_count = {no_improve_count}/"
                    f"{cfg.max_no_improve_cycles}")
        if start_cycle > cfg.num_cycles and unfinished is None:
            logger.info(f"All {cfg.num_cycles} cycles already complete — "
                        "writing final report and exiting.")

    # Seed RNGs. On resume, offset the seed by the start cycle so that a
    # restarted run explores fresh structures instead of replaying the exact
    # same random stream that seed alone would regenerate.
    seed = cfg.random_seed + (start_cycle * 7919 if resume else 0)
    random.seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    # Molecule analysis
    mol_size = len(__import__('ase').io.read(cfg.molecule_file))
    logger.info(f"Molecule: {mol_size} atoms/molecule  MW={cfg.mol_weight:.2f} g/mol")
    # The molecule's bond walk, for the fingerprints that tell structures
    # apart in the completeness estimate; without it [duplicates] falls back
    # to density.
    try:
        from .genetic import Molecule
        fp_mol = Molecule.from_file(cfg.molecule_file)
    except Exception:
        fp_mol = None
    logger.info(f"Volume range: [{cfg.volume_min():.0f}, {cfg.volume_max():.0f}] Å³")

    # The one object that knows how a structure becomes an energy. Built
    # once: an in-process backend would otherwise reload its potential for
    # every candidate.
    backend = get_backend(cfg, logger)
    logger.info(f"Energy backend: {backend.describe()}")
    for w in backend.warnings():
        logger.warning(f"  {w}")
    if cfg.energy_sanity_max is not None and not cfg.levels:
        # Worth stating: the bound is calibrated for MACE-OFF total energies,
        # and a different potential's zero of energy can make it reject
        # everything silently.
        logger.info(f"  energies above {cfg.energy_sanity_max:.1f} eV count "
                    "as a failed relaxation (backend.energy_sanity_max)")

    ref_bonds = get_reference_bonds(cfg.molecule_file,
                                     cfg.integrity_max_bond_ratio) \
                if cfg.check_molecular_integrity else []
    if ref_bonds:
        logger.info(f"Integrity check: {len(ref_bonds)} reference bonds")

    # The machines this run's candidates will be relaxed on. None means
    # serial evaluation here, which is what every input written before
    # this feature existed asks for.
    pool = build_pool(cfg, backend, logger)

    try:

        # CH-pi setup
        mol_ring_info = ch_pairs = None
        if cfg.use_chpi_optimizer and _CHPI_AVAILABLE:
            mol_ring_info, ch_pairs = analyze_molecule(cfg.molecule_file, logger)
            logger.info(f"CH-pi optimizer: ON  "
                        f"({len(mol_ring_info)} rings, {len(ch_pairs)} C-H pairs)")
        elif cfg.use_chpi_optimizer:
            logger.warning("CH-pi optimizer requested but RDKit not available — disabled")

        gp = GPSurrogate(kernel_type=cfg.gp_kernel, n_restarts=cfg.gp_n_restarts,
                         use_anisotropy=cfg.gp_anisotropy)

        # BACH + GA (active_learning.ga_fraction). Built only when asked for,
        # with a generator of its own so that the EI maximization draws what
        # it would draw without it.
        ga = None
        if cfg.ga_fraction > 0:
            from .genetic import Molecule
            ga = {'mol': Molecule.from_file(cfg.molecule_file),
                  'rng': np.random.default_rng([seed, 1])}
        suggestions = None

        def end_cycle(cycle, plan, n_ok, t0, best_before):
            """What follows a cycle's evaluation, whether or not it was interrupted."""
            if cycle == 0:
                logger.info(f"Cycle 0 complete: {n_ok}/{len(plan)} OK  "
                            f"[{time.time()-t0:.0f}s]")
                if db.best_energy() is not None:
                    br = db.best_record()
                    logger.info(f"Best so far: E={br['energy']:.4f} eV  "
                                f"rho={br['density']:.3f}  beta={br['beta']:.1f}°")
            else:
                logger.info(f"Cycle {cycle} complete: {n_ok}/{len(plan)} OK  "
                            f"[{time.time()-t0:.0f}s]")

                if db.best_energy() is not None:
                    br = db.best_record()
                    logger.info(f"Best so far: E={br['energy']:.4f} eV  "
                                f"rho={br['density']:.3f}  beta={br['beta']:.1f}°  "
                                f"V={br['volume']:.0f} Å³  (cycle {br['cycle']})")

                if ga is not None:
                    from .search import report_cycle
                    report_cycle(db.records, cycle, best_before, logger)

                # Save per-cycle report
                _save_cycle_report(db, cycle, cfg.output_dir)
            plan.finish(n_ok)

        # ====================================================================
        # A cycle the run was interrupted in: completed before anything else
        # ====================================================================
        if unfinished is not None:
            cycle = unfinished.cycle
            logger.info("=" * 60)
            logger.info(f"CYCLE {cycle} — completing the interrupted cycle")
            logger.info("=" * 60)
            t0 = time.time()
            n_ok = _evaluate_batch(None, cfg, backend, cycle=cycle,
                                   batch_start=unfinished.batch_start,
                                   ref_bonds=ref_bonds, mol_size=mol_size,
                                   db=db, logger=logger, pool=pool, plan=unfinished)
            end_cycle(cycle, unfinished, n_ok, t0, _best_up_to(db, cycle - 1))

        # ====================================================================
        # Cycle 0: Initialization  (skipped when resuming)
        # ====================================================================
        if not resume:
            logger.info("=" * 60)
            logger.info("CYCLE 0 — Initialization (blind random generation)")
            logger.info("=" * 60)
            t0 = time.time()

            # Generate random structures
            logger.info(f"Generating {cfg.initial_structures} random structures...")
            structs = generate_initial(cfg.molecule_file, cfg, cfg.initial_structures,
                                       logger=logger)

            # Load seeds
            seeds = load_seeds(cfg, mol_size, logger)
            if seeds:
                logger.info(f"Loaded {len(seeds)} seed/perturbation structures")
                structs.extend(seeds)

            logger.info(f"Total structures to evaluate: {len(structs)}")

            # Optional CH-pi optimization
            structs = _apply_chpi(structs, mol_ring_info, ch_pairs, mol_size, cfg, logger)

            # Evaluate, the candidates written down first (CyclePlan)
            plan = CyclePlan.create(cfg.output_dir, 0, 0, structs)
            n_ok = _evaluate_batch(structs, cfg, backend, cycle=0, batch_start=0,
                                   ref_bonds=ref_bonds, mol_size=mol_size,
                                   db=db, logger=logger, pool=pool, plan=plan)
            end_cycle(0, plan, n_ok, t0, None)

        # ====================================================================
        # Cycles start_cycle .. num_cycles  (start_cycle = 1 unless resuming)
        # ====================================================================
        for cycle in range(start_cycle, cfg.num_cycles + 1):
            logger.info("=" * 60)
            logger.info(f"CYCLE {cycle}/{cfg.num_cycles} — Active Learning")
            logger.info("=" * 60)
            t0 = time.time()

            # Early stopping
            best_now = db.best_energy()
            if best_energy_prev is not None and best_now is not None:
                if abs(best_now - best_energy_prev) < cfg.improvement_threshold:
                    no_improve_count += 1
                    logger.info(f"No improvement ({no_improve_count}/"
                                 f"{cfg.max_no_improve_cycles})")
                    if no_improve_count >= cfg.max_no_improve_cycles:
                        logger.info("Convergence criterion met — stopping early")
                        break
                else:
                    no_improve_count = 0
            best_energy_prev = best_now

            # Completeness (cryal/completeness.py): logged every cycle, and a
            # second way to stop when active_learning.stop_completeness is set.
            est = assess(db.records, cfg, fp_mol)
            logger.info(log_line(est))
            why = should_stop(est, cfg, cycle)
            if why:
                logger.info(f"Completeness criterion met — stopping early ({why})")
                break

            # --- Train GP ---
            if not cfg.use_gp:
                logger.info("GP disabled (gp.enabled = false) — candidates generated "
                            "without EI bias")
                suggestions = None
            elif len(db) >= 5:
                logger.info(f"Training GP on {len(db)} structures...")
                try:
                    gp.fit(db.records)
                    suggestions = maximize_ei(gp, db.records, cfg, rng)
                    gp_report(gp, suggestions, db.best_energy(), logger)
                    # Save GP suggestions for this cycle
                    _save_suggestions(suggestions, cycle, cfg.output_dir)
                except Exception as e:
                    logger.warning(f"GP training failed: {e} — using random generation")
                    suggestions = None
            else:
                logger.info("Not enough data for GP — random generation")
                suggestions = None

            # --- Generate new structures ---
            logger.info(f"Generating {cfg.structures_per_cycle} structures "
                        f"({'half biased' if suggestions else 'random'})...")
            n_ga = ga_slots(cfg.structures_per_cycle, bool(suggestions), cfg.ga_fraction)
            if n_ga:
                structs = _generate_with_ga(cfg, suggestions, n_ga, db, ga, logger)
            else:
                structs = generate_structures(cfg.molecule_file, cfg,
                                              cfg.structures_per_cycle,
                                              suggestions=suggestions, logger=logger)

            # Use top-N from database as additional seeds for this cycle
            pool_cifs = _export_pool(db, cfg, cycle)
            if pool_cifs:
                cfg_tmp = _config_with_seeds(cfg, pool_cifs)
                pool_structs = load_seeds(cfg_tmp, mol_size, logger)
                if pool_structs:
                    logger.info(f"Pool seeds: {len(pool_structs)} perturbations")
                    structs.extend(pool_structs[:cfg.structures_per_cycle // 4])

            # CH-pi
            structs = _apply_chpi(structs, mol_ring_info, ch_pairs, mol_size, cfg, logger)

            # Evaluate, the candidates written down first (CyclePlan)
            batch_start = sum(1 for r in db.records if r['cycle'] < cycle)
            plan = CyclePlan.create(cfg.output_dir, cycle, batch_start, structs)
            n_ok = _evaluate_batch(structs, cfg, backend, cycle=cycle,
                                   batch_start=batch_start,
                                   ref_bonds=ref_bonds, mol_size=mol_size,
                                   db=db, logger=logger, pool=pool, plan=plan)
            end_cycle(cycle, plan, n_ok, t0, best_now)

        # ====================================================================
        # Final summary
        # ====================================================================
        logger.info("=" * 60)
        logger.info("ACTIVE LEARNING COMPLETE")
        logger.info("=" * 60)
        logger.info(f"Total structures evaluated: {len(db)}")

        top5 = db.top_n(5)
        logger.info("Top 5 structures by energy:")
        logger.info(f"  {'#':>3} {'E(eV)':>14} {'rho':>8} {'beta':>8} "
                    f"{'V':>8} {'cycle':>6} {'SG':>9}  source")
        for rank, r in enumerate(top5, 1):
            logger.info(f"  {rank:>3} {r['energy']:>14.4f} {r['density']:>8.3f} "
                        f"{r['beta']:>8.1f} {r['volume']:>8.0f} "
                        f"{r['cycle']:>6} {_sg_transition(r):>9}  {r['source']}")

        _save_final_report(db, gp, cfg, fp_mol)
        logger.info(f"\nResults in: {cfg.output_dir}/")
        logger.info(f"Database:   {cfg.output_dir}/database.json")
        logger.info(f"Best CIF:   {top5[0]['cif_path']}")

    finally:
        # Each candidate already removes its own remote directory; this
        # takes away the per-run one, and says so if it could not.
        if pool is not None:
            pool.close()


# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------

def ga_slots(n: int, has_suggestions: bool, ga_fraction: float) -> int:
    """
    How many of a cycle's n structures the genetic operators breed
    (active_learning.ga_fraction): that share of the random part, which is
    n - n // 2 when the GP made suggestions and all n when it did not —
    the split generate_structures makes.
    """
    n_random = n - (n // 2 if has_suggestions else 0)
    return int(round(ga_fraction * n_random))


def _generate_with_ga(cfg: Config, suggestions, n_ga: int, db: CrystalDatabase,
                      ga: Dict, logger) -> List[Dict]:
    """
    A cycle's structures with n_ga of its random ones bred by the GA: the
    biased half exactly as without it, the random part short by n_ga, and the
    children of the best structures so far in their place. Children that
    cannot be made are replaced by random structures, so a cycle always asks
    the backend for as many candidates as it would have without the GA.
    """
    from .genetic import bach_children
    n = cfg.structures_per_cycle
    n_random = n - (n // 2 if suggestions else 0) - n_ga
    structs = generate_structures(cfg.molecule_file, cfg, n, suggestions=suggestions,
                                  logger=logger, n_random=n_random)
    logger.info(f"  GA: breeding {n_ga} of the {n_random + n_ga} random structures "
                f"(active_learning.ga_fraction = {cfg.ga_fraction:g})")
    children = bach_children(db.records, n_ga, ga['mol'], cfg, ga['rng'], logger)
    if len(children) < n_ga:
        short = n_ga - len(children)
        logger.info(f"  GA: {short} child(ren) short — filled with random structures")
        children += generate_structures(cfg.molecule_file, cfg, short,
                                        suggestions=None, logger=logger)
    return structs + children


def _reconstruct_resume_state(db: CrystalDatabase, start_cycle: int,
                              threshold: float = 1e-4):
    """
    Rebuild the early-stopping state (best_energy_prev, no_improve_count) as if
    the main loop had run uninterrupted up to (but not including) start_cycle.

    Mirrors the loop exactly: at cycle c the loop compares
        best_now = best energy over records with cycle <= c-1
    against best_energy_prev (the previous cycle's best_now, i.e. cycle <= c-2),
    incrementing no_improve_count when they match within threshold (eV per
    cell, active_learning.improvement_threshold) and resetting it
    otherwise. Replaying that here makes a resumed run converge identically to
    one that was never interrupted.
    """
    def cumbest(c):
        vals = [r['energy'] for r in db.records if r['cycle'] <= c]
        return min(vals) if vals else None

    no_improve = 0
    prev = None
    for c in range(1, start_cycle):
        best_now = cumbest(c - 1)
        if prev is not None and best_now is not None:
            if abs(best_now - prev) < threshold:
                no_improve += 1
            else:
                no_improve = 0
        prev = best_now
    return prev, no_improve


def _save_suggestions(suggestions, cycle, output_dir):
    path = os.path.join(output_dir, f"cycle{cycle:03d}_suggestions.json")
    with open(path, 'w') as f:
        json.dump(suggestions, f, indent=2)


def _export_pool(db: CrystalDatabase, cfg: Config, cycle: int) -> List[str]:
    """Export top pool_size CIF files from the database for use as seeds."""
    top = db.top_n(cfg.pool_size)
    pool_dir = os.path.join(cfg.output_dir, f"pool_cycle{cycle:03d}")
    os.makedirs(pool_dir, exist_ok=True)
    cif_paths = []
    for r in top:
        if os.path.exists(r['cif_path']):
            dst = os.path.join(pool_dir, os.path.basename(r['cif_path']))
            shutil.copy(r['cif_path'], dst)
            cif_paths.append(dst)
    return cif_paths


def _config_with_seeds(cfg: Config, seed_cifs: List[str]) -> Config:
    """Create a temporary config copy pointing to a specific set of seed files."""
    import copy, tempfile
    tmp_cfg = copy.deepcopy(cfg)
    # Write seed paths to a temporary folder by symlinking
    tmp_dir = tempfile.mkdtemp(prefix="cryal_pool_")
    for cif in seed_cifs:
        dst = os.path.join(tmp_dir, os.path.basename(cif))
        shutil.copy(cif, dst)
    tmp_cfg.seeds_folder              = tmp_dir
    tmp_cfg.use_seeds_folder          = True
    tmp_cfg.num_perturbations_per_seed = max(2, cfg.num_perturbations_per_seed // 3)
    return tmp_cfg


def _save_cycle_report(db: CrystalDatabase, cycle: int, output_dir: str):
    """Save a JSON summary of the current cycle's results."""
    report = {
        'cycle':           cycle,
        'total_evaluated': len(db),
        'best_energy':     db.best_energy(),
        'best_record':     db.best_record(),
        'density_stats':   _stats([r['density'] for r in db.records]),
        'beta_stats':      _stats([r['beta'] for r in db.records]),
        'energy_stats':    _stats([r['energy'] for r in db.records]),
    }
    path = os.path.join(output_dir, f"cycle{cycle:03d}_report.json")
    with open(path, 'w') as f:
        json.dump(report, f, indent=2)


def _save_final_report(db: CrystalDatabase, gp: GPSurrogate, cfg: Config, mol=None):
    """Save the final JSON report."""
    report = {
        'total_evaluated':  len(db),
        'completeness':     assess(db.records, cfg, mol) if db.records else None,
        'num_cycles_run':   max(r['cycle'] for r in db.records) if db.records else 0,
        'best_energy':      db.best_energy(),
        'top_10':           db.top_n(10),
        'gp_feature_importance': gp.feature_importance() if gp.gp else None,
        'config': {
            'molecule':   cfg.molecule_file,
            'Z':          cfg.Z,
            'density_min': cfg.density_min,
            'density_max': cfg.density_max,
            'space_groups': cfg.space_groups,
            'sg_weights':   cfg.sg_weights,
            'beta_distribution': cfg.beta_distribution,
        }
    }
    path = os.path.join(cfg.output_dir, "final_report.json")
    with open(path, 'w') as f:
        json.dump(report, f, indent=2)


def _stats(values):
    if not values:
        return {}
    arr = np.array(values)
    return {'min': float(arr.min()), 'max': float(arr.max()),
            'mean': float(arr.mean()), 'median': float(np.median(arr))}
