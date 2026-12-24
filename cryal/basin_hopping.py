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
basin_hopping.py — basin hopping over molecular crystals
(`general.algorithm = "basin_hopping"`).

Basin hopping (Wales and Doye, 1997) walks from one relaxed minimum to the
next: perturb the current structure, relax it, and move there by the
Metropolis rule at a fictitious temperature. It is the undirected reference
for BACH, which the README calls basin hopping with jumps directed by a
surrogate; this is the same walk with the jumps left to chance.

Walkers
=======
One chain evaluates one candidate at a time, and a cycle's candidates are
relaxed together — on several machines with [parallel]. So `walkers` chains
run side by side, started from the `walkers` lowest-energy distinct
structures of cycle 0, and each cycle every walker makes its share of the
structures_per_cycle trial moves from its current minimum. When the cycle is
evaluated, each walker looks at its best trial and moves there if

    dE = (E_trial - E_current) / Z  <=  0,   or   u < exp(-dE / kT),

with u uniform in [0, 1) and kT = `temperature` in eV per molecule
(0.01 eV ≈ 1 kJ/mol). Taking the best of several trials is the batched form
of the walk; with one trial per walker it is the textbook one.

Moves are the GA's mutations (cryal/genetic.py), from one parent: strain of
the cell at constant volume, rotation and translation of some molecules,
chosen at random by `moves` weight. Children go through the same repair —
push rigid molecules apart, stretch a cell a molecule meets itself in,
expand — before they are relaxed like any other candidate. A child that still
clashes is drawn again with the same move, so the moves made keep the `moves`
weights; another move is drawn only when one cannot be built at all.

QR-BH options
=============
Three options from quasi-random basin hopping (Yang and Day, J. Chem. Theory
Comput. 2021, 17, 1988, doi 10.1021/acs.jctc.0c01101), all off by default:

  keep_symmetry      moves on the independent molecule, the cell rebuilt by
                     the space group (cryal/ga_symmetry.py), for a walker whose
                     minimum has Z' = 1 in a general position; the P1 moves
                     otherwise. Trials are hop_<move>_sym, with their group.
  prune              a trajectory that accepts a minimum an older trajectory of
                     another walker already visited is cut: no evaluations
                     are spent walking a basin someone has walked. A walker
                     returning to its own history is not cut, and of two
                     trajectories that meet, the older is kept.
  trajectory_length  every trajectory is cut after this many cycles: many
                     short trajectories, which Yang and Day found best.

A cut walker restarts: in the next cycle its share of trials are fresh
structures from the generator (hop_restart), and the lowest of them, relaxed,
is accepted without the Metropolis test as the start of its new trajectory.
Yang and Day restart from a new quasi-random (Sobol) structure; CrYAL's
generator places molecules through PyXtal, whose random draws cannot be fed a
Sobol sequence, so the restarts are random.

State
=====
All of it is in the database: a trial's record carries its `walker`, its
`parents` (the walker's minimum it was made from) and, once the cycle is
settled, `accepted`; a minimum where a trajectory was cut carries `cut`, the
reason. A walker is at its last accepted record, or at its starting
structure; an accepted hop_restart record starts a new trajectory. So resuming needs nothing else, and a cycle interrupted
after its trials were evaluated but before they were settled is settled
when the run resumes.
"""

from typing import Dict, List

import numpy as np
from ase.io import read

from .config import BH_MOVES, Config
from .genetic import (MAX_ATTEMPTS, distinct_lowest, duplicate_settings,
                      load_parents, realize, rotate, same_structure, strain, translate)
from .search import Strategy, run_search
from .structure_gen import generate_structures


def accept(dE: float, kT: float, u: float) -> bool:
    """Metropolis: downhill always, uphill with probability exp(-dE / kT)."""
    if dE <= 0:
        return True
    if kT <= 0:
        return False
    return u < np.exp(-dE / kT)


def starting_points(records: List[Dict], cfg: Config, mol=None) -> List[Dict]:
    """The walkers' starting structures: cycle 0's lowest distinct ones."""
    return distinct_lowest([r for r in records if r['cycle'] == 0], cfg.bh_walkers,
                           cfg, mol)


def history(records: List[Dict], cfg: Config, mol=None,
            before_cycle=None) -> Dict[int, List[Dict]]:
    """
    Each walker's trajectories, oldest first, over the cycles before
    `before_cycle` (all, if not given): [{'start': record, 'visited': [...]}].
    A trajectory starts at the walker's starting structure or at an accepted
    hop_restart record, and visits its start and every record the walker
    accepted after it.
    """
    hist = {w: [{'start': r, 'visited': [r]}]
            for w, r in enumerate(starting_points(records, cfg, mol))}
    for r in sorted(records, key=lambda r: r['id']):
        w = r.get('walker')
        if not r.get('accepted') or w not in hist:
            continue
        if before_cycle is not None and r['cycle'] >= before_cycle:
            continue
        if r.get('source') == 'hop_restart':
            hist[w].append({'start': r, 'visited': [r]})
        else:
            hist[w][-1]['visited'].append(r)
    return hist


def positions(records: List[Dict], cfg: Config, mol=None,
              before_cycle=None) -> Dict[int, Dict]:
    """
    Where each walker is: its last accepted record (of the cycles before
    `before_cycle`, if given), or its starting structure.
    """
    return {w: trajs[-1]['visited'][-1]
            for w, trajs in history(records, cfg, mol, before_cycle).items()}


def cut_reason(w: int, hist: Dict[int, List[Dict]], cycle: int, cfg: Config,
               mol=None):
    """
    Why walker w's trajectory ends after `cycle`, or None: it has run
    trajectory_length cycles, or (prune) the minimum it accepted in this cycle
    is one an older trajectory of another walker visited.
    """
    T = hist[w][-1]
    pos = T['visited'][-1]
    if pos.get('cut'):
        return None
    if cfg.bh_trajectory_length and cycle - T['start']['cycle'] >= cfg.bh_trajectory_length:
        return f"its trajectory ran {cfg.bh_trajectory_length} cycle(s)"
    if cfg.bh_prune and pos['cycle'] == cycle:
        for v, trajs in hist.items():
            if v == w:
                continue
            for U in trajs:
                if U['start']['id'] >= T['start']['id']:
                    continue                    # only older trajectories count
                for x in U['visited']:
                    if same_structure(pos, x, cfg, mol):
                        return (f"it reached record {x['id']}, visited by walker {v}'s "
                                "older trajectory")
    return None


def shares(n: int, walkers: int, cycle: int) -> List[int]:
    """n trials over the walkers, as evenly as can be; the remainder rotates."""
    base, extra = divmod(n, walkers)
    return [base + ((w - cycle) % walkers < extra) for w in range(walkers)]


class BasinHopping(Strategy):

    name = "basin_hopping"
    title = "basin hopping"

    def start(self, ctx):
        # A cycle whose trials were evaluated but not settled: the run
        # stopped between the two. Settle it now, before anything moves on.
        # A cycle being completed (search.run_search) is left alone: it is
        # settled once all its trials are in.
        pending = sorted({r['cycle'] for r in ctx.db.records
                          if 'walker' in r and 'accepted' not in r
                          and r['cycle'] != getattr(ctx, 'unfinished_cycle', None)})
        for cycle in pending:
            ctx.logger.info(f"Settling cycle {cycle}, evaluated before the run stopped")
            self.settle(ctx, cycle)

    def propose(self, ctx, cycle):
        cfg, logger, rng = ctx.cfg, ctx.logger, ctx.rng
        n = cfg.structures_per_cycle
        here = positions(ctx.db.records, cfg, ctx.mol)
        restart = [w for w in sorted(here) if here[w].get('cut')]
        moving = {w: r for w, r in here.items() if w not in restart}
        genomes = load_parents(list(moving.values()), ctx.mol, logger)
        walkers = [w for w in sorted(moving) if moving[w]['id'] in genomes]
        out: List[Dict] = []
        all_walkers = sorted(set(walkers) | set(restart))
        quota = dict(zip(all_walkers, shares(n, len(all_walkers), cycle))) if all_walkers else {}
        if restart:
            logger.info(f"  basin hopping: restarting walker(s) {restart} from fresh structures")
            for w in restart:
                if not quota.get(w):
                    continue
                for s in generate_structures(cfg.molecule_file, cfg, quota[w],
                                             suggestions=None, logger=logger):
                    s.update(source='hop_restart', parents=[], walker=w)
                    out.append(s)
        sym = {}
        if cfg.bh_keep_symmetry and walkers:
            from .ga_symmetry import symmetric_parent
            for w in walkers:
                try:
                    sym[w] = symmetric_parent(read(here[w]['cif_path']), ctx.mol, cfg.Z)
                except Exception:
                    sym[w] = None
            logger.info(f"  basin hopping: {sum(v is not None for v in sym.values())}"
                        f"/{len(walkers)} walkers move with symmetry (Z' = 1)")
        if walkers:
            names = [m for m in BH_MOVES if cfg.bh_moves[m] > 0]
            p = np.array([cfg.bh_moves[m] for m in names])
            p /= p.sum()
            energies = [here[w]['energy'] for w in walkers]
            logger.info(f"Walkers: {len(walkers)} at E in [{min(energies):.4f}, "
                        f"{max(energies):.4f}] eV")
            failed: Dict[str, int] = {}
            given_up: Dict[str, int] = {}
            for w in walkers:
                parent = here[w]
                for _ in range(quota[w]):
                    # The move is drawn once and tried until a child of it can
                    # be built. Drawing it again at every failure would leave
                    # the walk the moves that clash least, not the `moves`
                    # weights. Only a move that never fits gives way to
                    # another, drawn from what is left.
                    left, weights = list(names), p.copy()
                    while left:
                        i = rng.choice(len(left), p=weights / weights.sum())
                        move = left.pop(i)
                        weights = np.delete(weights, i)
                        s = self.trial(move, genomes[parent['id']], sym.get(w), ctx, failed)
                        if s is not None:
                            s.update(parents=[parent['id']], walker=w)
                            out.append(s)
                            break
                        given_up[move] = given_up.get(move, 0) + 1
            if given_up:
                logger.warning("  basin hopping: "
                               + ", ".join(f"{m} x{c}" for m, c in given_up.items())
                               + f" could not be built in {MAX_ATTEMPTS} attempts; "
                               "another move was tried")
            if failed and len(out) < n:
                logger.warning(f"  basin hopping: {n - len(out)} trial(s) not made ("
                               + ", ".join(f"{r} x{c}" for r, c in failed.items()) + ")")
        if len(out) < n:
            # No walker could move (nothing readable to start from), or some
            # trials could not be made: the budget is spent on random
            # structures, which belong to no walker.
            out += generate_structures(cfg.molecule_file, cfg, n - len(out),
                                       suggestions=None, logger=logger)
        return out

    def trial(self, move, g, sym, ctx, failed):
        """
        One trial structure made by `move` from genome g (or from the
        symmetric description `sym`), in at most MAX_ATTEMPTS draws; None if
        none could be built. `failed` counts why.
        """
        cfg, rng = ctx.cfg, ctx.rng
        for _ in range(MAX_ATTEMPTS):
            source, group = f'hop_{move}', None
            if sym is not None:
                from . import ga_symmetry as S
                if move == "strain":
                    sc = S.sym_strain(sym, cfg.bh_strain_sigma, rng)
                elif move == "rotation":
                    sc = S.sym_rotate(sym, cfg.bh_max_rotation, rng)
                else:
                    sc = S.sym_translate(sym, cfg.bh_max_translation, rng)
                atoms, why = S.realize_symmetric(sc, ctx.mol, cfg)
                source, group = f'hop_{move}_sym', sc.space_group
                why = f"sym_{why}" if why else why
            else:
                if move == "strain":
                    child = strain(g, cfg.bh_strain_sigma, rng)
                elif move == "rotation":
                    child = rotate(g, cfg.bh_fraction_mutated, cfg.bh_max_rotation, rng)
                else:
                    child = translate(g, cfg.bh_fraction_mutated,
                                      cfg.bh_max_translation, rng)
                atoms, why = realize(child, ctx.mol, cfg)
            if atoms is not None:
                return {'atoms': atoms, 'space_group': group, 'source': source}
            failed[why] = failed.get(why, 0) + 1
        return None

    def after_cycle(self, ctx, cycle):
        self.settle(ctx, cycle)

    def settle(self, ctx, cycle):
        """Each walker of `cycle` moves to its best trial, or stays, by Metropolis."""
        cfg, db = ctx.cfg, ctx.db
        trials = [r for r in db.records if r['cycle'] == cycle and 'walker' in r]
        if not trials or all('accepted' in r for r in trials):
            # Nothing to settle, or settled already: a run that stopped after
            # settling a cycle and before closing it closes it again on resume,
            # and must not draw its Metropolis tests a second time.
            return
        here = positions(db.records, cfg, ctx.mol, before_cycle=cycle)
        moved = 0
        walkers = sorted({r['walker'] for r in trials})
        for w in walkers:
            group = [r for r in trials if r['walker'] == w]
            best = min(group, key=lambda r: r['energy'])
            current = here.get(w)
            # A restart is the start of a new trajectory, taken as it comes.
            restarting = all(r.get('source') == 'hop_restart' for r in group)
            ok = True if (current is None or restarting) else accept(
                (best['energy'] - current['energy']) / cfg.Z, cfg.bh_temperature,
                ctx.rng.random())
            for r in group:
                r['accepted'] = bool(ok and r is best)
            moved += ok
        cuts = []
        if cfg.bh_prune or cfg.bh_trajectory_length:
            hist = history(db.records, cfg, ctx.mol, before_cycle=cycle + 1)
            for w in sorted(hist):
                why = cut_reason(w, hist, cycle, cfg, ctx.mol)
                if why:
                    hist[w][-1]['visited'][-1]['cut'] = why
                    cuts.append(f"walker {w}: {why}")
        db.save()
        ctx.logger.info(f"  basin hopping: {moved}/{len(walkers)} walkers moved "
                        f"(kT = {cfg.bh_temperature:g} eV/molecule)")
        for c in cuts:
            ctx.logger.info(f"  basin hopping: cut {c}; it restarts next cycle")

    def settings(self, cfg):
        return {
            'walkers':          cfg.bh_walkers,
            'temperature':      cfg.bh_temperature,
            'moves':            cfg.bh_moves,
            'strain_sigma':     cfg.bh_strain_sigma,
            'max_rotation':     cfg.bh_max_rotation,
            'max_translation':  cfg.bh_max_translation,
            'fraction_mutated': cfg.bh_fraction_mutated,
            'keep_symmetry':    cfg.bh_keep_symmetry,
            'prune':            cfg.bh_prune,
            'trajectory_length': cfg.bh_trajectory_length,
            'duplicates':       duplicate_settings(cfg),
        }


def run(cfg: Config):
    """Execute basin hopping (cryal/search.py runs the loop)."""
    run_search(cfg, BasinHopping())
