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
levels.py — relax every candidate through several levels of theory in turn.

Selected by writing [[level]] tables in cryal.toml instead of [backend]:

    [[level]]
    name   = "small"
    engine = "lammps_mace"
    [level.lammps]
    input = "in_small.lammps"

    [[level]]
    name   = "medium"
    engine = "lammps_mace"
    [level.lammps]
    input = "in_medium_minimize.lammps"

The levels run in the order they are written. Each starts from the geometry
the one before it ended with, every candidate goes through all of them, and
the energy that counts — the one the surrogate learns from, the stopping rule
compares and the ranking sorts by — is the last level's. The energies of all
levels are kept in the record as `level_energies`.

Each level is a whole backend configuration of its own: an engine, its table
([level.lammps], [level.ase], [level.uma] or [level.nvalchemi]),
[level.relaxation] for the in-process engines, and energy_sanity_max, which
depends on the zero of energy of that level's method. Nothing is inherited
from one level to another; what a level does not set takes the engine's
default (cryal.config.level_config).

After every level the same checks as a single-backend run apply: the energy
bound of that level, and molecular integrity. A candidate that fails a level
is discarded there, and the reason names the level, so a molecule broken by a
cheap level never reaches an expensive one.

Whether the machines can run every level (a second model in GPU memory, a DFT
code on a worker's PATH) is the user's to check: CrYAL validates each level's
configuration and warns about missing programs, and that is all.
"""

import os

from . import register
from .base import EnergyBackend, level_dir
from ..utils import check_bond_integrity


class LevelBudget:
    """The step-budget tallies of every level, reported level by level."""

    def __init__(self, parts):
        self.parts = parts          # [(label, budget or None)]

    def merge(self, other: dict):
        for (_, budget), theirs in zip(self.parts, (other or {}).get("levels", [])):
            if budget is not None and theirs:
                budget.merge(theirs)

    def as_dict(self) -> dict:
        return {"levels": [b.as_dict() if b is not None else None
                           for _, b in self.parts]}

    def reset(self):
        for _, budget in self.parts:
            if budget is not None:
                budget.reset()

    def report(self):
        """(log level, message) for the end of a cycle, one line per level that
        has something to say; None if none has."""
        lines, level = [], None
        for label, budget in self.parts:
            r = budget.report() if budget is not None else None
            if r:
                level = r[0] if level is None else max(level, r[0])
                lines.append(f"  {label}: {r[1].strip()}")
        return (level, "\n".join(lines)) if lines else None


@register
class LevelledBackend(EnergyBackend):
    """A chain of backends, one per [[level]], applied in order."""

    name = "levels"

    def __init__(self, cfg, logger=None):
        super().__init__(cfg, logger)
        from . import get_backend
        from ..config import level_config
        self.levels = [(lv["name"], get_backend(level_config(cfg, i), logger))
                       for i, lv in enumerate(cfg.levels)]
        # Backends that report what model ran (mlip_worker) file it under
        # their level's name.
        for name, b in self.levels:
            if hasattr(b, "label"):
                b.label = name
        # The chain is no safer to run twice in one process than its least
        # safe level, and it is batched as soon as one level is.
        self.thread_safe = all(b.thread_safe for _, b in self.levels)
        self.batched = any(b.batched for _, b in self.levels)
        self.honours_local_gpus = all(b.honours_local_gpus for _, b in self.levels)
        # The outer bound cryal.parallel puts on one remote candidate.
        self.timeout = sum(int(getattr(b, "timeout", 1800)) for _, b in self.levels)
        budgets = [(self._label(k, name), b.relaxation_budget())
                   for k, (name, b) in enumerate(self.levels, 1)]
        self._budget = (LevelBudget(budgets)
                        if any(b is not None for _, b in budgets) else None)

    @staticmethod
    def _label(k, name):
        return f"level {k} ({name})"

    # -- configuration ------------------------------------------------------

    @classmethod
    def _each(cls, cfg):
        """(k, name, backend class, level configuration) for every level."""
        from . import backend_class
        from ..config import level_config
        for i, lv in enumerate(cfg.levels):
            sub = backend_class(lv["set"]["energy_backend"])
            if sub is cls:
                raise ValueError(f"level {i + 1} ({lv['name']}): a level cannot "
                                 "itself be a chain of levels")
            yield i + 1, lv["name"], sub, level_config(cfg, i)

    @classmethod
    def validate_config(cls, cfg):
        if not getattr(cfg, "levels", None):
            raise ValueError('backend.engine = "levels" is what [[level]] tables '
                             'select; write the levels as [[level]] tables instead')
        for k, name, sub, sub_cfg in cls._each(cfg):
            try:
                sub.validate_config(sub_cfg)
            except Exception as exc:
                raise type(exc)(f"{cls._label(k, name)}: {exc}") from exc

    @classmethod
    def job_files(cls, cfg) -> dict:
        """Every level's files, keyed 'level<k>:<attribute>'.

        cryal.parallel ships each under a name of its own and points that
        level's configuration at it (see parallel.remote_job_paths), so two
        levels with input scripts of the same file name do not collide.
        """
        out = {}
        for k, _, sub, sub_cfg in cls._each(cfg):
            for attr, path in (sub.job_files(sub_cfg) or {}).items():
                out[f"level{k}:{attr}"] = path
        return out

    @classmethod
    def required_commands(cls, cfg) -> list:
        out = []
        for _, _, sub, sub_cfg in cls._each(cfg):
            for c in sub.required_commands(sub_cfg) or []:
                if c not in out:
                    out.append(c)
        return out

    @classmethod
    def is_batched(cls, cfg) -> bool:
        return any(sub.is_batched(sub_cfg) if hasattr(sub, "is_batched")
                   else getattr(sub, "batched", False)
                   for _, _, sub, sub_cfg in cls._each(cfg))

    @classmethod
    def gpu_choosers(cls, cfg):
        """(levels that can, levels that cannot) be put on a GPU per slot."""
        can, cannot = [], []
        for k, name, sub, _ in cls._each(cfg):
            (can if getattr(sub, "honours_local_gpus", False) else cannot).append(
                f"level {k} ({name}, {sub.name})")
        return can, cannot

    def relaxation_budget(self):
        return self._budget

    def warnings(self) -> list:
        return [f"{self._label(k, name)}: {w}"
                for k, (name, b) in enumerate(self.levels, 1) for w in b.warnings()]

    def describe(self) -> str:
        n = len(self.levels)
        return f"{n} levels, in this order:" + "".join(
            f"\n    level {k}/{n}: {name} — {b.describe()}"
            for k, (name, b) in enumerate(self.levels, 1))

    def batch_size(self) -> int:
        # The smallest batch any batched level takes, so that none is handed
        # more structures than it was configured to hold at once.
        sizes = [b.batch_size() for _, b in self.levels if b.batched]
        return min(sizes) if sizes else 1

    # -- relaxation -----------------------------------------------------------

    def relax(self, atoms, step_dir: str, logger=None):
        # The chain checks each level's result before starting the next, which
        # needs the reference bonds that relax() is not given: evaluate() and
        # evaluate_batch() are its entry points.
        raise NotImplementedError("a chain of levels is run through evaluate()")

    def _level_result(self, k, name, sub, result, ref_bonds, mol_size):
        """One level's result after that level's own checks."""
        relaxed, energy, why = sub._check(result, ref_bonds, mol_size)
        if relaxed is None:
            return None, None, f"{self._label(k, name)}: {why}"
        return relaxed, energy, None

    @staticmethod
    def _finish(atoms, energies, identities=None):
        out = atoms.copy()
        out.info["level_energies"] = [float(e) for e in energies]
        out.info.pop("mlip_identity", None)
        if identities:
            out.info["mlip_identity"] = dict(identities)
        return out, energies[-1]

    def evaluate(self, atoms, step_dir: str, ref_bonds, mol_size: int, logger=None):
        """Gate once, then relax and check level by level.

        This replaces EnergyBackend.evaluate() — the one backend that does —
        because the checks run after every level, not once at the end.
        """
        logger = logger or self.logger
        os.makedirs(step_dir, exist_ok=True)
        self.note_rejection(None)
        if not check_bond_integrity(atoms):
            return self._reject(logger, "rejected before relaxation — atomic "
                                        "overlap < 0.8 Å (would explode)")
        current, energies, idents = atoms, [], {}
        for k, (name, sub) in enumerate(self.levels, 1):
            here = level_dir(step_dir, k, name)
            os.makedirs(here, exist_ok=True)
            sub.note_rejection(None)
            relaxed, energy = sub.relax(current, here, logger=logger)
            reason = (None if relaxed is not None and energy is not None
                      else sub.last_rejection or "the relaxation produced no energy")
            relaxed, energy, why = self._level_result(
                k, name, sub, (relaxed, energy, reason), ref_bonds, mol_size)
            if relaxed is None:
                return self._reject(logger, why)
            if logger:
                logger.debug(f"  {self._label(k, name)}: E = {energy:.6f} eV")
            idents.update(relaxed.info.get("mlip_identity") or {})
            current = relaxed
            energies.append(energy)
        return self._finish(current, energies, idents)

    def evaluate_batch(self, atoms_list, step_dirs, ref_bonds, mol_size: int,
                       logger=None):
        """The whole batch through level 1, the survivors through level 2, ...

        Each level relaxes the structures still standing in one relax_batch()
        call, so a batched level (nvalchemi) gets them together.
        """
        logger = logger or self.logger
        results = [None] * len(atoms_list)
        current, energies, idents = {}, {}, {}
        for i, (atoms, step_dir) in enumerate(zip(atoms_list, step_dirs)):
            os.makedirs(step_dir, exist_ok=True)
            if not check_bond_integrity(atoms):
                results[i] = (None, None, "rejected before relaxation — atomic "
                                          "overlap < 0.8 Å (would explode)")
            else:
                current[i], energies[i], idents[i] = atoms, [], {}
        for k, (name, sub) in enumerate(self.levels, 1):
            todo = sorted(current)
            if not todo:
                break
            dirs = [level_dir(step_dirs[i], k, name) for i in todo]
            for d in dirs:
                os.makedirs(d, exist_ok=True)
            if logger:
                logger.info(f"  {self._label(k, name)}: relaxing {len(todo)} structure(s)")
            out = sub.relax_batch([current[i] for i in todo], dirs, logger=logger)
            for i, r in zip(todo, out):
                relaxed, energy, why = self._level_result(k, name, sub, r,
                                                          ref_bonds, mol_size)
                if relaxed is None:
                    results[i] = (None, None, why)
                    del current[i]
                else:
                    idents[i].update(relaxed.info.get("mlip_identity") or {})
                    current[i] = relaxed
                    energies[i].append(energy)
        for i, atoms in current.items():
            relaxed, energy = self._finish(atoms, energies[i], idents[i])
            results[i] = (relaxed, energy, None)
        return results

