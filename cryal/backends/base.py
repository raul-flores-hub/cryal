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
base.py — the contract every energy backend honours.

A backend turns a candidate structure into a relaxed structure and a total
energy. The active-learning loop knows nothing else about it: the surrogate
consumes only cell parameters, density and energy, so any engine that can
relax a periodic molecular crystal can stand in here.

Subclasses implement one method, relax(). Everything that must happen around
it — and that we learned the hard way must happen — lives in evaluate(), which
is not meant to be overridden:

  1. the pre-relaxation integrity gate, which rejects structures carrying
     sub-Angstrom atomic overlaps before any expensive engine is started;
  2. a sanity bound on the returned energy;
  3. the molecular-integrity check, which rejects relaxations that formed or
     broke covalent bonds.

Step 1 is the one worth insisting on. Overlapping atoms make a machine-learned
potential produce forces of order 1e5 eV/A; the minimizer cannot escape them
and the run dies minutes later with an error that points at the relaxation
instead of at the geometry. Catching it here costs 5 s per bad structure
instead of ~5 min, and every backend inherits that for free.

A rejection is a verdict and not an error — the search goes on — but "FAILED"
on its own does not separate a structure that was never going to work from a
setting that was too tight, and those call for opposite reactions. So every
rejection also records why, in `last_rejection`, and cryal.parallel hands the
worker's reason back so a distributed run reads like a local one.
"""

import os
import re
import threading
from abc import ABC, abstractmethod
from contextlib import contextmanager

import numpy as np
from ase.io import read
from ase.neighborlist import NeighborList, natural_cutoffs

from ..utils import check_bond_integrity


# ---------------------------------------------------------------------------
# Molecular integrity (backend-independent)
# ---------------------------------------------------------------------------

def get_reference_bonds(mol_file: str, max_ratio: float = 2.0):
    """
    Detect all covalent bonds in the isolated molecule and compute their
    maximum allowed length (used for integrity checks after relaxation).

    Returns list of (i, j, max_allowed_distance, bonded).

    The pairs are those of ASE's NeighborList at its default skin of 0.3 Å,
    which the published runs used: besides the covalent bonds they hold the
    1,3 pairs (the 2.41 Å meta C...C of benzene), and the "stretch" check
    limits those too. `bonded` marks the covalent bonds proper (natural
    cutoffs × 1.2, no skin); the "graph" check compares only those.
    """
    mol = read(mol_file)
    cutoffs = natural_cutoffs(mol, mult=1.2)
    nl = NeighborList(cutoffs, self_interaction=False, bothways=False)
    nl.update(mol)
    tight = NeighborList(cutoffs, self_interaction=False, bothways=True, skin=0.0)
    tight.update(mol)

    bonds = []
    for i in range(len(mol)):
        nbrs, offsets = nl.get_neighbors(i)
        for j, offset in zip(nbrs, offsets):
            if j > i:
                pos_j = mol.positions[j] + np.dot(offset, mol.cell.array)
                d = np.linalg.norm(pos_j - mol.positions[i])
                # max_allowed = max_ratio × (sum of covalent radii)
                max_d = (cutoffs[i] + cutoffs[j]) * max_ratio / 1.2
                bonds.append((i, j, max_d, bool(j in tight.get_neighbors(i)[0])))
    return bonds


INTEGRITY_MODES = ("graph", "stretch")


def integrity_problem(atoms, mol_size: int, ref_bonds, mode: str = "stretch"):
    """
    Why the relaxed crystal no longer holds the molecule, or None if it does.

    The atoms are taken molecule by molecule, mol_size at a time, in the order
    of the molecule file; ref_bonds are get_reference_bonds()' (i, j, max_d,
    bonded). A pair given without `bonded` counts as a bond.

    mode "stretch" (CrYAL ≤ 1.1, the published runs): a reference bond longer
    than its max_d (max_bond_ratio × the sum of covalent radii, 2.0 by default)
    is broken. Nothing else is looked at: a ring can open with its C–C at
    2.1–2.9 Å, a ring can close or an H can move to another atom, and the
    molecule still passes.

    mode "graph": the bonds of the crystal (natural cutoffs × 1.2, periodic) must
    be exactly the molecule's, once per molecule. A missing bond, a new one
    (inside a molecule or between two) or a hydrogen on another atom all fail.
    In 16 213 relaxations of a 22-system benchmark, with LAMMPS and with
    nvalchemi, all accepted by "stretch", 173 (1.1 %) fail here: closed and
    opened rings, fused molecules and hydrogens on another atom, none a short
    contact taken for a bond. One, with four isomerized TCNQ molecules, was
    71 kJ/mol per molecule below everything else in its search.
    """
    if not ref_bonds or mol_size is None:
        return None
    n_mol = len(atoms) // mol_size
    if mode == "stretch":
        for m in range(n_mol):
            offset = m * mol_size
            for i, j, max_d, *_ in ref_bonds:
                if atoms.get_distance(offset + i, offset + j, mic=True) > max_d:
                    return "a covalent bond broke"
        return None
    if mode != "graph":
        raise ValueError(f"unknown integrity mode {mode!r}; use one of {INTEGRITY_MODES}")
    nl = NeighborList(natural_cutoffs(atoms, mult=1.2), self_interaction=False,
                      bothways=False, skin=0.0)
    nl.update(atoms)
    got = {}
    for i in range(len(atoms)):
        for j in nl.get_neighbors(i)[0]:
            key = (min(i, j), max(i, j))
            got[key] = got.get(key, 0) + 1          # a bond to an image counts again
    want = {(m * mol_size + min(b[0], b[1]), m * mol_size + max(b[0], b[1])): 1
            for m in range(n_mol) for b in ref_bonds if len(b) < 4 or b[3]}
    broken = sum(max(n - got.get(k, 0), 0) for k, n in want.items())
    new = sum(max(n - want.get(k, 0), 0) for k, n in got.items())
    if broken or new:
        return f"bonds changed: {broken} broken, {new} new"
    return None


def check_molecular_integrity(atoms, mol_size: int, ref_bonds, mode: str = "stretch") -> bool:
    """True if the relaxed crystal still holds the molecule (see integrity_problem)."""
    return integrity_problem(atoms, mol_size, ref_bonds, mode) is None


# ---------------------------------------------------------------------------
# Which GPU a local slot's relaxations run on ([parallel] local_gpus)
# ---------------------------------------------------------------------------

_GPU = threading.local()


@contextmanager
def assigned_gpu(device):
    """Run the relaxations started in this thread on `device` (None: no choice).

    cryal.parallel wraps each local slot's evaluation in this. It is a thread
    property, not a backend one, so it reaches every backend the evaluation
    goes through, the levels of a [[level]] chain included.
    """
    before = getattr(_GPU, "device", None)
    _GPU.device = None if device is None else str(device)
    try:
        yield
    finally:
        _GPU.device = before


def gpu_env(env: dict) -> dict:
    """`env` for a subprocess, pinned to this thread's GPU when it has one.

    The value goes to CUDA_VISIBLE_DEVICES as written in [parallel]
    local_gpus: a number as nvidia-smi counts them, or a GPU UUID.
    """
    device = getattr(_GPU, "device", None)
    if device is not None:
        env["CUDA_VISIBLE_DEVICES"] = device
    return env


# ---------------------------------------------------------------------------
# Where each level of a multi-level relaxation works
# ---------------------------------------------------------------------------

_LEVEL_DIR = re.compile(r"^level\d+_")


def level_dir(step_dir: str, k: int, name: str) -> str:
    """The directory level k (1-based) of a [[level]] scheme works in.

    Inside the candidate's own step directory, so that a remote worker's
    task directory holds everything its candidate produced, and is fetched
    and cleaned up as one.
    """
    return os.path.join(step_dir, f"level{k}_{name}")


def split_level_dir(path: str):
    """(candidate step directory, level tag or None) of a working directory.

    A batched backend names each structure of its batch after its directory,
    and under a [[level]] scheme every candidate's directory for one level has
    the same last component. This recovers the candidate's own name.
    """
    path = os.path.normpath(path)
    base = os.path.basename(path)
    if _LEVEL_DIR.match(base):
        return os.path.dirname(path), base
    return path, None


# ---------------------------------------------------------------------------
# The backend interface
# ---------------------------------------------------------------------------

class EnergyBackend(ABC):
    """
    Base class for relaxation/energy engines.

    Attributes
    ----------
    name    : str — the value of `backend.engine` in cryal.toml that selects it
    aliases : tuple — alternative spellings accepted for `name`
    """

    name: str = ""
    aliases: tuple = ()

    #: May two evaluate() calls run at the same time in this process?
    #:
    #: Only a backend that keeps no mutable state between calls can say yes.
    #: The LAMMPS backend can: every call is a fresh subprocess whose whole
    #: world is its step directory. An in-process calculator usually cannot,
    #: because it holds one model instance whose `atoms` and `results` two
    #: threads would overwrite for each other — and because a second thread
    #: would be queueing on the same GPU anyway. cryal.parallel refuses to
    #: open more than one local slot on a backend that leaves this False,
    #: rather than letting the corruption happen quietly.
    thread_safe: bool = False

    #: Does this backend relax several structures together (relax_batch)?
    #:
    #: A batched backend gets a cycle's candidates in groups of batch_size()
    #: through evaluate_batch(); the others get them one at a time through
    #: evaluate(), as always. Only nvalchemi says yes: it relaxes a whole batch
    #: in one GPU process, which is where its speed comes from.
    batched: bool = False

    #: Does this backend run each relaxation as a process of its own that a
    #: GPU can be chosen for ([parallel] local_gpus, through gpu_env())?
    #:
    #: Only then can two local slots be put on two GPUs. An in-process engine
    #: has picked its device when its model was loaded, for every slot at once.
    honours_local_gpus: bool = False

    def __init__(self, cfg, logger=None):
        self.cfg = cfg
        self.logger = logger
        self._tls = threading.local()

    # -- why a candidate produced no energy --------------------------------

    @property
    def last_rejection(self):
        """Why the evaluate() that just finished *in this thread* said no.

        Thread-local because a thread_safe backend serves several of the
        pool's local slots from one instance, and a plain attribute would file
        one candidate's reason under another candidate's name.
        """
        return getattr(self._tls, "rejection", None)

    def note_rejection(self, reason):
        """Record a rejection that was decided somewhere else.

        cryal.parallel uses this to put a remote worker's verdict where the
        local one would have left it, so its caller reads one place either way.
        """
        self._tls.rejection = reason

    def _reject(self, logger, reason: str):
        """Record why this candidate produced no energy, and note it in the log.

        Debug, deliberately: the caller prints the reason beside the candidate
        that lost, and printing it here as well says everything twice. What
        rises above debug is the pattern — a whole cycle discarded by one
        setting — not the single rejection.

        Returns the (None, None) that relax() and evaluate() answer with, so a
        rejection can be written as one statement: `return self._reject(...)`.
        """
        self.note_rejection(reason)
        if logger:
            logger.debug(f"  {self.name}: {reason}")
        return None, None

    # -- optional hooks ----------------------------------------------------

    @classmethod
    def validate_config(cls, cfg):
        """
        Raise if the configuration cannot drive this backend (missing input
        script, missing calculator, ...). Called at load_config() time so a
        misconfigured run dies in the first second instead of the first cycle.
        """
        return None

    @classmethod
    def job_files(cls, cfg) -> dict:
        """
        Files a machine other than this one needs before it can run relax().

        Maps a Config attribute holding a path to that path. cryal.parallel
        copies each file to the remote worker once per run and rewrites the
        attribute in the worker's copy of the configuration to point at it, so
        the remote engine reads the same input script as the local one instead
        of whatever happens to sit at that path over there.

        Returns {} for a backend that needs nothing shipped: the ASE backend
        names its calculator by dotted path, and model weights are the
        worker's own installation to provide.
        """
        return {}

    @classmethod
    def required_commands(cls, cfg) -> list:
        """
        External programs that must be on a worker's PATH for relax() to work.

        Checked once per machine before the run starts. A non-interactive ssh
        session does not read ~/.bashrc, so an engine that is there when you
        log in by hand can still be missing when cryal calls it — a warning at
        second one beats a hundred identical failures at hour three.
        """
        return []

    def relaxation_budget(self):
        """The tally of how this backend's relaxations used their step limit.

        None for an engine that has no such limit to report. The
        active-learning loop asks for it at the end of every cycle, and
        cryal.parallel folds each worker's numbers into the same object, so a
        distributed run reports what a local one would have reported.
        """
        return None

    def describe(self) -> str:
        """One line for the run log and the configuration summary."""
        return self.name

    def warnings(self) -> list:
        """What is legal in this configuration but worth a line in the run log."""
        return []

    # -- the one method a backend must provide -----------------------------

    @abstractmethod
    def relax(self, atoms, step_dir: str, logger=None):
        """
        Relax one structure and return (relaxed_atoms, energy_eV), or
        (None, None) if the relaxation failed.

        `step_dir` exists already and belongs to this evaluation: any file the
        engine needs to write goes there. Failures are reported by returning
        (None, None) rather than by raising — a single bad candidate must not
        end the search.
        """
        raise NotImplementedError

    # -- the fixed part of every evaluation --------------------------------

    def evaluate(self, atoms, step_dir: str, ref_bonds, mol_size: int,
                 logger=None):
        """
        Full evaluation of one candidate: gate, relax, check.

        Returns (relaxed_atoms, energy_eV) or (None, None) on rejection or
        failure. This is the single call the active-learning loop makes.
        """
        logger = logger or self.logger
        os.makedirs(step_dir, exist_ok=True)
        self.note_rejection(None)

        # Reliable pre-relaxation gate. A PBC-correct NeighborList check
        # (unlike the MIC-based contact checks) on overlaps that no minimizer
        # can undo — see the module docstring for why this runs first.
        if not check_bond_integrity(atoms):
            return self._reject(logger, "rejected before relaxation — atomic "
                                        "overlap < 0.8 Å (would explode)")

        relaxed, energy = self.relax(atoms, step_dir, logger=logger)
        if relaxed is None or energy is None:
            if self.last_rejection is None:
                # A backend that reported failure without saying why. Better a
                # vague reason than a blank one: the caller prints whatever is
                # here next to the candidate that lost.
                self.note_rejection("the relaxation produced no energy")
            return None, None

        # Sanity check on energy. The bound is a configuration knob because it
        # is only meaningful against a given potential's zero of energy.
        limit = getattr(self.cfg, "energy_sanity_max", None)
        if limit is not None and energy > limit:
            return self._reject(
                logger, f"unrealistic energy {energy:.2f} eV, above the "
                        f"backend.energy_sanity_max bound of {limit}")

        # Molecular integrity: did the relaxation break the molecule?
        why = self._integrity(relaxed, ref_bonds, mol_size)
        if why:
            return self._reject(logger, why)

        return relaxed, energy

    def _integrity(self, relaxed, ref_bonds, mol_size):
        """The integrity verdict on one relaxed crystal: a reason, or None."""
        if not (getattr(self.cfg, "check_molecular_integrity", False) and ref_bonds):
            return None
        why = integrity_problem(relaxed, mol_size, ref_bonds,
                                getattr(self.cfg, "integrity_bonds", "graph"))
        return f"molecular integrity failed ({why})" if why else None

    # -- several structures at once -----------------------------------------

    def batch_size(self) -> int:
        """How many candidates one relax_batch() call takes."""
        return 1

    def relax_batch(self, atoms_list, step_dirs, logger=None):
        """
        Relax several structures. Returns one (relaxed, energy, reason) per
        structure, in order; reason is None when it worked.

        The default relaxes them one by one with relax(), so a backend that
        does not batch needs nothing new. A batched backend overrides it.
        """
        out = []
        for atoms, step_dir in zip(atoms_list, step_dirs):
            self.note_rejection(None)
            relaxed, energy = self.relax(atoms, step_dir, logger=logger)
            out.append((relaxed, energy, None if relaxed is not None and energy is not None
                        else (self.last_rejection or "the relaxation produced no energy")))
        return out

    def evaluate_batch(self, atoms_list, step_dirs, ref_bonds, mol_size: int,
                       logger=None):
        """
        evaluate() for several candidates: the same gate before and the same
        checks after, each structure on its own, around one relax_batch().

        Returns one (relaxed, energy, reason) per candidate, in order; reason
        is None for a kept candidate. A rejection never stops the others.
        """
        logger = logger or self.logger
        results = [None] * len(atoms_list)
        todo = []
        for i, (atoms, step_dir) in enumerate(zip(atoms_list, step_dirs)):
            os.makedirs(step_dir, exist_ok=True)
            if not check_bond_integrity(atoms):
                results[i] = (None, None, "rejected before relaxation — atomic "
                                          "overlap < 0.8 Å (would explode)")
            else:
                todo.append(i)
        if todo:
            relaxed = self.relax_batch([atoms_list[i] for i in todo],
                                       [step_dirs[i] for i in todo], logger=logger)
            for i, r in zip(todo, relaxed):
                results[i] = self._check(r, ref_bonds, mol_size)
        return results

    def _check(self, result, ref_bonds, mol_size):
        """The checks evaluate() makes after a relaxation, on one result."""
        relaxed, energy, reason = result
        if relaxed is None or energy is None:
            return None, None, reason or "the relaxation produced no energy"
        limit = getattr(self.cfg, "energy_sanity_max", None)
        if limit is not None and energy > limit:
            return None, None, (f"unrealistic energy {energy:.2f} eV, above the "
                                f"backend.energy_sanity_max bound of {limit}")
        why = self._integrity(relaxed, ref_bonds, mol_size)
        if why:
            return None, None, why
        return relaxed, energy, None
