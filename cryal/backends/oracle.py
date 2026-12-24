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
oracle.py — score a structure by how far its packing is from a known one.

Selected with `engine = "oracle"`. It relaxes nothing: the "energy" it returns
is the fingerprint distance (cryal/fingerprint.py, Oganov–Valle, between 0
and 1) from the candidate to a reference structure, times backend.oracle.scale:

    E = scale × D(candidate, reference)

It exists to test searches, not to predict crystals. A search that is told
how far it is from the answer can be compared with another on how fast it
gets there, without paying for an energy model and without the model's
errors deciding the outcome (the "oracle" fitness of GAmuza: Kadan et al.,
J. Chem. Theory Comput. 2023, doi 10.1021/acs.jctc.3c00853).
The reference must be the target structure **minimized with the same model**
the search relaxes with, as the article's criterion compares. The fingerprint
is a radial distribution, so it moves with density, and a structure at room
temperature sits ~8 % less dense than the same packing at 0 K. Measured on the
benchmark's anthracene search (78 structures, 39 of them the experimental
packing by compack_like_v2): against the room-temperature CIF the score tells
the matches from the rest with an AUC of 0.63; against that CIF minimized with
MACE-OFF23 small, 0.995, and the ten closest are all matches.

Used alone, the bench is geometric: the generator's and the operators'
structures are judged as they are, unrelaxed. As the last level of a
[[level]] chain it judges relaxed ones instead:

    [[level]]               # relax as a real run would ...
    name   = "small"
    engine = "lammps_mace"
    ...
    [[level]]               # ... and score the minimum it reached
    name   = "oracle"
    engine = "oracle"
    energy_sanity_max = false
    [level.oracle]
    reference = "exp_minimized.cif"

The reference may list its atoms in any order: it is reordered molecule by
molecule at start (fingerprint.order_like_molecule). Its Z need not be the
run's: the fingerprint is normalized by density.

energy_sanity_max must be off (false) or at least `scale`: the scores are
positive, and the default bound, set for MACE-OFF total energies, would
reject every one.
"""

import os
import threading

from . import register
from .base import EnergyBackend


@register
class OracleBackend(EnergyBackend):
    """Fingerprint distance to a reference structure, as the energy."""

    name = "oracle"

    #: A pure function of the structure: nothing kept between calls.
    thread_safe = True

    def __init__(self, cfg, logger=None):
        super().__init__(cfg, logger)
        self._lock = threading.Lock()
        self._mol = None
        self._ref = None

    @classmethod
    def validate_config(cls, cfg):
        ref = getattr(cfg, "oracle_reference", "")
        if not ref:
            raise ValueError('engine = "oracle" needs backend.oracle.reference, the '
                             "structure to score against")
        if not os.path.exists(ref):
            raise FileNotFoundError(f"backend.oracle.reference not found: {ref}")
        bound = getattr(cfg, "energy_sanity_max", None)
        if bound is not None and bound < cfg.oracle_scale:
            raise ValueError(
                f"energy_sanity_max = {bound} would reject oracle scores, which run "
                f"from 0 to backend.oracle.scale = {cfg.oracle_scale}; set it to false")

    @classmethod
    def job_files(cls, cfg) -> dict:
        return {"oracle_reference": cfg.oracle_reference}

    def describe(self) -> str:
        return (f"{self.name} — fingerprint distance to {self.cfg.oracle_reference} "
                f"× {self.cfg.oracle_scale:g}; no relaxation")

    def _reference(self):
        """The run's molecule and the reference's fingerprint, built once."""
        with self._lock:
            if self._ref is None:
                from ase.io import read
                from ..fingerprint import fingerprint, order_like_molecule
                from ..genetic import Molecule
                self._mol = Molecule.from_file(self.cfg.molecule_file)
                ref = order_like_molecule(read(self.cfg.oracle_reference),
                                          self.cfg.molecule_file)
                self._ref = fingerprint(ref, self._mol)
            return self._mol, self._ref

    def relax(self, atoms, step_dir: str, logger=None):
        from ..fingerprint import distance, fingerprint
        mol, ref = self._reference()
        try:
            d = distance(fingerprint(atoms, mol), ref)
        except Exception as e:
            return self._reject(logger or self.logger, f"cannot fingerprint the structure — {e}")
        energy = self.cfg.oracle_scale * d
        try:
            with open(os.path.join(step_dir, "energy.dat"), "w") as f:
                f.write(f"{energy:.6f}\n")
        except OSError:
            pass
        return atoms.copy(), energy
