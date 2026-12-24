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

"""[ga] keep_symmetry: operators on the independent molecule, the cell rebuilt by the group.

What has to hold: a generated Z' = 1 crystal is read as a symmetric parent;
every operator's child has exactly the parent's space group; a molecule on a
special position (Z' < 1) is not taken for Z' = 1; parents of different
groups are not crossed; a run without the option breeds as before (covered by
tests.test_genetic); and in a GA run the symmetric children say so.
"""

import json
import logging
import os
import shutil
import tempfile
import unittest

import numpy as np
import spglib
from ase import Atoms
from ase.io import read, write

from cryal import ga_symmetry as S
from cryal.config import Config
from cryal.genetic import Molecule
from cryal.structure_gen import generate_structures
from tests.test_genetic import BENZENE

MOL = Molecule.from_file(BENZENE)


def generated(sg, Z, n=6):
    cfg = Config(molecule_file=BENZENE, Z=Z, space_groups=[sg], sg_weights=[1.0],
                 min_cell_axis=3.5, mol_weight=78.11, use_chpi_optimizer=False,
                 _volume_min_computed=Z * 78.11 / 0.602214076 / 1.6,
                 _volume_max_computed=Z * 78.11 / 0.602214076 / 0.8)
    log = logging.getLogger("cryal.test.gasym")
    log.propagate = False
    return [s["atoms"] for s in generate_structures(BENZENE, cfg, n, suggestions=None, logger=log)]


def group(atoms, symprec=1e-3):
    d = spglib.get_symmetry_dataset((atoms.cell.array, atoms.get_scaled_positions(),
                                     atoms.numbers), symprec=symprec)
    return d.number if d is not None else None


class TestOperators(unittest.TestCase):

    def test_every_operator_keeps_the_parents_group(self):
        rng = np.random.default_rng(0)
        for sg, Z in ((14, 4), (19, 4)):
            parents = [p for p in (S.symmetric_parent(a, MOL, Z) for a in generated(sg, Z))
                       if p is not None]
            self.assertGreaterEqual(len(parents), 2, f"SG {sg}")
            a, b = parents[:2]
            for name, child in (("rotation", S.sym_rotate(a, 45, rng)),
                                ("translation", S.sym_translate(a, 1.0, rng)),
                                ("strain", S.sym_strain(a, 0.1, rng)),
                                ("crossover", S.sym_crossover(a, b, rng))):
                with self.subTest(sg=sg, op=name):
                    self.assertIsNotNone(child)
                    self.assertEqual(group(child.genome().to_atoms(MOL)), sg)

    def test_the_molecule_stays_rigid(self):
        p = next(q for q in (S.symmetric_parent(a, MOL, 4) for a in generated(14, 4)) if q)
        g = S.sym_strain(p, 0.1, np.random.default_rng(1)).genome()
        d0 = np.linalg.norm(p.shape[:, None] - p.shape[None], axis=2)
        for shape in g.shapes:
            np.testing.assert_allclose(np.linalg.norm(shape[:, None] - shape[None], axis=2),
                                       d0, atol=1e-8)

    def test_a_molecule_on_an_inversion_centre_is_not_z_prime_one(self):
        # Two benzenes, each centred on one of P-1's inversion centres: two
        # operations for two molecules, but each molecule is its own image.
        ref = read(BENZENE)
        shape = ref.positions - ref.get_center_of_mass()
        cell = np.array([[7.0, 0, 0], [1.0, 7.5, 0], [0.8, 1.2, 8.0]])
        R = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]])
        pos = np.vstack([shape, shape @ R.T + 0.5 * cell[0]])
        atoms = Atoms(MOL.symbols * 2, positions=pos, cell=cell, pbc=True)
        self.assertEqual(group(atoms, 0.1), 2)
        self.assertIsNone(S.symmetric_parent(atoms, MOL, 2))

    def test_parents_of_different_groups_are_not_crossed(self):
        a = next(q for q in (S.symmetric_parent(x, MOL, 4) for x in generated(14, 4)) if q)
        b = next(q for q in (S.symmetric_parent(x, MOL, 4) for x in generated(19, 4)) if q)
        self.assertIsNone(S.sym_crossover(a, b, np.random.default_rng(0)))


class TestAGaRun(unittest.TestCase):
    """keep_symmetry in a GA run, scored by the oracle (no relaxation)."""

    def test_symmetric_children_are_recorded_with_their_group(self):
        from cryal.genetic import GeneticSearch
        from cryal.search import run_search
        from tests.test_genetic import run_config
        tmp = tempfile.mkdtemp(prefix="cryal_gasym_")
        try:
            lg = logging.getLogger("cryal")
            for h in list(lg.handlers):
                lg.removeHandler(h); h.close()
            ref = os.path.join(tmp, "ref.cif")
            write(ref, generated(14, 4, 1)[0])
            cfg = run_config(os.path.join(tmp, "run"), algorithm="ga", Z=4,
                             space_groups=[14], sg_weights=[1.0], min_cell_axis=3.5,
                             energy_backend="oracle", oracle_reference=ref,
                             check_molecular_integrity=False, ga_keep_symmetry=True,
                             log_level="WARNING", num_cycles=2,
                             _volume_min_computed=4 * 78.11 / 0.602214076 / 1.6,
                             _volume_max_computed=4 * 78.11 / 0.602214076 / 0.8)
            run_search(cfg, GeneticSearch())
            with open(os.path.join(cfg.output_dir, "database.json")) as f:
                records = json.load(f)
            sym = [r for r in records if r["source"].endswith("_sym")]
            self.assertGreater(len(sym), 0, [r["source"] for r in records])
            for r in sym:
                self.assertEqual(r["space_group"], 14)
                # Nothing relaxes under the oracle: the child is what was bred.
                self.assertEqual(r["space_group_relaxed"]["0.1"], 14)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
