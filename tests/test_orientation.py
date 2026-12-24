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
[orientation] sampling: the orientations PyXtal gives a molecule in a general
position, with and without the uniform pre-rotation.

The distribution tests use bromochlorofluoromethane, which has no proper
rotation symmetry: the rotation that takes the input molecule onto the
generated one is then unique, and under uniform sampling its angle w has the
Haar distribution, CDF (w - sin w) / pi.
"""

import logging
import os
import random
import shutil
import tempfile
import unittest
from unittest import mock

import numpy as np
import spglib
from ase import Atoms
from scipy import stats
from scipy.spatial.transform import Rotation

from cryal import structure_gen as G
from cryal.config import Config, load_config
from tests.test_genetic import BENZENE

# CHFClBr, tetrahedral, bond lengths in A
_DIRS = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]) / np.sqrt(3)
CHFCLBR = Atoms("CHFClBr", positions=np.vstack([[0, 0, 0], _DIRS * np.array([1.09, 1.35, 1.77, 1.94])[:, None]]))


def haar_cdf(w):
    return (w - np.sin(w)) / np.pi


def rotation_angles(sampling, n, seed=2026):
    """Angles (rad) of the rotations input -> generated molecule, P1, Z = 1, a cell big enough for no clashes."""
    np.random.seed(seed); random.seed(seed)
    d = tempfile.mkdtemp()
    try:
        path = os.path.join(d, "chfclbr.xyz")
        CHFCLBR.write(path)
        X = CHFCLBR.positions - CHFCLBR.positions.mean(0)
        base = (CHFCLBR.get_chemical_symbols(), X)
        out = []
        while len(out) < n:
            at = G._try_pyxtal(G._molecule_for_pyxtal(path, base, sampling), 1, 1,
                               15.0, 15.0, 15.0, 90.0, 90.0, 90.0, len(CHFCLBR))
            if at is None:
                continue
            Y = at.positions.copy()
            Y = Y[0] + at.cell.cartesian_positions(  # whole molecule (minimum image from atom 0)
                (at.cell.scaled_positions(Y - Y[0]) + 0.5) % 1.0 - 0.5)
            r, _ = Rotation.align_vectors(Y - Y.mean(0), X)
            out.append(r.magnitude())
        return np.array(out)
    finally:
        shutil.rmtree(d)


class TestOrientationConfig(unittest.TestCase):

    def test_default_is_uniform(self):
        self.assertEqual(Config().orientation_sampling, "uniform")

    def test_an_old_input_keeps_the_generator_it_had(self):
        from cryal.legacy import convert, legacy_to_tables
        self.assertEqual(legacy_to_tables({"z": "4"})[0]["orientation"], {"sampling": "pyxtal"})
        # ... and in the file `cryal convert` writes, read back.
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d)
        old, new = os.path.join(d, "INPUT.txt"), os.path.join(d, "cryal.toml")
        with open(old, "w") as f:
            f.write(f"moleculeFile = {BENZENE}\nZ = 4\n")
        with open(new, "w") as f:
            f.write(convert(old))
        self.assertEqual(load_config(new).orientation_sampling, "pyxtal")

    def _load(self, text):
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d)
        mol = os.path.join(d, "molecule.xyz")
        shutil.copy(BENZENE, mol)
        p = os.path.join(d, "cryal.toml")
        with open(p, "w") as f:
            f.write(f'[general]\nmolecule = "{mol}"\nZ = 2\n' + text)
        return load_config(p)

    def test_toml_key(self):
        self.assertEqual(self._load('[orientation]\nsampling = "pyxtal"\n').orientation_sampling, "pyxtal")
        self.assertEqual(self._load("").orientation_sampling, "uniform")

    def test_bad_value_is_an_error(self):
        with self.assertRaises(ValueError) as ctx:
            self._load('[orientation]\nsampling = "haar"\n')
        self.assertIn("orientation.sampling", str(ctx.exception))


class TestOrientationDistribution(unittest.TestCase):

    def test_uniform_gives_haar_orientations(self):
        w = rotation_angles("uniform", 300)
        self.assertGreater(stats.kstest(w, haar_cdf).pvalue, 1e-3)
        # near the identity, Haar puts 0.75 % within 30 degrees
        self.assertLess(np.mean(w < np.radians(30)), 0.03)

    def test_pyxtal_alone_is_not_uniform(self):
        """Documents why the option exists: PyXtal 1.1.4 favours the input orientation."""
        w = rotation_angles("pyxtal", 300)
        self.assertLess(stats.kstest(w, haar_cdf).pvalue, 1e-6)
        self.assertGreater(np.mean(w < np.radians(30)), 0.04)

    def test_rotation_sampler_is_haar(self):
        np.random.seed(5)
        R = np.array([G._uniform_rotation() for _ in range(4000)])
        self.assertTrue(np.allclose(np.einsum("nij,nkj->nik", R, R), np.eye(3), atol=1e-10))
        self.assertTrue(np.allclose(np.linalg.det(R), 1.0))
        w = Rotation.from_matrix(R).magnitude()
        self.assertGreater(stats.kstest(w, haar_cdf).pvalue, 1e-3)
        for k in range(3):   # each diagonal element of a Haar rotation is uniform on [-1, 1]
            self.assertGreater(stats.kstest(R[:, k, k], stats.uniform(-1, 2).cdf).pvalue, 1e-3)


def _cfg(sg, Z, sampling):
    return Config(molecule_file=BENZENE, Z=Z, space_groups=[sg], sg_weights=[1.0], min_cell_axis=3.5,
                  mol_weight=78.11, use_chpi_optimizer=False, orientation_sampling=sampling,
                  _volume_min_computed=Z * 78.11 / 0.602214076 / 1.6,
                  _volume_max_computed=Z * 78.11 / 0.602214076 / 0.8)


def _log():
    log = logging.getLogger("cryal.test.orientation")
    log.propagate = False
    return log


class TestOrientationWiring(unittest.TestCase):

    def _first_args(self, sampling):
        seen = []
        real = G._try_pyxtal

        def spy(mol, *a, **k):
            seen.append(mol)
            return real(mol, *a, **k)
        np.random.seed(1); random.seed(1)
        with mock.patch.object(G, "_try_pyxtal", side_effect=spy):
            G.generate_structures(BENZENE, _cfg(14, 2, sampling), 3, suggestions=None, logger=_log())
        return seen

    def test_pyxtal_sampling_hands_it_the_file(self):
        seen = self._first_args("pyxtal")
        self.assertTrue(seen)
        self.assertTrue(all(m == os.path.abspath(BENZENE) for m in seen))

    def test_pyxtal_sampling_draws_nothing_extra(self):
        """Off, the option takes no number from the seeded generators (PyXtal's own draws are as before)."""
        with mock.patch.object(G, "_uniform_rotation", side_effect=AssertionError("drawn")) as m:
            self._first_args("pyxtal")
        m.assert_not_called()

    def test_uniform_hands_pyxtal_a_turned_molecule_each_time(self):
        seen = self._first_args("uniform")
        self.assertTrue(len(seen) >= 3)
        from pymatgen.core import Molecule
        self.assertTrue(all(isinstance(m, Molecule) for m in seen))
        P = [np.array(m.cart_coords) for m in seen]
        self.assertTrue(all(not np.allclose(P[0], p, atol=1e-3) for p in P[1:]))   # a fresh rotation per call
        ref = np.array(Atoms(symbols=[str(s) for s in seen[0].species]).get_chemical_symbols())
        from ase.io import read
        b = read(BENZENE)
        self.assertEqual(list(ref), b.get_chemical_symbols())                      # same atom order
        d0 = np.linalg.norm(b.positions - b.positions.mean(0), axis=1)
        self.assertTrue(np.allclose(np.linalg.norm(P[1], axis=1), d0, atol=1e-6))  # a rigid turn about the centre

    def test_uniform_keeps_the_space_group(self):
        """Special positions too: benzene on the inversion centres of P2_1/c (Z = 2) and P-1 (Z = 1)."""
        for sg, Z in ((14, 2), (2, 1), (14, 4)):
            np.random.seed(3); random.seed(3)
            out = G.generate_structures(BENZENE, _cfg(sg, Z, "uniform"), 4, suggestions=None, logger=_log())
            self.assertEqual(len(out), 4)
            for s in out:
                a = s["atoms"]
                self.assertEqual(len(a), 12 * Z)
                cell = (a.cell[:], a.get_scaled_positions(), a.numbers)
                self.assertEqual(spglib.get_symmetry_dataset(cell, symprec=1e-3).number, sg)


if __name__ == "__main__":
    unittest.main()
