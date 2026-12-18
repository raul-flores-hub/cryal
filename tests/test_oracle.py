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

"""engine = "oracle": a structure's score is its fingerprint distance to a reference.

What must hold for it to be a fair bench: the reference itself scores zero
whatever order its atoms come in, a different packing scores more, the score
is the distance times scale, the default energy bound cannot silently reject
every score, and it works where a search would use it — alone, as the last
level of a chain, and driving a GA run.
"""

import json
import logging
import os
import shutil
import tempfile
import unittest

import numpy as np
from ase.io import write

from cryal import genetic as G
from cryal.backends import get_backend
from cryal.config import Config, load_config
from cryal.fingerprint import distance, fingerprint, order_like_molecule
from tests.test_genetic import BENZENE, CENTRES, SKEWED, crystal

MOL = G.Molecule.from_file(BENZENE)


def benzene(seed):
    return crystal(BENZENE, SKEWED, CENTRES, np.random.default_rng(seed))


class Base(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="cryal_oracle_")
        self.logger = logging.getLogger("cryal.test.oracle")
        self.logger.propagate = False
        self.ref = benzene(1)
        self.ref_path = os.path.join(self.tmp, "reference.cif")
        write(self.ref_path, self.ref)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def cfg(self, **kw):
        base = dict(molecule_file=BENZENE, Z=4, energy_backend="oracle",
                    oracle_reference=self.ref_path, energy_sanity_max=None,
                    check_molecular_integrity=False)
        base.update(kw)
        return Config(**base)


class TestReordering(Base):

    def test_shuffled_atoms_come_back_in_the_molecule_files_order(self):
        rng = np.random.default_rng(3)
        shuffled = self.ref[rng.permutation(len(self.ref))]
        back = order_like_molecule(shuffled, BENZENE)
        self.assertEqual(back.get_chemical_symbols(), self.ref.get_chemical_symbols())
        self.assertEqual(distance(fingerprint(back, MOL), fingerprint(self.ref, MOL)), 0.0)

    def test_a_cif_written_from_the_structure_reads_back_the_same(self):
        from ase.io import read
        back = order_like_molecule(read(self.ref_path), BENZENE)
        self.assertLess(distance(fingerprint(back, MOL), fingerprint(self.ref, MOL)), 1e-6)

    def test_a_broken_molecule_is_refused(self):
        broken = self.ref.copy()
        del broken[[0]]                                   # one carbon short
        with self.assertRaisesRegex(ValueError, "not a whole molecule"):
            order_like_molecule(broken, BENZENE)


class TestTheScore(Base):

    def score(self, atoms, **kw):
        backend = get_backend(self.cfg(**kw), self.logger)
        step = tempfile.mkdtemp(dir=self.tmp)
        return backend.evaluate(atoms, step, [], MOL.size, logger=self.logger)

    def test_the_reference_scores_zero_and_comes_back_unrelaxed(self):
        relaxed, energy = self.score(self.ref)
        self.assertLess(energy, 1e-6)
        np.testing.assert_allclose(relaxed.positions, self.ref.positions)

    def test_another_packing_scores_its_distance_times_scale(self):
        other = benzene(2)
        d = distance(fingerprint(other, MOL), fingerprint(self.ref, MOL))
        self.assertGreater(d, 0.01)
        self.assertAlmostEqual(self.score(other)[1], d, places=9)
        self.assertAlmostEqual(self.score(other, oracle_scale=10.0)[1], 10 * d, places=8)

    def test_the_default_energy_bound_is_refused(self):
        from cryal.backends.oracle import OracleBackend
        with self.assertRaisesRegex(ValueError, "set it to false"):
            OracleBackend.validate_config(self.cfg(energy_sanity_max=-100.0))
        OracleBackend.validate_config(self.cfg(energy_sanity_max=None))
        OracleBackend.validate_config(self.cfg(energy_sanity_max=5.0))

    def test_no_reference_is_refused(self):
        from cryal.backends.oracle import OracleBackend
        with self.assertRaisesRegex(ValueError, "needs backend.oracle.reference"):
            OracleBackend.validate_config(self.cfg(oracle_reference=""))


class TestInAnInput(Base):

    def load(self, body):
        path = os.path.join(self.tmp, "cryal.toml")
        with open(path, "w") as f:
            f.write(f'[general]\nmolecule = "{BENZENE}"\nZ = 4\n'
                    '[integrity]\nenabled = false\n' + body)
        return load_config(path)

    def test_alone(self):
        cfg = self.load('[backend]\nengine = "oracle"\nenergy_sanity_max = false\n'
                        f'[backend.oracle]\nreference = "{self.ref_path}"\nscale = 2.0\n')
        self.assertEqual((cfg.oracle_reference, cfg.oracle_scale), (self.ref_path, 2.0))

    def test_as_the_last_level_it_scores_the_relaxed_structure(self):
        cfg = self.load(
            '[[level]]\nname = "relax"\nengine = "ase"\n[level.ase]\n'
            'calculator = "tests.stub_calculator.StubCalculator"\n'
            '[[level]]\nname = "oracle"\nengine = "oracle"\nenergy_sanity_max = false\n'
            f'[level.oracle]\nreference = "{self.ref_path}"\n')
        backend = get_backend(cfg, self.logger)
        relaxed, energy = backend.evaluate(benzene(2), os.path.join(self.tmp, "s"), [],
                                           MOL.size, logger=self.logger)
        self.assertEqual(relaxed.info["level_energies"][0], -1000.0)   # the stub's
        self.assertEqual(energy, relaxed.info["level_energies"][1])
        self.assertGreater(energy, 0.0)


class TestAGaRun(Base):
    """The GA, end to end, steered by the oracle instead of an energy."""

    def setUp(self):
        super().setUp()
        lg = logging.getLogger("cryal")
        for h in list(lg.handlers):
            lg.removeHandler(h)
            h.close()

    def test_a_ga_run_records_scores_between_zero_and_scale(self):
        from cryal.search import run_search
        from cryal.genetic import GeneticSearch
        from tests.test_genetic import run_config
        cfg = run_config(os.path.join(self.tmp, "run"), algorithm="ga", Z=4,
                         energy_backend="oracle", oracle_reference=self.ref_path,
                         check_molecular_integrity=False, log_level="WARNING",
                         _volume_min_computed=4 * 78.11 / 0.602214076 / 1.6,
                         _volume_max_computed=4 * 78.11 / 0.602214076 / 0.8)
        run_search(cfg, GeneticSearch())
        with open(os.path.join(cfg.output_dir, "database.json")) as f:
            energies = [r["energy"] for r in json.load(f)]
        self.assertGreater(len(energies), 6)
        self.assertTrue(all(0.0 <= e <= 1.0 for e in energies), energies)


if __name__ == "__main__":
    unittest.main()
