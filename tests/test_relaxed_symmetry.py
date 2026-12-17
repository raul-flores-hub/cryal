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

"""The space group of each relaxed structure, as the database records it.

`space_group` is the group a candidate was generated in; relaxation often
leaves it (in the many-group runs, two structures in three ended in another
group). `space_group_relaxed` is what spglib finds afterwards, at three
tolerances. It describes the result and steers nothing, so the tests check
that it is right where the answer is known, that it never costs a structure,
and that a database written before it existed still reads.
"""

import json
import logging
import os
import shutil
import tempfile
import unittest

import numpy as np
from ase import Atoms

from cryal.active_learning import CrystalDatabase, _evaluate_batch, _sg_transition
from cryal.backends import get_backend
from cryal.config import Config
from cryal.utils import RELAXED_SYMPREC, relaxed_space_groups


def p21c_crystal() -> Atoms:
    """A P2_1/c (14) crystal of 'atoms' on general positions, built by hand.

    Four images of one point under the operations of P2_1/c (unique axis b):
    (x,y,z), (-x,y+1/2,-z+1/2), (-x,-y,-z), (x,-y+1/2,z+1/2). Two species so
    that nothing accidentally makes the cell more symmetric.
    """
    cell = [[7.0, 0.0, 0.0], [0.0, 9.0, 0.0], [-1.5, 0.0, 8.0]]   # beta != 90
    frac = []
    for x, y, z in ((0.11, 0.23, 0.17), (0.31, 0.07, 0.39)):
        frac += [(x, y, z), (-x, y + 0.5, -z + 0.5),
                 (-x, -y, -z), (x, -y + 0.5, z + 0.5)]
    return Atoms("C4O4", scaled_positions=np.mod(frac, 1.0), cell=cell, pbc=True)


class TestRelaxedSpaceGroups(unittest.TestCase):

    def test_a_p21c_crystal_reads_as_14_at_every_tolerance(self):
        groups = relaxed_space_groups(p21c_crystal())
        self.assertEqual(set(groups), {str(p) for p in RELAXED_SYMPREC})
        self.assertEqual(set(groups.values()), {14})

    def test_a_displacement_between_the_tolerances_is_read_at_each_one(self):
        # 0.05 Å off its symmetric position: a break the tight tolerance sees
        # and the loose ones forgive. Recording all three is what keeps both
        # readings.
        atoms = p21c_crystal()
        atoms.positions[0] += [0.05, 0.0, 0.0]
        groups = relaxed_space_groups(atoms)
        self.assertEqual(groups["0.01"], 1)               # P1
        self.assertEqual(groups["0.1"], 14)
        self.assertEqual(groups["0.2"], 14)

    def test_a_structure_spglib_cannot_read_gets_none_and_no_error(self):
        # Two atoms on the same site: spglib finds no dataset.
        atoms = Atoms("C2", positions=[[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]],
                      cell=np.eye(3) * 5.0, pbc=True)
        groups = relaxed_space_groups(atoms)
        self.assertEqual(set(groups.values()), {None})

    def test_the_keys_survive_a_json_round_trip(self):
        groups = relaxed_space_groups(p21c_crystal())
        self.assertEqual(json.loads(json.dumps(groups)), groups)


class TestTheRecord(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="cryal_sgrel_")
        self.cfg = Config(energy_backend="ase",
                          ase_calculator="tests.stub_calculator.StubCalculator",
                          ase_calculator_kwargs={"energy": -1000.0},
                          ase_optimizer="FIRE", ase_max_steps=8,
                          check_molecular_integrity=False,
                          output_dir=self.tmp, Z=2, mol_weight=24.0)
        self.db = CrystalDatabase(os.path.join(self.tmp, "database.json"),
                                  os.path.join(self.tmp, "structures"))
        self.logger = logging.getLogger("cryal.test.sgrel")
        self.logger.propagate = False

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_every_record_carries_both_groups(self):
        atoms = Atoms("C4", positions=[[2.0, 2.0, 2.0], [3.5, 2.0, 2.0],
                                       [2.0, 8.0, 2.0], [3.5, 8.0, 2.0]],
                      cell=np.eye(3) * 15.0, pbc=True)
        structs = [{"atoms": atoms, "source": "test", "space_group": 2}]
        with self.assertLogs(self.logger, level=logging.DEBUG):
            kept = _evaluate_batch(structs, self.cfg, get_backend(self.cfg), 0, 0,
                                   [], 4, self.db, self.logger)
        self.assertEqual(kept, 1)
        with open(self.db.db_path) as f:
            on_disk = json.load(f)[0]
        self.assertEqual(on_disk["space_group"], 2)          # unchanged meaning
        self.assertEqual(set(on_disk["space_group_relaxed"]),
                         {str(p) for p in RELAXED_SYMPREC})
        self.assertTrue(all(isinstance(v, int)
                            for v in on_disk["space_group_relaxed"].values()))

    def test_a_database_from_before_the_field_still_loads_and_reports(self):
        old = {"id": 1, "cycle": 0, "source": "random_sg14", "space_group": 14,
               "energy": -1.0, "density": 1.0, "volume": 100.0,
               "a": 5.0, "b": 5.0, "c": 5.0, "alpha": 90.0, "beta": 100.0,
               "gamma": 90.0, "cif_path": "x.cif"}
        with open(self.db.db_path, "w") as f:
            json.dump([old], f)
        db = CrystalDatabase(self.db.db_path, self.db.cif_dir)
        self.assertEqual(len(db), 1)
        self.assertEqual(_sg_transition(db.records[0]), "14→—")


class TestTheSummaryColumn(unittest.TestCase):

    def test_generated_and_relaxed(self):
        self.assertEqual(_sg_transition(
            {"space_group": 14, "space_group_relaxed": {"0.1": 2}}), "14→2")

    def test_outside_the_generator(self):
        # GA children, basin hopping, PSO and CMA-ES have no generation group.
        self.assertEqual(_sg_transition(
            {"space_group": None, "space_group_relaxed": {"0.1": 2}}), "—→2")


class TestTheBackfillTool(unittest.TestCase):
    """tools/relaxed_symmetry.py: the same field, for a run that predates it."""

    def setUp(self):
        from ase.io import write
        self.tmp = tempfile.mkdtemp(prefix="cryal_sgtool_")
        os.makedirs(os.path.join(self.tmp, "structures"))
        # Written as a run writes it: P1, wrapped, through ASE's CIF writer.
        write(os.path.join(self.tmp, "structures", "s1.cif"), p21c_crystal())
        base = {"cycle": 0, "source": "random_sg14", "space_group": 14,
                "energy": -1.0, "density": 1.0, "volume": 100.0, "a": 7.0,
                "b": 9.0, "c": 8.0, "alpha": 90.0, "beta": 100.0, "gamma": 90.0}
        # Paths as the run recorded them, relative to where it was started.
        self.records = [dict(base, id=1, cif_path="AL_results/structures/s1.cif"),
                        dict(base, id=2, cif_path="AL_results/structures/gone.cif")]
        self.db = os.path.join(self.tmp, "database.json")
        with open(self.db, "w") as f:
            json.dump(self.records, f)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _run(self, *extra):
        from tools import relaxed_symmetry
        with _quiet():
            return relaxed_symmetry.main([self.tmp, *extra])

    def test_it_reads_the_cif_and_writes_a_copy(self):
        self._run()
        with open(os.path.join(self.tmp, "database_relaxed_sg.json")) as f:
            out = json.load(f)
        self.assertEqual(set(out[0]["space_group_relaxed"].values()), {14})
        # A missing CIF is told apart from "spglib found nothing".
        self.assertIsNone(out[1]["space_group_relaxed"])
        with open(self.db) as f:
            self.assertEqual(json.load(f), self.records)     # original untouched

    def test_it_does_not_overwrite(self):
        self._run()
        with self.assertRaises(SystemExit):
            self._run()
        with self.assertRaises(SystemExit):
            self._run("-o", self.db)


class _quiet:
    """Silence the tool's printed summary inside a test."""
    def __enter__(self):
        import contextlib, io
        self._cm = contextlib.redirect_stdout(io.StringIO())
        return self._cm.__enter__()

    def __exit__(self, *exc):
        return self._cm.__exit__(*exc)


if __name__ == "__main__":
    unittest.main()
