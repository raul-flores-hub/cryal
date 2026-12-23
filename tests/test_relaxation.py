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


"""What "relaxed" means for the engines that relax with ASE ([relaxation]).

ASE's cell filter divides the force on the cell by the number of atoms, so
fmax = 0.05 eV/Å used to accept a crystal with several tenths of a GPa left on
it: TMPA-An (336 atoms) "converged" 12 kJ/mol per molecule above its minimum,
with nothing in the log to say so. The stress now has a limit of its own.

The crystal here is strained copper with ASE's EMT: its atoms sit on symmetry
sites and feel no force, so only the stress can tell it is not relaxed.
"""

import os
import shutil
import sys
import tempfile
import unittest

import numpy as np
from ase import units
from ase.build import bulk
from ase.calculators.emt import EMT

from cryal.backends import get_backend
from cryal.backends.ase_calculator import _OPTIMIZERS
from cryal.config import Config
from cryal.legacy import legacy_to_tables

EMT_PATH = "ase.calculators.emt.EMT"
#: [relaxation] as it was before the stress had a limit.
OLD = dict(ase_optimizer="FIRE", ase_max_stress=0.0, ase_cell_factor=0.0)


def strained(strain=(0.012, -0.004, 0.006)):
    """32 copper atoms, on their sites in a cell stretched unevenly."""
    a = bulk("Cu", cubic=True) * (2, 2, 2)
    a.set_cell(a.cell.array @ np.diag(1 + np.array(strain)), scale_atoms=True)
    return a


def stress_left(atoms):
    a = atoms.copy()
    a.calc = EMT()
    return float(np.abs(a.get_stress()).max() / units.GPa)


class Case(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="cryal_relax_")
        self.step = os.path.join(self.tmp, "steps", "cycle000_struct00000")
        os.makedirs(self.step)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def backend(self, engine, **kw):
        base = dict(energy_backend=engine, check_molecular_integrity=False)
        if engine == "ase":
            base.update(ase_calculator=EMT_PATH)
        else:
            base.update(mlw_python=sys.executable, mlw_preset="ase", mlw_dispersion="none",
                        mlw_kwargs={"calculator": EMT_PATH})
        return get_backend(Config(**{**base, **kw}))

    def relax(self, engine, **kw):
        """(structure or None, why it was rejected)."""
        b = self.backend(engine, **kw)
        relaxed, _ = b.relax(strained(), self.step)
        return relaxed, b.last_rejection


class TestTheCellIsRelaxedToo(Case):

    def test_by_default_no_engine_keeps_a_cell_under_stress(self):
        self.assertGreater(stress_left(strained()), 1.0)
        for engine in ("ase", "mlip_worker"):
            with self.subTest(engine=engine):
                relaxed, why = self.relax(engine)
                self.assertIsNotNone(relaxed, why)
                self.assertLessEqual(stress_left(relaxed), 0.05)

    def test_every_optimizer_waits_for_the_stress(self):
        # Each ends its run through ASE's convergence test, which is where the
        # stress is checked: one that did not would keep the strained cell.
        for name in _OPTIMIZERS:
            with self.subTest(optimizer=name):
                relaxed, why = self.relax("ase", ase_optimizer=name)
                self.assertIsNotNone(relaxed, why)
                self.assertLessEqual(stress_left(relaxed), 0.05)

    def test_the_old_relaxation_is_still_there_to_ask_for(self):
        # What the change is about: fmax alone calls this crystal converged.
        for engine in ("ase", "mlip_worker"):
            with self.subTest(engine=engine):
                relaxed, _ = self.relax(engine, **OLD)
                self.assertIsNotNone(relaxed)
                self.assertGreater(stress_left(relaxed), 0.1)

    def test_a_smaller_cell_factor_moves_the_cell_more(self):
        left = [stress_left(self.relax("ase", **{**OLD, "ase_cell_factor": f})[0])
                for f in (0.0, 5.0)]
        self.assertLess(left[1], left[0] / 2)

    def test_a_cell_out_of_steps_is_rejected_for_its_stress(self):
        for engine in ("ase", "mlip_worker"):
            with self.subTest(engine=engine):
                # fmax wide open: only the stress is left to converge.
                relaxed, why = self.relax(engine, ase_fmax=100.0, ase_max_steps=1)
                self.assertIsNone(relaxed)
                self.assertRegex(why, r"relaxation\.max_steps.*residual stress of \d\.\d+ GPa")
                self.assertNotIn("fmax", why)

    def test_a_fixed_cell_has_no_stress_to_answer_for(self):
        relaxed, why = self.relax("ase", ase_relax_cell=False)
        self.assertIsNotNone(relaxed, why)
        np.testing.assert_allclose(relaxed.cell.array, strained().cell.array)

    def test_the_log_says_what_converged_means(self):
        self.assertIn("stress=0.05 GPa", self.backend("ase").describe())
        self.assertIn("stress=0.05 GPa", self.backend("mlip_worker").describe())
        self.assertIn("stress not checked", self.backend("ase", **OLD).describe())


class TestConvertedInputs(unittest.TestCase):
    """An INPUT.txt described the old relaxation; its cryal.toml must too."""

    def relaxation(self, **raw):
        return legacy_to_tables({k.lower(): v for k, v in raw.items()})[0].get("relaxation")

    def test_the_old_relaxation_is_written_down(self):
        for engine in ("ase", "uma"):
            with self.subTest(engine=engine):
                self.assertEqual(self.relaxation(energyBackend=engine),
                                 {"optimizer": "FIRE", "fmax": 0.05, "max_steps": 500,
                                  "max_stress": 0.0, "cell_factor": 0.0})

    def test_what_the_input_did_set_is_kept(self):
        got = self.relaxation(energyBackend="ase", aseOptimizer="BFGS", aseMaxSteps="80")
        self.assertEqual((got["optimizer"], got["max_steps"], got["fmax"]), ("BFGS", 80, 0.05))

    def test_a_lammps_input_gets_no_relaxation_table(self):
        self.assertIsNone(self.relaxation(energyBackend="lammps_mace"))


class TestWhatTheWorkerSaysOfAModel(unittest.TestCase):

    def backend(self, **kw):
        return get_backend(Config(energy_backend="mlip_worker", mlw_dispersion="none",
                                  mlw_python=sys.executable, **kw))

    def test_dtype_is_not_claimed_for_models_with_their_own(self):
        for preset, model in (("deepmd", "/m/dpa.pt"), ("sevennet", "7net-omni")):
            with self.subTest(preset=preset):
                text = self.backend(mlw_preset=preset, mlw_model=model).describe()
                self.assertNotIn("float64", text)
                self.assertIn("own precision", text)
        self.assertIn("float64", self.backend(mlw_preset="mace", mlw_model="/m/a.model").describe())

    def test_mace_models_without_stress_labels_are_warned_about(self):
        def warned(**kw):
            return any("no stress labels" in w or "without stress labels" in w
                       for w in self.backend(mlw_preset="mace", **kw).warnings())
        omol, mh1 = "/m/MACE-omol-0-extra-large-1024.model", "/m/mace-mh-1.model"
        self.assertTrue(warned(mlw_model=omol))
        self.assertTrue(warned(mlw_model=mh1, mlw_head="omol"))
        self.assertFalse(warned(mlw_model=mh1, mlw_head="omat_pbe"))
        self.assertFalse(warned(mlw_model="/m/MACE-OFF24_medium.model"))
        self.assertFalse(warned(mlw_model=omol, ase_relax_cell=False))


if __name__ == "__main__":
    unittest.main()
