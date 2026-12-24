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

"""The mlip_worker backend: a potential in an environment of its own.

These run the real worker (cryal/backends/_mlip_worker.py) as a separate
process, with this interpreter and the "ase" preset on the stub calculators of
tests/stub_calculator.py. The worker normally runs with -I, which hides
PYTHONPATH; the tests drop -I and point PYTHONPATH at the repository so that
`tests.stub_calculator` imports. The "mace" preset's head check runs on a real
MACE-OFF model when ~/.cache/mace/MACE-OFF23_small.model exists; the "uma"
preset runs on UMA when CRYAL_UMA_PYTHON names an interpreter with fairchem-core
(and the checkpoint downloaded or downloadable); "mace_polar" runs on MACE-POLAR-1-M
when CRYAL_MACE_POLAR_PYTHON names an interpreter with mace-torch >= 0.3.16 and
graph_electrostatics; "deepmd" on a DPA-4 OMol model when CRYAL_DEEPMD_PYTHON and
CRYAL_DEEPMD_MODEL are set; "sevennet" on SevenNet-Omni when CRYAL_SEVENNET_PYTHON
names an interpreter with sevenn and torch-dftd.
"""

import contextlib
import io
import json
import logging
import os
import shutil
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
from ase import Atoms
from ase.io import read

from cryal import active_learning as AL
from cryal.backends import backend_class, get_backend, is_batched
from cryal.backends import mlip_worker as MLW
from cryal.backends.base import assigned_gpu
from cryal.config import Config, load_config
from cryal.parallel import atoms_from_dict, atoms_to_dict
from tests.test_genetic import BENZENE, run_config
from tests.test_search import reset_logger

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V0 = 2 * 78.11 / 0.602214076 / 1.05
VOLUME_STUB = {"calculator": "tests.stub_calculator.VolumeStub",
               "calculator_kwargs": {"v0": V0}}
MACE_SMALL = os.path.expanduser("~/.cache/mace/MACE-OFF23_small.model")
#: An interpreter with fairchem-core and access to facebook/UMA, for the uma tests.
UMA_PYTHON = os.environ.get("CRYAL_UMA_PYTHON", "")
#: An interpreter with mace-torch >= 0.3.16 and graph_electrostatics, for MACE-POLAR-1.
POLAR_PYTHON = os.environ.get("CRYAL_MACE_POLAR_PYTHON", "")
#: An interpreter with deepmd-kit, and a DeePMD model with a charge/spin embedding.
DEEPMD_PYTHON = os.environ.get("CRYAL_DEEPMD_PYTHON", "")
DEEPMD_MODEL = os.path.expanduser(os.environ.get("CRYAL_DEEPMD_MODEL", ""))
#: An interpreter with sevenn and torch-dftd, for the sevennet preset.
SEVENNET_PYTHON = os.environ.get("CRYAL_SEVENNET_PYTHON", "")


def mlw_config(out, **kw):
    """run_config with the mlip_worker engine, the ase preset and the volume stub."""
    base = dict(energy_backend="mlip_worker", mlw_python=sys.executable,
                mlw_preset="ase", mlw_kwargs=VOLUME_STUB, mlw_dispersion="none",
                mlw_batch_size=4, log_level="WARNING")
    base.update(kw)
    return run_config(out, **base)


def crystal(n=4):
    """A small periodic structure with no overlaps."""
    pos = [[1.0 + 2.5 * i, 2.0, 2.0] for i in range(n)]
    return Atoms(f"C{n}", positions=pos, cell=np.eye(3) * 12.0, pbc=True)


class Case(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="cryal_mlw_")
        self.out = os.path.join(self.tmp, "run")
        self.flags = mock.patch.object(MLW, "PYTHON_FLAGS", ())
        self.flags.start()
        self.env = mock.patch.dict(os.environ, {"PYTHONPATH": REPO})
        self.env.start()
        MLW._WARNED.clear()
        reset_logger()

    def tearDown(self):
        self.env.stop()
        self.flags.stop()
        reset_logger()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def records(self):
        return json.load(open(os.path.join(self.out, "database.json")))

    def files(self, name):
        found = []
        for root, _, names in os.walk(self.out):
            found += [os.path.join(root, n) for n in names if n == name]
        return sorted(found)


class TestConfig(Case):

    def toml(self, body, engine=True):
        path = os.path.join(self.tmp, "cryal.toml")
        head = f'[general]\nmolecule = "{BENZENE}"\n'
        if engine:
            head += ('[backend]\nengine = "mlip_worker"\n'
                     f'[backend.mlip_worker]\npython = "{sys.executable}"\n'
                     'preset = "ase"\n'
                     'kwargs = { calculator = "tests.stub_calculator.StubCalculator" }\n')
        with open(path, "w") as f:
            f.write(head + body)
        return path

    def test_the_table_is_read_and_the_default_is_a_minimization(self):
        cfg = load_config(self.toml('dispersion = "none"\n'))
        self.assertEqual(cfg.energy_backend, "mlip_worker")
        self.assertEqual(cfg.mlw_stages, [{"type": "minimize"}])
        self.assertEqual((cfg.mlw_dtype, cfg.mlw_batch_size, cfg.mlw_frames_every),
                         ("float64", 16, 0))

    def test_dispersion_has_no_default(self):
        with self.assertRaisesRegex(ValueError, "dispersion"):
            load_config(self.toml(""))

    def test_d3bj_needs_its_functional_and_none_refuses_one(self):
        with self.assertRaisesRegex(ValueError, "dispersion_xc"):
            load_config(self.toml('dispersion = "d3bj"\n'))
        with self.assertRaisesRegex(ValueError, "dispersion_xc"):
            load_config(self.toml('dispersion = "none"\ndispersion_xc = "pbe"\n'))
        cfg = load_config(self.toml('dispersion = "d3bj"\ndispersion_xc = "pbe"\n'))
        self.assertEqual(cfg.mlw_dispersion_xc, "pbe")

    def test_a_preset_this_version_does_not_have_is_refused(self):
        path = self.toml('dispersion = "none"\n')
        text = open(path).read().replace('preset = "ase"', 'preset = "uma"')
        open(path, "w").write(text)
        with self.assertRaisesRegex(ValueError, "preset"):
            load_config(path)

    def test_stages_end_with_a_minimization_and_npt_needs_its_keys(self):
        ok = load_config(self.toml(
            'dispersion = "none"\nstages = [{ type = "npt", temperature = 20, '
            'pressure = 3000, steps = 10 }, { type = "minimize" }]\n'))
        self.assertEqual(ok.mlw_stages[0]["type"], "npt")
        for bad in ('stages = [{ type = "minimize" }, { type = "npt", temperature = 20, '
                    'pressure = 1, steps = 10 }]',
                    'stages = [{ type = "npt", temperature = 20, steps = 10 }, '
                    '{ type = "minimize" }]',
                    'stages = [{ type = "minimize", fmax = 0.1 }]',
                    'stages = [{ type = "anneal" }]'):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                load_config(self.toml('dispersion = "none"\n' + bad + "\n"))

    def test_python_is_expanded_on_the_machine_that_checks_it(self):
        path = self.toml('dispersion = "none"\n')
        text = open(path).read().replace(f'python = "{sys.executable}"',
                                         'python = "~/no_such_env/bin/python"')
        open(path, "w").write(text)
        with self.assertRaises(FileNotFoundError) as e:
            load_config(path)
        self.assertIn(os.path.expanduser("~/no_such_env"), str(e.exception))

    def test_a_level_table_is_accepted(self):
        path = self.toml(
            '[[level]]\nname = "teacher"\nengine = "mlip_worker"\n'
            f'[level.mlip_worker]\npython = "{sys.executable}"\npreset = "ase"\n'
            'kwargs = { calculator = "tests.stub_calculator.StubCalculator" }\n'
            'dispersion = "none"\n', engine=False)
        cfg = load_config(path)
        self.assertEqual(cfg.levels[0]["set"]["mlw_preset"], "ase")

    def uma(self, body):
        path = self.toml(body)
        text = open(path).read().replace('preset = "ase"', 'preset = "uma"')
        open(path, "w").write(text)
        return path

    def test_uma_takes_a_registered_name_and_needs_its_task(self):
        cfg = load_config(self.uma('model = "uma-s-1p2p1"\nhead = "omc"\ndispersion = "none"\n'))
        self.assertEqual((cfg.mlw_model, cfg.mlw_head), ("uma-s-1p2p1", "omc"))
        with self.assertRaisesRegex(ValueError, "head"):
            load_config(self.uma('model = "uma-s-1p2p1"\ndispersion = "none"\n'))
        with self.assertRaises(FileNotFoundError):
            load_config(self.uma('model = "/no/such/uma.pt"\nhead = "omc"\n'
                                 'dispersion = "none"\n'))

    def test_d3_on_a_uma_task_that_already_has_dispersion_is_refused(self):
        for task in ("omc", "omol"):
            with self.subTest(task=task), self.assertRaisesRegex(ValueError, "twice"):
                load_config(self.uma(f'model = "uma-s-1p2p1"\nhead = "{task}"\n'
                                     'dispersion = "d3bj"\ndispersion_xc = "pbe"\n'))
        cfg = load_config(self.uma('model = "uma-s-1p2p1"\nhead = "omat"\n'
                                   'dispersion = "d3bj"\ndispersion_xc = "pbe"\n'))
        self.assertEqual(cfg.mlw_dispersion, "d3bj")

    def test_relaxing_the_cell_with_a_stressless_uma_task_is_warned_about(self):
        cfg = load_config(self.uma('model = "uma-s-1p2p1"\nhead = "omol"\n'
                                   'dispersion = "none"\n'))
        self.assertTrue(any("stress" in w for w in get_backend(cfg).warnings()))

    def polar(self, body):
        path = self.toml(body)
        text = open(path).read().replace('preset = "ase"', 'preset = "mace_polar"')
        open(path, "w").write(text)
        return path

    def test_mace_polar_takes_its_registered_names_and_refuses_d3(self):
        cfg = load_config(self.polar('model = "polar-1-m"\ndispersion = "none"\n'))
        self.assertEqual(cfg.mlw_model, "polar-1-m")
        with self.assertRaises(FileNotFoundError):
            load_config(self.polar('model = "polar-2-m"\ndispersion = "none"\n'))
        with self.assertRaisesRegex(ValueError, "twice"):
            load_config(self.polar('model = "polar-1-m"\ndispersion = "d3bj"\n'
                                   'dispersion_xc = "pbe"\n'))

    def test_deepmd_needs_a_model_file_and_warns_about_omol_models(self):
        model = os.path.join(self.tmp, "DPA4-Neo-OMol25-test.pt")
        open(model, "w").close()
        path = self.toml(f'model = "{model}"\ndispersion = "none"\n')
        text = open(path).read().replace('preset = "ase"', 'preset = "deepmd"')
        open(path, "w").write(text)
        cfg = load_config(path)
        self.assertTrue(any("OMol25" in w and "stress" in w for w in get_backend(cfg).warnings()))
        open(path, "w").write(text.replace(model, model + ".missing"))
        with self.assertRaises(FileNotFoundError):
            load_config(path)

    def sevennet(self, body):
        path = self.toml(body)
        text = open(path).read().replace('preset = "ase"', 'preset = "sevennet"')
        open(path, "w").write(text)
        return path

    def test_sevennet_keywords_d3_on_dispersive_modals_and_pbe_without_d3(self):
        cfg = load_config(self.sevennet('model = "7net-omni"\nhead = "mpa"\ndispersion = "none"\n'))
        self.assertTrue(any("without dispersion" in w for w in get_backend(cfg).warnings()))
        with self.assertRaises(FileNotFoundError):
            load_config(self.sevennet('model = "omni"\nhead = "mpa"\ndispersion = "none"\n'))
        for modal in ("omol25_low", "spice"):
            with self.subTest(modal=modal), self.assertRaisesRegex(ValueError, "twice"):
                load_config(self.sevennet(f'model = "7net-omni"\nhead = "{modal}"\n'
                                          'dispersion = "d3bj"\ndispersion_xc = "pbe"\n'))

    def test_parallel_and_local_gpus_are_accepted(self):
        cfg = load_config(self.toml('dispersion = "none"\n[parallel]\nenabled = true\n'
                                    'local_slots = 2\nlocal_gpus = [0, 1]\n'))
        self.assertFalse(is_batched(cfg))
        self.assertFalse(get_backend(cfg).batched)


class TestTheWorker(Case):

    def backend(self, **kw):
        base = dict(energy_backend="mlip_worker", mlw_python=sys.executable,
                    mlw_preset="ase", mlw_dispersion="none", ase_relax_cell=False)
        base.update(kw)
        cfg = Config(**base)
        return get_backend(cfg, logging.getLogger("cryal.test.mlw"))

    def dirs(self, n):
        out = [os.path.join(self.tmp, "steps", f"cycle000_struct{i:05d}") for i in range(n)]
        return out

    def test_the_energy_is_the_calculators_and_carries_the_identity(self):
        b = self.backend(mlw_kwargs={"calculator": "tests.stub_calculator.StubCalculator",
                                     "calculator_kwargs": {"energy": -1234.5}})
        out = b.relax_batch([crystal(), crystal(3)], self.dirs(2))
        self.assertEqual([o[1] for o in out], [-1234.5, -1234.5])
        ident = out[0][0].info["mlip_identity"]["backend"]
        self.assertEqual((ident["preset"], ident["calculator"], ident["dispersion"]),
                         ("ase", "tests.stub_calculator.StubCalculator", "none"))
        self.assertIn("torch", ident["packages"])
        # One process for the batch, in a directory of its own.
        self.assertEqual(len(self.files("mlip_result.json")), 0)  # (outside self.out)
        batch = [d for d in os.listdir(os.path.join(self.tmp, "steps")) if d.startswith("batch_")]
        self.assertEqual(len(batch), 1)

    def test_a_relaxation_out_of_steps_is_not_kept_and_says_so(self):
        b = self.backend(mlw_kwargs={"calculator": "tests.stub_calculator.StubCalculator",
                                     "calculator_kwargs": {"force": 1.0}},
                         ase_max_steps=3)
        out = b.relax_batch([crystal(), crystal()], self.dirs(2))
        for relaxed, energy, why in out:
            self.assertIsNone(relaxed)
            self.assertIn("not converged", why)
        self.assertEqual(b.relaxation_budget().as_dict()["exhausted"], 2)

    def test_a_worker_that_cannot_build_its_calculator_fails_the_batch_with_its_reason(self):
        b = self.backend(mlw_kwargs={"calculator": "no_such_module.Calculator"})
        out = b.relax_batch([crystal(), crystal()], self.dirs(2))
        for relaxed, energy, why in out:
            self.assertIsNone(relaxed)
            self.assertIn("exited 1", why)
            self.assertIn("no_such_module", why)

    def test_one_structure_runs_in_its_own_directory_with_the_slots_gpu(self):
        b = self.backend(mlw_kwargs={"calculator": "tests.stub_calculator.StubCalculator"})
        step = self.dirs(1)[0]
        os.makedirs(step)
        with assigned_gpu("1"):
            relaxed, energy = b.relax(crystal(), step)
        self.assertEqual(energy, -1000.0)
        self.assertTrue(os.path.exists(os.path.join(step, "mlip_task.json")))
        self.assertIn("CUDA_VISIBLE_DEVICES=1",
                      open(os.path.join(step, "mlip_worker.log")).read())

    def test_frames_are_written_with_energy_forces_and_stress(self):
        b = self.backend(mlw_kwargs={"calculator": "tests.stub_calculator.StubCalculator",
                                     "calculator_kwargs": {"energy": -7.0}},
                         mlw_frames_every=1)
        dirs = self.dirs(2)
        b.relax_batch([crystal(), crystal()], dirs)
        for d in dirs:
            frames = read(os.path.join(d, "frames.extxyz"), index=":")
            self.assertGreaterEqual(len(frames), 2)
            self.assertEqual(frames[-1].info["stage"], "final")
            self.assertAlmostEqual(frames[-1].get_potential_energy(), -7.0)
            self.assertEqual(frames[-1].get_forces().shape, (4, 3))
            self.assertEqual(frames[-1].get_stress().shape, (6,))

    def test_an_npt_stage_runs_before_the_minimization(self):
        b = self.backend(mlw_kwargs={"calculator": "tests.stub_calculator.StubCalculator"},
                         mlw_stages=[{"type": "npt", "temperature": 10.0, "pressure": 1.0,
                                      "steps": 3}, {"type": "minimize"}],
                         mlw_frames_every=1)
        d = self.dirs(1)[0]
        b.relax_batch([crystal(), crystal()], [d, d + "b"])
        stages = {f.info["stage"] for f in read(os.path.join(d, "frames.extxyz"), index=":")}
        self.assertIn("1:npt", stages)
        self.assertIn("final", stages)

    @unittest.skipUnless(os.path.isfile(MACE_SMALL), "needs MACE-OFF23_small.model")
    def test_a_mace_head_the_model_does_not_have_is_refused_not_replaced(self):
        b = self.backend(mlw_preset="mace", mlw_model=MACE_SMALL, mlw_head="omol",
                         mlw_device="cpu")
        out = b.relax_batch([crystal(), crystal()], self.dirs(2))
        self.assertIsNone(out[0][0])
        self.assertIn("not one of this model's heads", out[0][2])


class TestRuns(Case):

    def test_a_serial_run_relaxes_in_batches_and_records_the_model(self):
        AL.run(mlw_config(self.out, num_cycles=1))
        recs = self.records()
        self.assertTrue(recs)
        ids = {r["mlip"]["backend"] for r in recs}
        self.assertEqual(len(ids), 1)
        saved = json.load(open(os.path.join(self.out, MLW.IDENTITY_FILE)))
        self.assertEqual(MLW.short_id(saved["backend"]), ids.pop())
        # 6 initial and 6 per cycle in batches of 4: two worker processes each.
        self.assertEqual(len(self.files("mlip_result.json")), 4)

    def test_a_resumed_run_with_another_model_setting_stops(self):
        AL.run(mlw_config(self.out, num_cycles=1))
        reset_logger()
        with self.assertRaisesRegex(ValueError, "different model"):
            AL.run(mlw_config(self.out, num_cycles=2, resume=True, mlw_dtype="float32"))

    def test_with_parallel_each_slot_relaxes_one_candidate_on_its_gpu(self):
        AL.run(mlw_config(self.out, num_cycles=0, use_parallel=True,
                          parallel_local_slots=2, parallel_local_gpus=["0", "1"]))
        self.assertEqual(len(self.records()), 6)
        logs = self.files("mlip_worker.log")
        self.assertEqual(len(logs), 6)   # one process per candidate, in its step dir
        seen = {line.split("CUDA_VISIBLE_DEVICES=")[1].strip()
                for p in logs for line in open(p) if "CUDA_VISIBLE_DEVICES=" in line}
        self.assertEqual(seen, {"0", "1"})
        self.assertFalse([p for p in self.files("mlip_result.json") if "batch_" in p])

    def chain(self, frames_every=0):
        cfg = mlw_config(self.out, num_cycles=0)
        cfg.levels = [
            {"name": "cheap", "set": dict(energy_backend="ase",
                                          ase_calculator="tests.stub_calculator.VolumeStub",
                                          ase_calculator_kwargs={"v0": V0})},
            {"name": "teacher", "set": dict(energy_backend="mlip_worker",
                                            mlw_python=sys.executable, mlw_preset="ase",
                                            mlw_kwargs=VOLUME_STUB, mlw_dispersion="none",
                                            mlw_batch_size=4,
                                            mlw_frames_every=frames_every)}]
        from cryal.config import BACKEND_FIELDS
        for lv in cfg.levels:
            full = {f: getattr(Config(), f) for f in BACKEND_FIELDS}
            full.update(lv["set"])
            lv["set"] = full
        cfg.energy_backend = "levels"
        return cfg

    def test_in_a_chain_the_model_is_filed_under_its_level(self):
        AL.run(self.chain())
        recs = self.records()
        self.assertTrue(recs)
        for r in recs:
            self.assertEqual(list(r["mlip"]), ["teacher"])
            self.assertEqual(len(r["level_energies"]), 2)

    def test_export_training_by_level_from_the_command_line(self):
        from cryal.cli import main
        AL.run(self.chain(frames_every=1))
        out = os.path.join(self.tmp, "teacher.extxyz")
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main(["export-training", self.out, out, "--level", "teacher"]), 0)
            self.assertEqual(main(["export-training", self.out,
                                   os.path.join(self.tmp, "none.extxyz"),
                                   "--level", "cheap"]), 1)
        frames = read(out, index=":")
        self.assertTrue(frames)
        self.assertEqual({f.info["level"] for f in frames}, {"teacher"})

    def test_export_training_gathers_the_frames(self):
        from cryal.training import export_training
        AL.run(mlw_config(self.out, num_cycles=0, mlw_frames_every=1))
        out = os.path.join(self.tmp, "train.extxyz")
        n = export_training(self.out, out)
        self.assertEqual(n["candidates"], 6)
        frames = read(out, index=":")
        self.assertEqual(len(frames), n["frames"])
        self.assertTrue(all(f.info["step"].startswith("cycle000_") and f.info["kept"] is True
                            and "level" not in f.info for f in frames))
        with self.assertRaises(FileExistsError):
            export_training(self.out, out)


class TestIdentity(Case):

    def ident(self, **kw):
        base = {"preset": "mace", "model": "/m/x.model", "model_sha256": "a" * 64,
                "calculator": None, "head": "omol", "dispersion": "none",
                "dispersion_xc": None, "dtype": "float64", "family_version": "0.3.16",
                "packages": {"torch": "2.12", "ase": "3.26"}, "python": "3.12"}
        base.update(kw)
        return base

    def cfg(self):
        os.makedirs(self.out, exist_ok=True)
        return Config(output_dir=self.out)

    def test_the_first_is_kept_and_the_same_passes(self):
        cfg = self.cfg()
        a = MLW.note_identity(cfg, {"backend": self.ident()})
        b = MLW.note_identity(cfg, {"backend": self.ident()})
        self.assertEqual(a, b)
        self.assertTrue(os.path.exists(os.path.join(self.out, MLW.IDENTITY_FILE)))

    def test_any_strict_change_stops(self):
        cfg = self.cfg()
        MLW.note_identity(cfg, {"backend": self.ident()})
        for k, v in (("model_sha256", "b" * 64), ("head", "spice_wB97M"),
                     ("settings", "single_point"),
                     ("dispersion", "d3bj"), ("dtype", "float32"),
                     ("family_version", "0.3.15"), ("preset", "ase")):
            with self.subTest(field=k), self.assertRaisesRegex(ValueError, k):
                MLW.note_identity(cfg, {"backend": self.ident(**{k: v})})

    def test_other_package_versions_only_warn_once(self):
        cfg = self.cfg()
        log = logging.getLogger("cryal.test.ident")
        MLW.note_identity(cfg, {"backend": self.ident()}, log)
        other = self.ident(packages={"torch": "2.13", "ase": "3.26"})
        with self.assertLogs(log, "WARNING") as cm:
            MLW.note_identity(cfg, {"backend": other}, log)
            MLW.note_identity(cfg, {"backend": other}, log)
        self.assertEqual(len(cm.output), 1)
        self.assertIn("torch", cm.output[0])

    def test_levels_are_kept_apart(self):
        cfg = self.cfg()
        MLW.note_identity(cfg, {"small": self.ident(head="omol")})
        MLW.note_identity(cfg, {"big": self.ident(head="spice_wB97M")})
        saved = json.load(open(os.path.join(self.out, MLW.IDENTITY_FILE)))
        self.assertEqual(set(saved), {"small", "big"})


@unittest.skipUnless(UMA_PYTHON, "set CRYAL_UMA_PYTHON to an interpreter with fairchem-core")
class TestUma(Case):
    """The uma preset against fairchem's calculator called directly, same environment."""

    def test_the_worker_gives_fairchems_own_energy_and_hashes_the_checkpoint(self):
        import subprocess
        a = crystal()
        cfg = Config(energy_backend="mlip_worker", mlw_python=UMA_PYTHON, mlw_preset="uma",
                     mlw_model="uma-s-1p2p1", mlw_head="omc", mlw_dispersion="none",
                     mlw_device="cpu", ase_fmax=100.0, ase_relax_cell=False)
        with mock.patch.object(MLW, "PYTHON_FLAGS", ("-I",)):
            out = get_backend(cfg).relax_batch([a, a.copy()], [os.path.join(self.tmp, "s0"),
                                                               os.path.join(self.tmp, "s1")])
        relaxed, energy, why = out[0]
        self.assertIsNone(why)
        ident = relaxed.info["mlip_identity"]["backend"]
        self.assertEqual(ident["settings"], "single_point_fp64")
        self.assertEqual(len(ident["model_sha256"] or ""), 64)
        direct = subprocess.run(
            [UMA_PYTHON, "-I", "-c",
             "import json,sys\nfrom ase import Atoms\n"
             "from fairchem.core import FAIRChemCalculator, pretrained_mlip\n"
             "d=json.loads(sys.argv[1]); a=Atoms(**d)\n"
             "p=pretrained_mlip.get_predict_unit('uma-s-1p2p1', "
             "inference_settings='single_point_fp64', device='cpu')\n"
             "a.calc=FAIRChemCalculator(p, task_name='omc'); print(repr(a.get_potential_energy()))",
             json.dumps({"symbols": a.get_chemical_symbols(), "positions": a.positions.tolist(),
                         "cell": a.cell.array.tolist(), "pbc": True})],
            capture_output=True, text=True, timeout=600)
        self.assertEqual(direct.returncode, 0, direct.stderr[-2000:])
        self.assertAlmostEqual(energy, float(direct.stdout.strip().splitlines()[-1]), places=8)


@unittest.skipUnless(POLAR_PYTHON, "set CRYAL_MACE_POLAR_PYTHON to an interpreter with "
                                   "mace-torch >= 0.3.16 and graph_electrostatics")
class TestMacePolar(Case):
    """The mace_polar preset against mace_polar() called directly, same environment."""

    def test_the_worker_gives_mace_polars_own_energy_with_ewald_and_neutral_charge(self):
        import subprocess
        a = crystal()
        a.symbols = ["C", "O", "C", "O"]
        cfg = Config(energy_backend="mlip_worker", mlw_python=POLAR_PYTHON,
                     mlw_preset="mace_polar", mlw_model="polar-1-m", mlw_dispersion="none",
                     mlw_device="cpu", ase_fmax=100.0, ase_relax_cell=False)
        with mock.patch.object(MLW, "PYTHON_FLAGS", ("-I",)):
            out = get_backend(cfg).relax_batch([a, a.copy()], [os.path.join(self.tmp, "s0"),
                                                               os.path.join(self.tmp, "s1")])
        relaxed, energy, why = out[0]
        self.assertIsNone(why)
        ident = relaxed.info["mlip_identity"]["backend"]
        self.assertEqual(ident["settings"], {"pbc_handling": "pbc", "charge": 0, "spin": 1})
        self.assertEqual(len(ident["model_sha256"] or ""), 64)
        direct = subprocess.run(
            [POLAR_PYTHON, "-I", "-W", "ignore", "-c",
             "import json,sys\nfrom ase import Atoms\n"
             "from mace.calculators import mace_polar\n"
             "d=json.loads(sys.argv[1]); a=Atoms(**d); a.info.update(charge=0, spin=1)\n"
             "a.calc=mace_polar('polar-1-m', device='cpu', default_dtype='float64', "
             "pbc_handling='pbc')\nprint(repr(a.get_potential_energy()))",
             json.dumps({"symbols": a.get_chemical_symbols(), "positions": a.positions.tolist(),
                         "cell": a.cell.array.tolist(), "pbc": True})],
            capture_output=True, text=True, timeout=600)
        self.assertEqual(direct.returncode, 0, direct.stderr[-2000:])
        self.assertAlmostEqual(energy, float(direct.stdout.strip().splitlines()[-1]), places=8)
        # The spin given in kwargs reaches the structures (the package's own
        # default, 1, would hide a worker that never set it).
        cfg.mlw_kwargs = {"spin": 3}
        with mock.patch.object(MLW, "PYTHON_FLAGS", ("-I",)):
            r3 = get_backend(cfg).relax_batch([a, a.copy()], [os.path.join(self.tmp, "t0"),
                                                              os.path.join(self.tmp, "t1")])
        self.assertEqual(r3[0][0].info["mlip_identity"]["backend"]["settings"]["spin"], 3)
        self.assertGreater(abs(r3[0][1] - energy), 1e-6)


@unittest.skipUnless(DEEPMD_PYTHON and os.path.isfile(DEEPMD_MODEL),
                     "set CRYAL_DEEPMD_PYTHON and CRYAL_DEEPMD_MODEL (a DPA-4 OMol model)")
class TestDeepmd(Case):
    """The deepmd preset against DP() called directly, same environment."""

    def run_worker(self, tag, **kw):
        a = crystal()
        a.symbols = ["C", "O", "C", "O"]
        base = dict(energy_backend="mlip_worker", mlw_python=DEEPMD_PYTHON,
                    mlw_preset="deepmd", mlw_model=DEEPMD_MODEL, mlw_dispersion="none",
                    mlw_device="cpu", ase_fmax=100.0, ase_relax_cell=False)
        base.update(kw)
        with mock.patch.object(MLW, "PYTHON_FLAGS", ("-I",)):
            return a, get_backend(Config(**base)).relax_batch(
                [a, a.copy()], [os.path.join(self.tmp, f"{tag}0"), os.path.join(self.tmp, f"{tag}1")])

    def test_the_worker_gives_dps_own_energy_with_a_neutral_singlet(self):
        import subprocess
        a, out = self.run_worker("s")
        relaxed, energy, why = out[0]
        self.assertIsNone(why)
        ident = relaxed.info["mlip_identity"]["backend"]
        self.assertEqual(ident["settings"], {"freeze": False, "charge": 0, "spin": 1})
        self.assertEqual(ident["dtype"], "model")
        direct = subprocess.run(
            [DEEPMD_PYTHON, "-I", "-W", "ignore", "-c",
             "import json,sys\nimport numpy as np\nfrom ase import Atoms\n"
             "from deepmd.calculator import DP\n"
             "d=json.loads(sys.argv[1]); a=Atoms(**d); a.info['charge_spin']=np.array([0, 1])\n"
             "a.calc=DP(sys.argv[2]); print(repr(float(a.get_potential_energy())))",
             json.dumps({"symbols": a.get_chemical_symbols(), "positions": a.positions.tolist(),
                         "cell": a.cell.array.tolist(), "pbc": True}), DEEPMD_MODEL],
            capture_output=True, text=True, timeout=600)
        self.assertEqual(direct.returncode, 0, direct.stderr[-2000:])
        self.assertAlmostEqual(energy, float(direct.stdout.strip().splitlines()[-1]), places=4)
        # The spin reaches the model (its default, 1, would hide a worker that never set it).
        _, out3 = self.run_worker("t", mlw_kwargs={"spin": 3})
        self.assertGreater(abs(out3[0][1] - energy), 1e-3)

    def test_a_head_on_a_single_task_model_is_refused_not_ignored(self):
        _, out = self.run_worker("h", mlw_head="omol")
        self.assertIsNone(out[0][0])
        self.assertIn("single task", out[0][2])


@unittest.skipUnless(SEVENNET_PYTHON, "set CRYAL_SEVENNET_PYTHON to an interpreter with "
                                      "sevenn and torch-dftd")
class TestSevennet(Case):
    """The sevennet preset against SevenNetCalculator (+ torch-dftd D3) called directly."""

    def run_worker(self, tag, **kw):
        a = crystal()
        a.symbols = ["C", "O", "C", "O"]
        base = dict(energy_backend="mlip_worker", mlw_python=SEVENNET_PYTHON,
                    mlw_preset="sevennet", mlw_model="7net-omni", mlw_head="mpa",
                    mlw_dispersion="d3bj", mlw_dispersion_xc="pbe", mlw_device="cpu",
                    ase_fmax=100.0, ase_relax_cell=False)
        base.update(kw)
        with mock.patch.object(MLW, "PYTHON_FLAGS", ("-I",)):
            return a, get_backend(Config(**base)).relax_batch(
                [a, a.copy()], [os.path.join(self.tmp, f"{tag}0"), os.path.join(self.tmp, f"{tag}1")])

    def test_the_worker_gives_sevennets_own_energy_plus_d3(self):
        import subprocess
        a, out = self.run_worker("s")
        relaxed, energy, why = out[0]
        self.assertIsNone(why)
        ident = relaxed.info["mlip_identity"]["backend"]
        self.assertEqual((ident["head"], ident["dispersion"], ident["dtype"]), ("mpa", "d3bj", "model"))
        self.assertEqual(len(ident["model_sha256"] or ""), 64)
        direct = subprocess.run(
            [SEVENNET_PYTHON, "-I", "-W", "ignore", "-c",
             "import json,sys\nfrom ase import Atoms, units\n"
             "from ase.calculators.mixing import SumCalculator\n"
             "from sevenn.calculator import SevenNetCalculator\n"
             "from torch_dftd.torch_dftd3_calculator import TorchDFTD3Calculator\n"
             "d=json.loads(sys.argv[1]); a=Atoms(**d)\n"
             "a.calc=SumCalculator([SevenNetCalculator('7net-omni', device='cpu', modal='mpa'), "
             "TorchDFTD3Calculator(device='cpu', damping='bj', xc='pbe', cutoff=40.0*units.Bohr)])\n"
             "print(repr(float(a.get_potential_energy())))",
             json.dumps({"symbols": a.get_chemical_symbols(), "positions": a.positions.tolist(),
                         "cell": a.cell.array.tolist(), "pbc": True})],
            capture_output=True, text=True, timeout=600)
        self.assertEqual(direct.returncode, 0, direct.stderr[-2000:])
        self.assertAlmostEqual(energy, float(direct.stdout.strip().splitlines()[-1]), places=4)
        # Without D3 the energy differs: the dispersion really is added.
        _, out0 = self.run_worker("n", mlw_dispersion="none", mlw_dispersion_xc="")
        self.assertGreater(abs(out0[0][1] - energy), 1e-3)

    def test_a_modal_on_a_single_modal_model_is_refused_not_ignored(self):
        _, out = self.run_worker("h", mlw_model="7net-0")
        self.assertIsNone(out[0][0])
        self.assertIn("single modality", out[0][2])


class TestRemote(Case):
    """The pieces a remote worker needs: the model shipped, the identity carried back."""

    def test_a_weights_file_is_a_job_file_and_a_name_is_not(self):
        model = os.path.join(self.tmp, "w.model")
        open(model, "w").close()
        cls = backend_class("mlip_worker")
        self.assertEqual(cls.job_files(Config(mlw_model=model)), {"mlw_model": model})
        self.assertEqual(cls.job_files(Config(mlw_model="uma-s-1p2p1")), {})

    def test_the_identity_survives_the_wire(self):
        a = crystal()
        a.info["mlip_identity"] = {"backend": {"preset": "ase"}}
        self.assertEqual(atoms_from_dict(atoms_to_dict(a)).info["mlip_identity"],
                         {"backend": {"preset": "ase"}})

    def test_the_remote_program_runs_the_worker_and_returns_the_identity(self):
        from cryal import _remote_worker
        cfg = Config(energy_backend="mlip_worker", mlw_python=sys.executable,
                     mlw_preset="ase", mlw_dispersion="none", ase_relax_cell=False,
                     mlw_kwargs={"calculator": "tests.stub_calculator.StubCalculator"},
                     use_parallel=True)
        task_dir = os.path.join(self.tmp, "cycle000_struct00000")
        os.makedirs(task_dir)
        from dataclasses import asdict
        with open(os.path.join(task_dir, "task.json"), "w") as f:
            json.dump({"task_id": "t", "config": asdict(cfg),
                       "atoms": atoms_to_dict(crystal()), "ref_bonds": [],
                       "mol_size": 4}, f)
        with contextlib.redirect_stderr(io.StringIO()):
            rc = _remote_worker.main([task_dir])
        self.assertEqual(rc, 0)
        result = json.load(open(os.path.join(task_dir, "result.json")))
        self.assertTrue(result["ok"])
        self.assertEqual(result["atoms"]["mlip_identity"]["backend"]["preset"], "ase")


if __name__ == "__main__":
    unittest.main()
