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

"""[parallel] local_gpus: the local slots spread over the machine's GPUs.

Without it every local slot's LAMMPS lands on GPU 0. With it each slot always
uses the same GPU, taken in turn from the list, and the engine's process gets
it as CUDA_VISIBLE_DEVICES. The tests check the assignment, that it reaches a
real subprocess started by the lammps_mace backend, that it is refused for
engines it cannot reach, and the warnings that say when the setting is off.
"""

import logging
import os
import shutil
import tempfile
import threading
import unittest
from unittest import mock

from cryal.backends.base import assigned_gpu, gpu_env
from cryal.config import Config, load_config
from cryal.parallel import WorkerPool, build_pool
from tests.test_parallel import RecordingBackend, quiet_logger, structure


class GpuRecordingBackend(RecordingBackend):
    """Remembers, per candidate, the GPU a subprocess started now would get."""

    def __init__(self):
        super().__init__()
        self.gpu_of = {}

    def evaluate(self, atoms, step_dir, ref_bonds, mol_size, logger=None):
        with self._lock:
            self.gpu_of[os.path.basename(step_dir)] = gpu_env({}).get("CUDA_VISIBLE_DEVICES")
        return super().evaluate(atoms, step_dir, ref_bonds, mol_size, logger)


class Base(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="cryal_gpus_")
        self.logger = quiet_logger()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def toml(self, body):
        script = os.path.join(self.tmp, "in.lammps")
        open(script, "w").close()
        path = os.path.join(self.tmp, "cryal.toml")
        with open(path, "w") as f:
            f.write('[general]\nmolecule = "examples/benzene.xyz"\n'
                    f'[backend.lammps]\ninput = "{script}"\n' + body)
        return path


class TestTheKey(Base):

    def test_numbers_and_uuids_are_read_as_written(self):
        cfg = load_config(self.toml('[parallel]\nenabled = true\nlocal_slots = 2\n'
                                    'local_gpus = [1, "GPU-1234-abcd"]\n'))
        self.assertEqual(cfg.parallel_local_gpus, ["1", "GPU-1234-abcd"])

    def test_a_gpu_named_twice_is_refused(self):
        with self.assertRaisesRegex(ValueError, "each GPU once"):
            load_config(self.toml('[parallel]\nenabled = true\nlocal_gpus = [0, 0]\n'))

    def test_it_needs_parallel_enabled(self):
        with self.assertRaisesRegex(ValueError, "parallel.enabled is false"):
            load_config(self.toml('[parallel]\nlocal_gpus = [0, 1]\n'))

    def test_an_in_process_engine_is_refused(self):
        body = ('[parallel]\nenabled = true\nlocal_gpus = [0, 1]\n')
        path = os.path.join(self.tmp, "cryal.toml")
        with open(path, "w") as f:
            f.write('[general]\nmolecule = "examples/benzene.xyz"\n'
                    '[backend]\nengine = "ase"\n[backend.ase]\n'
                    'calculator = "tests.stub_calculator.StubCalculator"\n' + body)
        with self.assertRaisesRegex(ValueError, 'engine = "ase" cannot be put on a GPU'):
            load_config(path)

    def test_a_chain_with_one_in_process_level_is_refused_naming_it(self):
        script = os.path.join(self.tmp, "in.lammps")
        open(script, "w").close()
        path = os.path.join(self.tmp, "cryal.toml")
        with open(path, "w") as f:
            f.write('[general]\nmolecule = "examples/benzene.xyz"\n'
                    '[parallel]\nenabled = true\nlocal_gpus = [0, 1]\n'
                    f'[[level]]\nname = "small"\nengine = "lammps_mace"\n'
                    f'[level.lammps]\ninput = "{script}"\n'
                    '[[level]]\nname = "dft"\nengine = "ase"\n[level.ase]\n'
                    'calculator = "tests.stub_calculator.StubCalculator"\n')
        with self.assertRaisesRegex(ValueError, r"level 2 \(dft, ase\)"):
            load_config(path)

    def test_a_chain_of_lammps_levels_is_accepted(self):
        script = os.path.join(self.tmp, "in.lammps")
        open(script, "w").close()
        path = os.path.join(self.tmp, "cryal.toml")
        level = ('[[level]]\nname = "{n}"\nengine = "lammps_mace"\n'
                 f'[level.lammps]\ninput = "{script}"\n')
        with open(path, "w") as f:
            f.write('[general]\nmolecule = "examples/benzene.xyz"\n'
                    '[parallel]\nenabled = true\nlocal_slots = 2\nlocal_gpus = [0, 1]\n'
                    + level.format(n="small") + level.format(n="medium"))
        self.assertEqual(load_config(path).parallel_local_gpus, ["0", "1"])


class TestTheThreadsGpu(unittest.TestCase):

    def test_outside_a_slot_nothing_is_chosen(self):
        self.assertNotIn("CUDA_VISIBLE_DEVICES", gpu_env({}))

    def test_inside_it_is_set_and_restored_after(self):
        with assigned_gpu("1"):
            self.assertEqual(gpu_env({})["CUDA_VISIBLE_DEVICES"], "1")
            with assigned_gpu(None):
                self.assertNotIn("CUDA_VISIBLE_DEVICES", gpu_env({}))
            self.assertEqual(gpu_env({})["CUDA_VISIBLE_DEVICES"], "1")
        self.assertNotIn("CUDA_VISIBLE_DEVICES", gpu_env({}))

    def test_two_threads_do_not_see_each_others_gpu(self):
        seen, ready = {}, threading.Barrier(2)

        def slot(device):
            with assigned_gpu(device):
                ready.wait()                       # both inside at once
                seen[device] = gpu_env({})["CUDA_VISIBLE_DEVICES"]

        threads = [threading.Thread(target=slot, args=(d,)) for d in ("0", "1")]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(seen, {"0": "0", "1": "1"})


class TestThePool(Base):

    def pool(self, backend, slots, gpus, logger=None):
        cfg = Config(use_parallel=True, parallel_local_slots=slots,
                     parallel_local_gpus=list(gpus))
        return WorkerPool(cfg, backend, logger or self.logger).start()

    def test_slots_take_the_gpus_in_turn_and_keep_them(self):
        backend = GpuRecordingBackend()
        pool = self.pool(backend, 4, ["0", "1"])
        self.assertEqual(sorted((s.number, s.device) for s in list(pool._slots.queue)),
                         [(1, "0"), (2, "1"), (3, "0"), (4, "1")])
        tasks = [(i, os.path.join(self.tmp, f"c{i}"), structure(i)) for i in range(12)]
        pool.evaluate_all(tasks, ref_bonds=[], mol_size=4)
        self.assertEqual(len(backend.gpu_of), 12)
        self.assertEqual(set(backend.gpu_of.values()), {"0", "1"})

    def test_without_the_key_nothing_changes(self):
        backend = GpuRecordingBackend()
        pool = self.pool(backend, 2, [])
        pool.evaluate_all([(0, os.path.join(self.tmp, "c0"), structure())], [], 4)
        self.assertEqual(backend.gpu_of, {"c0": None})

    def logged(self, slots, gpus, env=None):
        logger = logging.getLogger("cryal.test.gpus.log")
        logger.propagate = False
        with mock.patch.dict(os.environ, env or {}, clear=False):
            if env is None:
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            with self.assertLogs(logger, level=logging.INFO) as caught:
                self.pool(RecordingBackend(), slots, gpus, logger)
        return caught.output

    def test_the_log_says_which_slot_runs_where(self):
        out = self.logged(2, ["0", "1"])
        self.assertTrue(any("local#1 → GPU 0, local#2 → GPU 1" in o for o in out), out)
        self.assertFalse(any(o.startswith("WARNING") for o in out), out)

    def test_an_uneven_spread_is_warned_about(self):
        out = self.logged(3, ["0", "1"])
        self.assertTrue(any("one relaxation more" in o for o in out), out)

    def test_unused_gpus_are_warned_about(self):
        out = self.logged(1, ["0", "1", "2"])
        self.assertTrue(any("GPU(s) 1, 2 will not be used" in o for o in out), out)

    def test_an_inherited_cuda_visible_devices_is_warned_about(self):
        out = self.logged(2, ["0", "1"], env={"CUDA_VISIBLE_DEVICES": "2,3"})
        self.assertTrue(any("CUDA_VISIBLE_DEVICES=2,3 is already set" in o
                            and "as nvidia-smi does" in o for o in out), out)

    def test_one_local_slot_with_a_gpu_is_not_turned_serial(self):
        # The serial path chooses no GPU, so a single pinned slot must stay
        # in the pool or local_gpus = [1] would quietly run on GPU 0.
        cfg = Config(use_parallel=True, parallel_local_slots=1, parallel_local_gpus=["1"])
        pool = build_pool(cfg, GpuRecordingBackend(), self.logger)
        self.assertIsNotNone(pool)
        pool.close()
        cfg.parallel_local_gpus = []
        self.assertIsNone(build_pool(cfg, GpuRecordingBackend(), self.logger))


class TestLammpsGetsIt(Base):
    """The lammps_mace backend, with a command that only reports its GPU."""

    def test_the_subprocess_inherits_the_slots_gpu(self):
        from cryal.backends import get_backend
        script = os.path.join(self.tmp, "in.lammps")
        open(script, "w").close()
        # Everything after '#' is a comment, '-in in.lammps' included.
        cfg = Config(energy_backend="lammps_mace", lammps_input=script,
                     lammps_command='echo "${CUDA_VISIBLE_DEVICES-unset}" > gpu.txt; false #',
                     spec_order=["C"])
        backend = get_backend(cfg, self.logger)
        for device, expected in (("1", "1"), (None, "unset")):
            step = os.path.join(self.tmp, f"step_{expected}")
            os.makedirs(step)
            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
                with assigned_gpu(device):
                    backend.relax(structure(), step)
            with open(os.path.join(step, "gpu.txt")) as f:
                self.assertEqual(f.read().strip(), expected)


if __name__ == "__main__":
    unittest.main()
