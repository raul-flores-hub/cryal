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
lammps_mace.py — relaxation by an external LAMMPS process.

This is the backend used for the run reported in the accompanying article:
LAMMPS driving MACE-OFF23 through the mliap-unified pair style, with the
MD-NPT + minimization protocol written in the user's LAMMPS input script.

Each relax() call:
  1. writes the structure as a LAMMPS data file (structure.data)
  2. copies the user's input script into the step directory
  3. runs LAMMPS there
  4. reads back the relaxed structure (minimized.data) and energy (energy.dat)

The pre-relaxation gate, the energy sanity bound and the molecular-integrity
check are not here: they belong to every backend and live in base.evaluate().
"""

import os
import sysconfig
import subprocess
import shutil
import warnings

from ase.io import read, write

from . import register
from .base import EnergyBackend, gpu_env

warnings.filterwarnings('ignore')


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _write_lammps_data(atoms, filepath: str, spec_order):
    """
    Write ASE Atoms to a LAMMPS data file (atomic style, triclinic cell).
    spec_order maps element symbols to LAMMPS atom types.

    force_skew writes the tilt factors even when they are zero. Without it a
    cell with right angles (orthorhombic, tetragonal, cubic) is read as an
    orthogonal box, and the `fix npt ... tri` stage of the LAMMPS input dies
    with "Can not specify Pxy/Pxz/Pyz in fix npt with non-triclinic box".
    The same as `change_box all triclinic` after read_data: it changes how
    the box is stored, not the cell.
    """
    write(filepath, atoms, format='lammps-data', specorder=spec_order,
          force_skew=True)


def _z_of_type(spec_order):
    """Map LAMMPS atom types to atomic numbers for ASE reader."""
    from ase.data import atomic_numbers
    return {i + 1: atomic_numbers.get(sym, 6)
            for i, sym in enumerate(spec_order)}


def _lammps_env():
    """
    Build the environment for the LAMMPS subprocess.

    The MACE-OFF mliap-unified pair style runs inside LAMMPS's embedded Python
    interpreter, which must `import lammps`. That module lives in the venv that
    runs CrYAL (mace-env), so we expose its site-packages via PYTHONPATH. This
    makes the run work whether or not the venv was activated in the shell.
    """
    env = os.environ.copy()
    purelib = sysconfig.get_paths().get("purelib")
    parts = [p for p in (purelib, env.get("PYTHONPATH")) if p]
    if parts:
        env["PYTHONPATH"] = os.pathsep.join(parts)
    return env


# ---------------------------------------------------------------------------
# Backend
# ---------------------------------------------------------------------------

@register
class LammpsMaceBackend(EnergyBackend):
    """LAMMPS as an external process, driven by the user's input script."""

    name = "lammps_mace"
    aliases = ("lammps",)

    #: seconds before a single structure is abandoned
    timeout = 1800

    #: Every call is a separate `lmp` process that reads and writes nothing
    #: outside its own step directory, so concurrent calls cannot collide.
    thread_safe = True

    #: The lmp process is started per relaxation, so it can be given a GPU.
    honours_local_gpus = True

    @classmethod
    def validate_config(cls, cfg):
        if not os.path.exists(cfg.lammps_input):
            raise FileNotFoundError(f"backend.lammps.input not found: {cfg.lammps_input}")

    @classmethod
    def job_files(cls, cfg) -> dict:
        # The input script is the protocol: MD-NPT then minimize, the pair
        # style, the model. A remote worker must run the same one.
        return {"lammps_input": cfg.lammps_input}

    @classmethod
    def required_commands(cls, cfg) -> list:
        # backend.lammps.command carries the Kokkos flags; the executable is the head.
        command = (getattr(cfg, "lammps_command", "") or "lmp").split()
        return [command[0]] if command else []

    def describe(self) -> str:
        return f"{self.name} — {self.cfg.lammps_command} -in {self.cfg.lammps_input}"

    def relax(self, atoms, step_dir: str, logger=None):
        logger = logger or self.logger
        cfg = self.cfg

        struct_path = os.path.join(step_dir, "structure.data")
        minim_path  = os.path.join(step_dir, "minimized.data")
        energy_path = os.path.join(step_dir, "energy.dat")
        lammps_out  = os.path.join(step_dir, "lammps.output")

        # Write input structure
        try:
            _write_lammps_data(atoms, struct_path, cfg.spec_order)
        except Exception as e:
            return self._reject(logger, f"failed to write structure.data — {e}")

        # Copy LAMMPS input to step directory
        lmp_input_local = os.path.join(step_dir, os.path.basename(cfg.lammps_input))
        shutil.copy(cfg.lammps_input, lmp_input_local)

        # Run LAMMPS
        cmd = f"{cfg.lammps_command} -in {os.path.basename(cfg.lammps_input)}"
        try:
            with open(lammps_out, 'w') as out:
                result = subprocess.run(
                    cmd, shell=True, cwd=step_dir,
                    stdout=out,
                    stderr=subprocess.STDOUT,
                    env=gpu_env(_lammps_env()),
                    timeout=self.timeout
                )
        except subprocess.TimeoutExpired:
            return self._reject(logger, f"timed out after {self.timeout} s")
        except Exception as e:
            return self._reject(logger, f"execution error — {e}")

        if result.returncode != 0:
            return self._reject(logger, f"lmp exited {result.returncode} "
                                        f"(see lammps.output in {step_dir})")

        # Read results
        if not os.path.exists(minim_path) or not os.path.exists(energy_path):
            return self._reject(logger, f"output files missing in {step_dir}")

        try:
            relaxed = read(minim_path, format='lammps-data',
                           style='atomic', Z_of_type=_z_of_type(cfg.spec_order))
            with open(energy_path) as f:
                energy = float(f.read().strip())
        except Exception as e:
            return self._reject(logger, f"could not read output — {e}")

        return relaxed, energy
