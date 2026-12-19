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
training.py — gather the labelled frames a run saved, for fine-tuning a potential.

With backend.mlip_worker.frames_every = n > 0 (or [level.mlip_worker] in a
[[level]] chain), every n-th step of each relaxation, and its last structure,
are written to frames.extxyz in the candidate's step directory, with the
energy, forces and stress of the potential that relaxed it. CrYAL does not
train anything: `cryal export-training` puts those frames in one extended-XYZ
file, which each family's own training tool reads (mace_run_train,
`dp --pt train ... --finetune`, sevenn).

Every frame is labelled with the run's step name, the level that wrote it
(under a [[level]] chain), and with `kept` — whether that candidate made it
into the database. A rejected relaxation (integrity broken, not converged) is still a correctly
labelled configuration of the teacher; leave it in or filter on `kept`.
"""

import glob
import json
import os
import re

_LEVEL = re.compile(r"^level\d+_(.+)$")


def frame_files(output_dir: str, level: str = None):
    """(step name, level name or None, path) of every frames.extxyz, in step order."""
    out = []
    steps = os.path.join(output_dir, "steps")
    for path in sorted(glob.glob(os.path.join(steps, "**", "frames.extxyz"), recursive=True)):
        rel = os.path.relpath(os.path.dirname(path), steps).split(os.sep)
        name, lv = rel[0], None
        for part in rel[1:]:
            m = _LEVEL.match(part)
            if m:
                lv = m.group(1)
        if level is not None and lv != level:
            continue
        out.append((name, lv, path))
    return out


def kept_steps(output_dir: str) -> set:
    """Step names with a database record (a record's CIF is named after its step)."""
    path = os.path.join(output_dir, "database.json")
    if not os.path.exists(path):
        return set()
    with open(path) as f:
        records = json.load(f)
    return {os.path.splitext(os.path.basename(r["cif_path"]))[0]
            for r in records if r.get("cif_path")}


def export_training(output_dir: str, out_path: str, level: str = None,
                    kept_only: bool = False) -> dict:
    """Write every saved frame of a run to out_path. Returns counts."""
    from ase.io import read, write
    if os.path.exists(out_path):
        raise FileExistsError(f"{out_path} exists; not overwriting it")
    kept = kept_steps(output_dir)
    n_frames, n_files, steps = 0, 0, set()
    for name, lv, path in frame_files(output_dir, level):
        frames = read(path, index=":", format="extxyz")
        is_kept = name in kept
        if kept_only and not is_kept:
            continue
        for a in frames:
            a.info["step"] = name
            # Only when there is one: an empty value would garble the
            # extended-XYZ comment line and swallow the next key.
            if lv:
                a.info["level"] = lv
            a.info["kept"] = is_kept
        write(out_path, frames, format="extxyz", append=True)
        n_frames += len(frames)
        n_files += 1
        steps.add(name)
    return {"frames": n_frames, "files": n_files, "candidates": len(steps)}
