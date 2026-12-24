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
relaxed_symmetry.py — add space_group_relaxed to a database written without it.

    python tools/relaxed_symmetry.py AL_results/
    python tools/relaxed_symmetry.py AL_results/database.json -o elsewhere.json

CrYAL records the space group spglib finds in every relaxed structure
(`space_group_relaxed`, at 0.01, 0.1 and 0.2 Å; see docs/MANUAL.md). A run
from before that field existed has its relaxed structures as CIF files; this
reads them and writes a copy of the database with the field filled in, the
same values a current run would have recorded.

The original database is never modified: the copy goes to
database_relaxed_sg.json next to it (or to -o), and an existing file there is
not overwritten. Records that already carry the field keep it. A record whose
CIF cannot be found gets `space_group_relaxed: null` -- not a dict of nulls,
which would mean that spglib looked and found nothing -- and is counted in the
summary.
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ase.io import read                                  # noqa: E402

from cryal.utils import RELAXED_SYMPREC, relaxed_space_groups   # noqa: E402

OUTPUT_NAME = "database_relaxed_sg.json"


def resolve_cif(path: str, run_dir: str):
    """The CIF of a record, or None. Paths are written relative to where the
    run was started, so fall back to structures/ next to the database."""
    if os.path.exists(path):
        return path
    alt = os.path.join(run_dir, "structures", os.path.basename(path))
    return alt if os.path.exists(alt) else None


def fill(records, run_dir):
    """Add space_group_relaxed where it is missing. Returns (added, kept, missing)."""
    added = kept = missing = 0
    for r in records:
        if 'space_group_relaxed' in r:
            kept += 1
            continue
        cif = resolve_cif(r.get('cif_path', ''), run_dir)
        if cif is None:
            r['space_group_relaxed'] = None
            missing += 1
            continue
        r['space_group_relaxed'] = relaxed_space_groups(read(cif))
        added += 1
    return added, kept, missing


def summary(records):
    """How many kept their generation group, by tolerance (records with both)."""
    both = [r for r in records
            if r.get('space_group') is not None and r.get('space_group_relaxed')]
    if not both:
        return "  no record has both a generation group and a relaxed one"
    parts = []
    for p in RELAXED_SYMPREC:
        same = sum(r['space_group_relaxed'].get(str(p)) == r['space_group'] for r in both)
        parts.append(f"{p} Å {same}/{len(both)} ({100 * same / len(both):.1f} %)")
    return "  kept the generation group: " + ", ".join(parts)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("run", help="run directory (or its database.json)")
    p.add_argument("-o", "--output",
                   help=f"where to write the copy (default: {OUTPUT_NAME} next to the database)")
    a = p.parse_args(argv)

    run_dir = a.run if os.path.isdir(a.run) else os.path.dirname(a.run)
    db_path = os.path.join(run_dir, "database.json") if os.path.isdir(a.run) else a.run
    out = a.output or os.path.join(run_dir, OUTPUT_NAME)
    if os.path.abspath(out) == os.path.abspath(db_path):
        raise SystemExit("refusing to write over the database itself; give another -o")
    if os.path.exists(out):
        raise SystemExit(f"{out} exists; not overwriting it")

    with open(db_path) as f:
        records = json.load(f)
    added, kept, missing = fill(records, run_dir)
    with open(out, "w") as f:
        json.dump(records, f, indent=2)

    print(f"{db_path}: {len(records)} records; {added} read from their CIF, "
          f"{kept} already had the field, {missing} without a CIF")
    print(summary(records))
    print(f"written to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
