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

"""tools/compack_like.py, the article's packing comparison, on known answers.

It was ported from the article's analysis and checked there to give the same
numbers on six validation pairs to the sixth decimal (the two coronene phases
at 20 of 20 and 1.06 Å among them). Here, the controls a comparator must pass
before it is believed: a structure against itself, in another atom order and
setting, is the same packing; two different packings are not.
"""

import contextlib
import io
import os
import shutil
import tempfile
import unittest

import numpy as np
from ase.io import write

from tests.test_genetic import BENZENE, CENTRES, SKEWED, crystal
from tools.compack_like import compack_like, main, same_packing


def benzene(seed):
    return crystal(BENZENE, SKEWED, CENTRES, np.random.default_rng(seed))


class TestControls(unittest.TestCase):

    def test_a_structure_is_its_own_packing_in_any_order_and_origin(self):
        a = benzene(1)
        b = a[np.random.default_rng(5).permutation(len(a))]
        b.translate([1.3, -0.7, 2.1])
        b.wrap()
        n, rmsd, constraints = compack_like(a, b)
        self.assertEqual(n, 20)
        self.assertLess(rmsd, 1e-6)
        self.assertGreater(constraints, 0)
        self.assertTrue(same_packing(a, b))

    def test_two_different_packings_are_told_apart(self):
        self.assertFalse(same_packing(benzene(1), benzene(2)))

    def test_the_command_line_gives_the_verdict(self):
        tmp = tempfile.mkdtemp(prefix="cryal_compack_")
        try:
            paths = [os.path.join(tmp, f"{s}.cif") for s in (1, 2)]
            for s, p in zip((1, 2), paths):
                write(p, benzene(s))
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                main([paths[0], paths[0]])
                main(paths)
            lines = out.getvalue().splitlines()
            self.assertIn("20/20", lines[0])
            self.assertIn(": same packing", lines[0])
            self.assertIn(": different", lines[1])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
