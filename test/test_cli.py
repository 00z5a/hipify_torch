import contextlib
import io
import os
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import hipify_cli


class TestCliIncludes(unittest.TestCase):
    def hipified(self, *patterns):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = os.path.realpath(tmp)
            proj = os.path.join(tmp, 'proj')
            out = os.path.join(tmp, 'out')
            names = ['csrc/a.cu', 'kernels/b.cu', 'other/c.cu']
            for name in names:
                os.makedirs(os.path.join(proj, os.path.dirname(name)))
                with open(os.path.join(proj, name), 'w') as f:
                    f.write('int f(void **p) { return cudaMalloc(p, 4); }\n')
            argv = [
                'hipify_cli.py',
                '--project-directory', proj,
                '--output-directory', out,
                '--dump-dict-file', os.path.join(tmp, 'dump.txt'),
                '--includes', ';'.join(os.path.join(proj, p) for p in patterns),
            ]
            with mock.patch.object(sys, 'argv', argv), \
                    contextlib.redirect_stdout(io.StringIO()):
                hipify_cli.main()
            return [n for n in names
                    if os.path.exists(os.path.join(out, n[:-3] + '.hip'))]

    def test_glob(self):
        self.assertEqual(self.hipified('csrc/*'), ['csrc/a.cu'])

    def test_single_file(self):
        self.assertEqual(self.hipified('csrc/a.cu'), ['csrc/a.cu'])

    def test_character_class(self):
        self.assertEqual(self.hipified('csrc/a.c[uh]'), ['csrc/a.cu'])

    def test_multiple_patterns(self):
        self.assertEqual(self.hipified('csrc/*', 'kernels/b.cu'),
                         ['csrc/a.cu', 'kernels/b.cu'])


if __name__ == '__main__':
    unittest.main()
