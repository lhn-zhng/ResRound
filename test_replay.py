"""Small CPU tests. For a full replay use python3 generate.py --check-only."""

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import generate as g


class Checks(unittest.TestCase):
    def test_schedule(self):
        rows = list(g.schedule())
        self.assertEqual(len(rows), 290)
        self.assertEqual(sum(n if mode == "ones" else n * 2 for _, mode, _, n, _ in rows), g.NUMEL)
        groups = {key: offset for key, _, offset, _, _ in rows}
        self.assertEqual(groups["layers.0.proj.weight"], 169)
        self.assertEqual(groups["layers.0.qkv.weight"], 174)
        self.assertEqual(groups["layers.35.fc2.weight"], 1778)

    def test_payload(self):
        data = g.Extras(g.BASE / "replay.dat", g.EXTRAS_SHA)
        self.assertTrue(data.block().startswith(b"PK"))
        with self.assertRaises(ValueError):
            g.Extras(g.BASE / "replay.dat", "0" * 64)

    def test_first_page(self):
        with tempfile.TemporaryDirectory() as td:
            fill = g.Cpu(td, 2)
            b = fill(24, 0, 0, g.SCALE)
            self.assertEqual(bytes(b[:10]).hex(), "4a3c81bcf53b653ca43a")
            self.assertNotEqual(b, fill(24, 1, 0, g.SCALE))

    def test_run_checks(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "metrics.jsonl"
            cfg = dict(event="start", step=0, init="megatron-tp2-step0-v1", world=8, recipe="bf16")
            audit = dict(event="audit", step=0, sha256=g.PARAMETERS, replicas=8)

            def write(*events):
                path.write_text("".join(json.dumps(x) + "\n" for x in events))

            write(cfg, audit)
            with contextlib.redirect_stdout(io.StringIO()):
                g.verify_run(path.parent)
            for wrong in (dict(sha256="0" * 64), dict(replicas=4), dict(step=1)):
                write(cfg, {**audit, **wrong})
                with self.assertRaises(ValueError):
                    g.verify_run(path)
            write(cfg, audit, audit)
            with self.assertRaises(ValueError):
                g.verify_run(path)
            with self.assertRaises(ValueError):
                g.verify_file(path)


if __name__ == "__main__":
    unittest.main()
