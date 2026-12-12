import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from graph import preset, analyze, export, number, hf, import_python
from worker import execute, AtlasModel, torch
from telemetry import Sensors, on_wine


class Engine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_export(self):
        for i in range(4):
            graph = preset(i)
            if i == 1:
                graph["nodes"][1].update(share=True)
            model = AtlasModel(graph)
            self.assertEqual(
                sum(p.numel() for p in model.parameters()), analyze(graph)["params"]
            )
            code = export(graph)
            ns = {}
            exec(compile(code, "exported.py", "exec"), ns)
            restored = ns["AtlasModel"]()
            restored.load_state_dict(model.state_dict())
            x = torch.randn(2, 8, 64) if i == 2 else torch.randint(0, 256, (2, 8))
            torch.testing.assert_close(restored(x), model(x))
            model(x).mean().backward()
            self.assertTrue(
                all(
                    torch.isfinite(p.grad).all()
                    for p in model.parameters()
                    if p.grad is not None
                )
            )

    def test_source_import(self):
        with tempfile.TemporaryDirectory() as d:
            sentinel = Path(d) / "side_effect"
            g = import_python(
                f"open({str(sentinel)!r},'w')\nmodel=nn.Sequential(nn.Linear(64,32,bias=False),nn.GELU(),nn.LayerNorm(32))"
            )
            self.assertFalse(sentinel.exists())
            self.assertEqual(import_python(export(g)), g)
            self.assertEqual(AtlasModel(g)(torch.rand(1, 1, 64)).shape, (1, 1, 32))
            with self.assertRaises(ValueError):
                import_python("model=nn.Sequential(nn.Linear(64,10))")

    def test_restricted(self):
        with patch.dict(os.environ, {"ATLAS_RESTRICTED": "1"}):
            with self.assertRaises(PermissionError):
                execute(preset(), weights="untrusted.pt")
            g = preset()
            g["nodes"][1]["kind"] = "Custom"
            with self.assertRaises(PermissionError):
                execute(g)

    def test_save_failure(self):
        from storage import atomic_save

        with tempfile.TemporaryDirectory() as d:
            target = Path(d) / "graph.json"
            atomic_save(target, "original")
            with (
                patch("storage.os.replace", side_effect=OSError("locked")),
                self.assertRaises(OSError),
            ):
                atomic_save(target, "changed")
            self.assertEqual(target.read_text(), "original")
            self.assertEqual(list(Path(d).iterdir()), [target])

    def test_cost(self):
        graph = preset(2)
        a = analyze(graph)
        self.assertEqual(a["ops"], 2 * 32 * 2 * (64 * 64 * 2 + 64 * 256))
        self.assertEqual(
            [number(1000**i).split(" ")[1] for i in range(6)],
            ["", "K", "M", "G", "T", "P"],
        )
        graph = preset(3)
        self.assertLess(analyze(graph)["active"], analyze(graph)["params"])

    def test_validation(self):
        g = preset()
        g["nodes"][2]["config"]["heads"] = 3
        with self.assertRaisesRegex(ValueError, "heads"):
            analyze(g)
        g = preset()
        g["nodes"][0]["inputs"] = [5]
        with self.assertRaisesRegex(ValueError, "Cycle"):
            analyze(g)
        g = preset()
        g["nodes"][3]["inputs"] = [2]
        with self.assertRaisesRegex(ValueError, "Connect"):
            analyze(g)

    def test_llama(self):
        g = hf(
            dict(
                model_type="llama",
                hidden_size=64,
                num_attention_heads=4,
                num_key_value_heads=1,
                intermediate_size=96,
                num_hidden_layers=1,
                vocab_size=128,
            )
        )
        model = AtlasModel(g)
        self.assertEqual(
            analyze(g)["params"], sum(p.numel() for p in model.parameters())
        )
        self.assertEqual(model(torch.ones((2, 8), dtype=torch.long)).shape, (2, 8, 128))

    def test_trace_benchmark(self):
        messages = []

        def emit(**m):
            messages.append(m)

        g = preset()
        with tempfile.TemporaryDirectory() as d:
            path = str(Path(d) / "state.safetensors")
            r = execute(g, "Training", warm=0, steps=4, emit=emit, output=path)
            e = messages[1]["events"][2]
            self.assertEqual(len(e["heat"]), 32)
            self.assertGreater(e["grad"], 0)
            self.assertGreater(e["ms"], 0)
            self.assertEqual(sum(e["hist"]), 4096)
            self.assertAlmostEqual(r["rate"], analyze(g)["ops"] * 4 / sum(r["times"]))
            b = execute(g, "Training", benchmark=True, steps=4, emit=emit)
            self.assertEqual(r["losses"], b["losses"])
            self.assertEqual(len(b["validation"]), 2)
            result = execute(
                g, "Generate", benchmark=True, steps=3, weights=path, emit=emit
            )
            self.assertEqual(len(result["tokens"]), 3)
            self.assertGreater(result["ttft"], 0)
            self.assertEqual(result["tps"], 6 / result["seconds"])
            torch.save(AtlasModel(g).state_dict(), path + ".pt")
            execute(g, steps=1, weights=path + ".pt", emit=emit)

    def test_operator_profiler(self):
        if on_wine():
            with self.assertRaisesRegex(ValueError, "native Windows"):
                execute(preset(), steps=2, profile=True)
            return
        messages = []
        execute(preset(), steps=2, profile=True, emit=lambda **m: messages.append(m))
        self.assertTrue(any("profile" in m for m in messages))

    def test_sensors(self):
        s = Sensors()
        time.sleep(0.2)
        m = s.sample()
        print("Local sensors", m, s.error)
        self.assertGreater(m["RAM"], 0)
        self.assertTrue(0 <= m["CPU"] <= 100)
        if not s.gpu:
            self.assertNotIn("GPU", m)

    @unittest.skipUnless(torch.cuda.is_available(), "NVIDIA CUDA unavailable")
    def test_cuda(self):
        self.assertIn("GPU", Sensors().sample())
        self.assertGreater(
            execute(preset(), device="CUDA", steps=2, emit=lambda **m: None)["peak"], 0
        )


class Desktop(unittest.TestCase):
    def test_studio(self):
        import forge
        from PySide6.QtTest import QTest
        from PySide6.QtCore import Qt

        app = forge.application()
        with tempfile.TemporaryDirectory() as d, patch.object(forge, "HOME", Path(d)):
            w = forge.Forge()
            try:
                w.show()
                QTest.qWait(170)
                w.canvas.fit()
                w.change("add", ("GELU", None))
                self.assertTrue(w.a)
                w.history(False)
                self.assertEqual(len(w.g["nodes"]), 6)
                w.change("disconnect", 2)
                self.assertFalse(w.a)
                w.change("link", (1, 2))
                self.assertTrue(w.a)
                w.batch.setValue(3)
                app.processEvents()
                self.assertEqual(w.a["rows"][2]["shape"], (3, 32, 64))
                w.toggle_theme()
                app.processEvents()
                for i in range(6):
                    w.goto(i)
                    app.processEvents()
                w.goto(0)
                w.canvas.fit()
                b = w.canvas.blocks[1]
                pos = w.canvas.mapFromScene(b.pos() + forge.QPointF(40, 25))
                QTest.mouseClick(w.canvas.viewport(), Qt.LeftButton, pos=pos)
                self.assertEqual(w.selected, 1)
                f = str(Path(d) / "graph.json")
                with patch.object(
                    forge.QFileDialog, "getSaveFileName", return_value=(f, "")
                ):
                    w.save()
                w.replace(preset(2))
                with patch.object(
                    forge.QFileDialog, "getOpenFileName", return_value=(f, "")
                ):
                    w.open()
                self.assertEqual(w.g["name"], "graph")
                w.warn = lambda msg: print("UI error", msg)
                w.steps.setValue(2)
                w.dispatch()
                for _ in range(1200):
                    if w.proc is None:
                        break
                    QTest.qWait(50)
                self.assertTrue(w.done)
                self.assertEqual(len(w.trace.events), 12)
                w.trace.pause()
                w.trace.inspect(2)
                self.assertEqual(w.trace.view.active, 2)
                w.trace.replay()
                QTest.qWait(270)
                self.assertGreater(w.trace.pos.value(), 0)
                self.assertEqual(w.session["CPU · FP32"][0], w.a["ops"] * 2)
            finally:
                w.close()
                app.processEvents()
