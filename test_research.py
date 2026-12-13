import json
from pathlib import Path
import tempfile
import unittest
from worker import execute, AtlasModel, torch
from graph import preset, analyze, hf, QUANT, export
from formats import train_tokenizer, encode, decode, convert, load_state
from safetensors.torch import load_file
from experiments import run_task, diagnose, compare


def run(g, **options):
    return execute(g, emit=lambda **msg: None, benchmark=True, **options)


class Research(unittest.TestCase):
    def setUp(self):
        self.home = tempfile.TemporaryDirectory()
        self.addCleanup(self.home.cleanup)
        self.d = Path(self.home.name)
        self.g = preset()

    def test_exact_resume(self):
        args = dict(
            mode="Training",
            lr=0.002,
            schedule="Cosine",
            dataset="sample",
            validation_batches=2,
        )
        path = str(self.d / "checkpoint.safetensors")
        baseline = run(self.g, steps=5, **args)
        a = run(self.g, steps=2, checkpoint=path, **args)
        b = run(self.g, steps=3, resume=path, **args)
        self.assertEqual(a["losses"] + b["losses"], baseline["losses"])
        self.assertEqual(b["evaluation"], baseline["evaluation"])
        with self.assertRaisesRegex(ValueError, "match"):
            run(self.g, steps=1, resume=path, **dict(args, lr=0.01))

    def test_formats(self):
        for fmt in QUANT:
            g = dict(self.g, quant=fmt)
            r = run(g, steps=2, mode="Training", warm=0)
            self.assertTrue(0 <= r["evaluation"]["accuracy"] <= 1)
        path = str(self.d / "packed.safetensors")
        convert(self.g, "", path)
        torch.manual_seed(42)
        model = AtlasModel(dict(self.g, ternary=True))
        restored = AtlasModel(self.g)
        restored.load_state_dict(load_state(load_file(path), self.g))
        x = torch.arange(16)[None]
        torch.testing.assert_close(restored(x), model(x))

    def test_research_layers_and_trace(self):
        from graph import node

        for kind in ("State space", "Local attention"):
            g = preset()
            g["nodes"][2] = node(2, kind, [1])
            model = AtlasModel(g)
            self.assertEqual(
                analyze(g)["params"], sum(x.numel() for x in model.parameters())
            )
            self.assertTrue(compare(g, self.g, 1, 16)["changes"])
            ns = {}
            exec(export(g), ns)
            self.assertEqual(
                ns["AtlasModel"]()(torch.arange(16)[None]).shape, (1, 16, 256)
            )
        messages = []
        execute(
            preset(3),
            mode="Training",
            steps=1,
            capture_head=1,
            emit=lambda **m: messages.append(m),
        )
        events = messages[1]["events"]
        self.assertEqual(events[1]["head"], 1)
        self.assertEqual(sum(events[2]["routes"]), 128)
        self.assertAlmostEqual(sum(x["time_share"] for x in diagnose(events)), 1)

    def test_tokenizers_and_conversion(self):
        data = self.d / "data.txt"
        data.write_text("this is a training example for atlas forge.\n" * 60)
        for ext in (".model", ".json"):
            path = str(self.d / ("tokenizer" + ext))
            vocab = train_tokenizer(data, path, 300 if ext == ".json" else 40)
            self.assertEqual(decode(encode("atlas", path), path), "atlas")
            if ext == ".model":
                from gguf import GGUFReader

                g = hf(
                    dict(
                        model_type="llama",
                        hidden_size=16,
                        num_attention_heads=2,
                        num_hidden_layers=1,
                        vocab_size=vocab,
                        intermediate_size=32,
                    )
                )
                target = str(self.d / "model.gguf")
                convert(g, "", target, tokenizer=path)
                reader = GGUFReader(target)
                self.assertEqual(len(reader.tensors), 12)
                del reader
        import onnx
        from onnx.reference import ReferenceEvaluator

        torch.manual_seed(42)
        m = AtlasModel(self.g)
        x = torch.arange(32)[None]
        target = str(self.d / "atlas.onnx")
        convert(self.g, "", target)
        y = ReferenceEvaluator(onnx.load(target)).run(None, {"inputs": x.numpy()})[0]
        torch.testing.assert_close(torch.tensor(y), m(x), rtol=1e-4, atol=1e-5)

    def test_calibration(self):
        for kind in ("GPTQ", "AWQ"):
            target = str(self.d / (kind + ".safetensors"))
            job = dict(g=self.g, batch=1, seq=8, dataset="sample", validation_batches=1)
            report = run_task(
                "Calibrate", job, dict(target=target, algorithm=kind), lambda **m: None
            )
            self.assertTrue(report["calibration_mse"])
            self.assertGreater(
                run(self.g, weights=target, steps=1)["evaluation"]["loss"], 0
            )

    def test_sweep(self):
        job = dict(
            g=self.g, batch=1, seq=8, steps=1, warm=0, mode="Training", dataset="sample"
        )
        self.assertEqual(len(run_task("Optimize", job, {}, lambda **m: None)), 3)
        self.assertEqual(len(run_task("Research", job, {}, lambda **m: None)), 4)
        self.assertIn(
            "estimated_seconds",
            run_task("Predict", job, {"budget": 100000000}, lambda **m: None),
        )
        out = run_task(
            "Playground", job, dict(prompt="atlas", temperature=0.9), lambda **m: None
        )
        self.assertEqual(len(out["top_probabilities"]), 1)

    def test_nano_and_optimizers(self):
        g = preset(4)
        with self.assertRaisesRegex(ValueError, "context"):
            analyze(g, 1, 257)
        model = AtlasModel(g)
        x = torch.arange(16)[None]
        torch.testing.assert_close(
            model(x)[:, :8], model(x[:, :8]), atol=1e-5, rtol=1e-4
        )
        for name in ["SGD", "Muon", "nanoGPT (AdamW)"]:
            if name == "Muon" and not hasattr(torch.optim, "Muon"):
                continue
            args = dict(
                mode="Training",
                dataset="sample",
                optimizer=name,
                seq=16,
                schedule="Cosine",
            )
            path = str(self.d / "train.safetensors")
            full = run(g, steps=4, **args)
            first = run(g, steps=2, checkpoint=path, **args)
            last = run(g, steps=2, resume=path, **args)
            self.assertEqual(full["losses"], first["losses"] + last["losses"])
            self.assertEqual(full["evaluation"], last["evaluation"])
            with self.assertRaisesRegex(ValueError, "match"):
                run(
                    g,
                    steps=1,
                    resume=path,
                    mode="Training",
                    dataset="sample",
                    seq=16,
                    schedule="Cosine",
                )

    @unittest.skipUnless(hasattr(torch.optim, "Muon"), "Requires torch.optim.Muon")
    def test_mod_training(self):
        import training

        g = preset(5)
        name = "modded-nanoGPT"
        model = AtlasModel(g)
        block = model.blocks["1"][0]
        x = torch.randn(1, 8, 64)
        torch.testing.assert_close(block(x), x)
        opts = training.optimizers(model, name, 0.0036)
        training.set_rate(opts, 0.002)
        self.assertEqual([o.param_groups[0]["lr"] for o in opts], [0.001, 0.002])
        self.assertEqual([o.param_groups[0]["weight_decay"] for o in opts], [0, 0])
        args = dict(
            mode="Training", seq=16, optimizer=name, horizon=5, dataset="sample"
        )
        path = str(self.d / "mod.safetensors")
        baseline = run(g, steps=5, **args)
        self.assertEqual(baseline["schedule"], "Warmdown")
        self.assertLess(baseline["rates"][-1], baseline["rates"][0])
        a = run(g, steps=3, checkpoint=path, **args)
        b = run(g, steps=2, resume=path, **args)
        self.assertEqual(a["losses"] + b["losses"], baseline["losses"])
        self.assertEqual(b["evaluation"], baseline["evaluation"])

    def test_nanogpt_adamw(self):
        from training import optimizers

        model = AtlasModel(preset(3))
        name = "nanoGPT (AdamW)"
        (opt,) = optimizers(model, name, 0.0006)
        weights = dict(model.named_parameters())
        self.assertEqual(len(opt.param_groups), 2)
        seen = set()
        for group in opt.param_groups:
            self.assertEqual(group["betas"], (0.9, 0.95))
            for p in group["params"]:
                self.assertEqual(group["weight_decay"], 0.1 if p.ndim >= 2 else 0.0)
                seen.add(p)
        self.assertEqual(seen, set(weights.values()))
        result = run(
            preset(3), mode="Training", optimizer=name, steps=3, dataset="sample"
        )
        self.assertEqual(result["lr"], 0.0006)
        self.assertEqual(result["optimizer"], name)

    def test_moe_top_one(self):
        g = preset(3)
        g["nodes"][2]["config"]["top"] = 1
        model = AtlasModel(g)
        router = model.blocks["2"][0].router.weight
        before = router.detach().clone()
        model(torch.arange(16)[None]).square().mean().backward()
        torch.optim.SGD(model.parameters(), lr=0.1).step()
        self.assertFalse(torch.equal(before, router))

    def test_memory_controls(self):
        for name in ("Lion", "Adafactor"):
            opts = dict(
                optimizer=name,
                mode="Training",
                microbatch=1,
                lora_rank=4,
                recompute=True,
                sdpa=True,
                dataset="sample",
            )
            path = str(self.d / "saved.safetensors")
            full = run(self.g, steps=3, **opts)
            self.assertLess(full["trainable"], analyze(self.g)["params"])
            run(self.g, steps=2, checkpoint=path, **opts)
            merged = str(self.d / "merged.safetensors")
            resumed = run(self.g, steps=1, resume=path, output=merged, **opts)
            self.assertEqual(full["evaluation"], resumed["evaluation"])
            AtlasModel(self.g).load_state_dict(load_file(merged))
        args = dict(steps=1, mode="Training", batch=3, optimizer="SGD")
        a = run(self.g, **args)
        b = run(self.g, microbatch=2, **args)
        self.assertAlmostEqual(a["losses"][0], b["losses"][0], places=5)
        self.assertAlmostEqual(
            a["evaluation"]["loss"], b["evaluation"]["loss"], places=5
        )

    def test_probes(self):
        job = dict(
            g=self.g, batch=2, seq=8, steps=1, mode="Inference", dataset="sample"
        )
        for options in (dict(node=2), dict(node=2, head=0)):
            r = run_task("Ablate", job, options, lambda **m: None)
            self.assertNotEqual(r["loss_change"], 0)
        budget = analyze(self.g, 4, 8)["infer"]
        self.assertEqual(
            run_task("Batch search", job, dict(budget=budget), lambda **m: None)[
                "largest_passing_batch"
            ],
            4,
        )
