import os
from pathlib import Path
import tempfile
import sys
import unittest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


class Protocol(unittest.IsolatedAsyncioTestCase):
    async def test_stdio(self):
        with tempfile.TemporaryDirectory() as d:
            data = Path(d) / "training corpus.txt"
            data.write_text("A test sentence. " * 32)
            params = StdioServerParameters(
                command=sys.executable,
                args=[
                    "-B",
                    str(Path(__file__).with_name("atlas_mcp.py").resolve()),
                    "--dataset",
                    "corpus=" + str(data),
                ],
                env={**os.environ, "ATLAS_RESTRICTED": "1"},
            )
            async with (
                stdio_client(params) as (read, write),
                ClientSession(read, write) as client,
            ):
                await client.initialize()
                self.assertEqual(
                    {t.name for t in (await client.list_tools()).tools},
                    {
                        "catalog",
                        "hardware",
                        "inspect_graph",
                        "export_pytorch",
                        "run_model",
                        "create_variant",
                        "compare_graphs",
                        "start_training",
                        "training_status",
                    },
                )
                self.assertIn(
                    "corpus",
                    (await client.call_tool("catalog", {})).structuredContent[
                        "datasets"
                    ],
                )
                self.assertTrue(
                    (
                        await client.call_tool("run_model", {"dataset": str(data)})
                    ).isError
                )
                info = await client.call_tool("inspect_graph", {"ternary": True})
                self.assertEqual(info.structuredContent["analysis"]["params"], 98688)
                variant = info.structuredContent["architecture"]
                variant["nodes"][2]["config"]["kv"] = 2
                self.assertTrue(
                    (
                        await client.call_tool(
                            "create_variant",
                            {"name": "test", "architecture": variant, "persist": True},
                        )
                    ).isError
                )
                self.assertFalse(
                    (
                        await client.call_tool(
                            "create_variant", {"name": "test", "architecture": variant}
                        )
                    ).isError
                )
                diff = await client.call_tool(
                    "compare_graphs", {"left": "Atlas Mini", "right": "test"}
                )
                self.assertLess(diff.structuredContent["delta"]["params"], 0)
                self.assertTrue((await client.call_tool("start_training", {})).isError)
                r = await client.call_tool(
                    "run_model",
                    {"dataset": "corpus", "ternary": True, "steps": 2, "trace": True},
                )
                self.assertFalse(r.isError, r.content[0].text[:300])
                self.assertEqual(len(r.structuredContent["trace"]), 12)
                self.assertEqual(
                    r.structuredContent["result"]["weight_mode"], "Ternary"
                )
                self.assertNotIn(str(data), str(r.structuredContent))
