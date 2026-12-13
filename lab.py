import sqlite3, json, csv
from ui import *
from telemetry import Sensors, cpu_name, CounterProvider
from graph import number


class Monitor(QThread):
    interval = 500
    sample = Signal(dict)
    precision = "FP32"

    def run(self):
        sensors = Sensors()
        provider = CounterProvider()
        while not self.isInterruptionRequested():
            remaining = self.interval
            while remaining > 0:
                if self.isInterruptionRequested():
                    return
                self.msleep(min(remaining, 100))
                remaining -= 100
            sample = sensors.sample()
            if sample.get("UUID"):
                counters = provider.sample(sample["UUID"], self.precision)
                sample.update(counters)
                if (
                    counters.get("Theoretical peak", 0) > 0
                    and "Hardware FLOPS" in counters
                ):
                    sample["Peak utilization"] = (
                        100 * counters["Hardware FLOPS"] / counters["Theoretical peak"]
                    )
            self.sample.emit(dict(sample, error=sensors.error))


class Hardware(QWidget):
    def __init__(self):
        super().__init__()
        self.fields = {}
        self.series = [[], []]
        self.plots = [plot("CPU utilization · %"), plot("GPU utilization · %")]
        self.units = {
            "CPU": "%",
            "RAM": " GiB",
            "Total RAM": " GiB",
            "GPU": "%",
            "VRAM": " GiB",
            "Total VRAM": " GiB",
            "Temperature": " °C",
            "Power": " W",
            "Graphics clock": " MHz",
            "Memory clock": " MHz",
            "Memory bandwidth": " GB/s",
            "Hardware FLOPS": "",
            "Theoretical peak": "",
            "Peak utilization": "%",
        }
        self.gpu = label("Detecting NVIDIA hardware…", "muted")

        def line(k):
            self.fields[k] = label("Unavailable", "sub")
            return row(label(k, "muted"), None, self.fields[k])

        cols = [
            panel(
                label(title, "caption"),
                *[line(k) for k in keys],
                None,
                pad=20,
                gap=15,
                role="box",
            )
            for title, keys in [
                ("SYSTEM", list(self.units)[:6]),
                ("GPU SENSORS", list(self.units)[6:11]),
                ("COMPUTE", list(self.units)[11:]),
            ]
        ]
        self.session = label("No execution yet", "muted")
        lay = QVBoxLayout(self)
        lay.addWidget(
            panel(
                label("Hardware", "title"),
                label(cpu_name(), "sub"),
                self.gpu,
                row(*cols, gap=15),
                self.session,
                (row(*self.plots, gap=15), 1),
                pad=20,
                gap=16,
            )
        )

    def update_data(self, m):
        self.gpu.setText(str(m.get("GPU name", "NVIDIA unavailable · " + m["error"])))
        for k, w in self.fields.items():
            w.setText(f"{m[k]:.1f}{self.units[k]}" if k in m else "Unavailable")
        for k, series, p in zip(["CPU", "GPU"], self.series, self.plots):
            if k in m:
                series.append(m[k])
                del series[:-120]
                chart(p, series)
                p.setYRange(0, 100)


class Lab(QWidget):
    def __init__(self, path, run):
        super().__init__()
        self.db = sqlite3.connect(path)
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS runs (id INTEGER PRIMARY KEY, created TEXT DEFAULT CURRENT_TIMESTAMP, payload TEXT)"
        )
        self.steps = spin(10, 10000)
        self.warm = spin(3, 500, 0)
        self.table = QTableWidget()
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.verticalHeader().hide()
        self.table.setShowGrid(False)
        self.table.setHorizontalHeaderLabels([])
        self.columns = [
            "Model",
            "Mode",
            "Dataset",
            "Weights",
            "Capture",
            "Accuracy",
            "Perplexity",
            "Optimizer",
            "LR",
            "Median ms",
            "Tokens/s",
            "Samples/s",
            "TTFT ms",
            "Est. FLOPS",
            "VRAM MiB",
            "Peak MiB",
            "Est. FLOPS/W",
            "Train loss",
            "Val. loss",
            "UTC",
        ]
        self.table.setColumnCount(len(self.columns))
        self.table.setHorizontalHeaderLabels(self.columns)
        self.table.itemSelectionChanged.connect(self.compare)
        self.chart = plot("Step duration · ms")
        self.loss = plot("Training & validation loss")
        self.details = label("", "muted")
        self.details.setWordWrap(True)
        self.runbutton = button("Benchmark", run, "play", "primary")
        self.metricChoice = combo(["Step duration", "Throughput", "Convergence"])
        self.metricChoice.currentIndexChanged.connect(self.compare)
        lay = QVBoxLayout(self)
        lay.addWidget(
            panel(
                row(
                    label("Benchmark laboratory", "title"),
                    None,
                    button("Manifest", self.manifest, "code-xml", "outline"),
                    button("Restore graph", self.restore_graph, "workflow", "outline"),
                    button("Export results", self.export, "download", "outline"),
                ),
                row(
                    label("Warm-up"),
                    self.warm,
                    label("Steps"),
                    self.steps,
                    None,
                    self.runbutton,
                    pad=12,
                    role="box",
                ),
                (self.table, 1),
                row((self.details, 1), self.metricChoice),
                (row(self.chart, self.loss), 1),
                pad=16,
                gap=12,
            )
        )
        self.refresh()

    def manifest(self):
        i = self.table.currentRow()
        if not 0 <= i < len(self.results):
            return
        r = self.results[i]
        path, _ = QFileDialog.getSaveFileName(
            self, "Save run manifest", "job.json", "JSON (*.json)"
        )
        if not path:
            return
        job = {
            k: r[k]
            for k in (
                "batch",
                "seq",
                "mode",
                "precision",
                "device",
                "steps",
                "warm",
                "optimizer",
                "microbatch",
                "lora_rank",
                "recompute",
                "sdpa",
                "patience",
                "lr",
                "clip",
                "seed",
                "schedule",
                "horizon",
                "validation_batches",
                "top_k",
                "temperature",
            )
            if k in r
        }
        job["g"] = r["graph"]
        job["dataset"] = (
            r["dataset"].split("-v1")[0]
            if r["dataset"].startswith(("synthetic-v1", "sample-v1"))
            else "RESELECT_DATASET"
        )
        if not r["weights"].startswith("seed "):
            job["weights"] = "RESELECT_WEIGHTS"
        job["expected_dataset"] = r["dataset"]
        job["expected_weights"] = r["weights"]
        from storage import atomic_save

        atomic_save(path, json.dumps(job, indent=2))

    def restore_graph(self):
        from copy import deepcopy

        i = self.table.currentRow()
        if 0 <= i < len(self.results):
            self.window().replace(deepcopy(self.results[i]["graph"]))

    def add(self, r, g):
        with self.db:
            self.db.execute(
                "INSERT INTO runs (payload) VALUES (?)", (json.dumps(dict(r, graph=g)),)
            )
        self.refresh()

    def refresh(self):
        self.results = [
            dict(json.loads(data), created=t)
            for t, data in self.db.execute(
                "SELECT created,payload FROM runs ORDER BY id DESC"
            )
        ]
        for result in self.results:
            result.setdefault("weight_mode", "Dense")
        self.table.setRowCount(len(self.results))
        for i, r in enumerate(self.results):
            values = [
                r["name"],
                r["mode"],
                r["dataset"].split("/")[0]
                + (
                    " · " + r["dataset"].split("/")[1][:8]
                    if not r["dataset"].startswith("synthetic")
                    else ""
                ),
                r["weight_mode"],
                "Trace" if r.get("trace_enabled") else "Bench",
                r.get("evaluation", {}).get("accuracy"),
                r.get("evaluation", {}).get("perplexity"),
                r.get("optimizer", "AdamW") if r["mode"] == "Training" else None,
                r.get("lr") if r["mode"] == "Training" else None,
                r["ms"],
                r["tps"],
                r["samples"],
                r["ttft"],
                number(r["rate"]).strip() if r["rate"] else None,
                *[r[k] / 2**20 if r[k] != None else None for k in ("vram", "peak")],
                r["efficiency"],
                r["losses"][-1] if r["losses"] else None,
                r["validation"][-1][1] if r["validation"] else None,
                r["created"],
            ]
            for j, x in enumerate(values):
                self.table.setItem(
                    i,
                    j,
                    QTableWidgetItem(
                        "—"
                        if x == None
                        else f"{x:.4g}"
                        if isinstance(x, float)
                        else str(x)
                    ),
                )
        self.table.resizeColumnsToContents()
        for col in range(self.table.columnCount()):
            self.table.setColumnWidth(col, self.table.columnWidth(col) + 12)
        if self.results:
            self.table.selectRow(0)
        else:
            self.details.setText(
                "Run a benchmark using the current Studio model. Select multiple rows to compare."
            )

    def compare(self):
        ix = [
            i.row()
            for i in self.table.selectionModel().selectedRows()
            if i.row() < len(self.results)
        ]
        self.chart.clear()
        self.loss.clear()
        if not ix:
            return
        runs = [self.results[i] for i in ix]
        r = runs[0]
        diff = [
            k
            for k in "hardware device precision batch seq dataset warm steps mode torch weights weight_mode cpu_threads gpu_duty gpu_memory trace_enabled packed_projections validation_batches optimizer microbatch lora_rank recompute sdpa patience lr schedule seed clip horizon start_step".split()
            if any(a.get(k) != r.get(k) for a in runs)
        ]
        self.details.setText(
            (
                "⚠ Different conditions · " + ", ".join(diff)
                if diff
                else f"{r['hardware']}   /   {r['precision']}   /   B {r['batch']}   S {r['seq']}   /   {r['warm']} warm-ups   /   {r['steps']} steps"
            )
            + "\n"
            + "     ".join(f"{i + 1}  {v['name']}" for i, v in enumerate(runs[:5]))
        )
        mode = self.metricChoice.currentIndex()
        self.chart.setTitle(
            ["Step duration · ms", "Tokens per second", "Validation loss by step"][mode]
        )
        for a, color in zip(
            runs, [T["accent"], T["good"], "#ac94fa", "#f2bb75", "#f69392"]
        ):
            pen = pg.mkPen(color, width=2)
            if mode != 2:
                self.chart.plot(
                    [
                        t * 1000
                        if not mode
                        else a["batch"]
                        * (1 if a["mode"] == "Generate" else a["seq"])
                        / t
                        for t in a["times"]
                    ],
                    pen=pen,
                )
            if a["losses"]:
                self.loss.plot(
                    list(range(1, len(a["losses"]) + 1)), a["losses"], pen=pen
                )
                x, y = zip(*a["validation"])
                self.loss.plot(x, y, pen=None, symbol="o", symbolBrush=color)
                if mode == 2:
                    self.chart.plot(x, y, pen=pen, symbol="o")

    def export(self):
        f, _ = QFileDialog.getSaveFileName(
            self, "Export all results", "results.json", "JSON (*.json);;CSV (*.csv)"
        )
        if not f:
            return
        if f.lower().endswith(".csv") and self.results:
            with open(f, "w", encoding="utf8", newline="") as fp:
                w = csv.DictWriter(
                    fp, list(dict.fromkeys(k for r in self.results for k in r))
                )
                w.writeheader()
                w.writerows(self.results)
        else:
            Path(f).write_text(json.dumps(self.results, indent=2), encoding="utf8")
