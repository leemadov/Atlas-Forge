import os, sys, json
from uuid import uuid4
from copy import deepcopy
from telemetry import on_wine
from storage import atomic_save, check_inputs
from lab import *
from workbench import Workbench
from graph import QUANT, weight_mode
from graph import preset, node, hf, analyze, export, import_python

HOME = Path(os.environ.get("ATLAS_HOME", Path.home() / ".atlas-forge"))
HOME.mkdir(exist_ok=True, parents=True)


class Forge(QMainWindow):
    def __init__(self):
        super().__init__()
        self.settings = QSettings(str(HOME / "settings.ini"), QSettings.IniFormat)
        theme(self.settings.value("light", False, type=bool))
        self.setWindowTitle("Atlas Forge   /   Atlas AI")
        self.brand_mark = label()
        self.brand_logo = label()
        self.update_brand()
        area = QGuiApplication.primaryScreen().availableSize()
        self.resize(min(1440, area.width() - 40), min(940, area.height() - 80))
        self.g = preset()
        self.graph_path = None
        self.saved_graph = deepcopy(self.g)
        self.recovery = HOME / "recovery"
        self.new_draft()
        self.autotimer = QTimer(self)
        self.autotimer.timeout.connect(self.autosave)
        self.selected = 2
        self.undo = []
        self.redo = []
        self.proc = None
        self.weights = ""
        self.session = {}
        self.hist = []
        self.rate = 0
        self.displayed = 0
        self.stack = QStackedWidget()
        self.nav = []
        for i, (name, glyph) in enumerate(
            zip(
                [
                    "Studio",
                    "Trace",
                    "Benchmarks",
                    "Hardware",
                    "Models",
                    "Settings",
                    "Workbench",
                ],
                [
                    "workflow",
                    "activity",
                    "chart-no-axes-column",
                    "cpu",
                    "boxes",
                    "settings-2",
                    "sliders-horizontal",
                ],
            )
        ):
            b = button(name, lambda i=i: self.goto(i), glyph, "nav")
            b.setCheckable(True)
            self.nav.append(b)
        self.themebtn = button("", self.toggle_theme, "sun", "", "Switch theme")
        header = row(
            self.brand_mark,
            label("Atlas Forge", "brand"),
            None,
            *self.nav,
            None,
            self.themebtn,
            pad=12,
            gap=5,
            role="bar",
        )
        self.name = label("", "sub")
        self.name.setMaximumWidth(185)
        self.mode = combo(["Inference", "Training", "Generate"])
        self.dataset = combo(["Synthetic", "Sample text", "Open dataset…"])
        self.dataset.setFixedWidth(143)
        self.dataset.setToolTip(
            "Dataset for Trace and benchmarks · local text, token JSON or SafeTensors"
        )
        self.dataset_path = "synthetic"
        self.last_dataset = None
        self.dataset.currentIndexChanged.connect(self.choose_data)
        self.weight_mode = combo(QUANT)
        self.weight_mode.setToolTip(
            "Projection format · quantization-aware training with floating-point master weights"
        )
        self.weight_mode.currentIndexChanged.connect(self.set_weights_mode)
        self.cuda_python = os.getenv("ATLAS_CUDA_PYTHON", "")
        if self.cuda_python and not Path(self.cuda_python).is_absolute():
            self.cuda_python = ""
        self.device = combo(
            ["CPU"]
            if os.getenv("ATLAS_CPU_BUILD") == "1" and not self.cuda_python
            else ["CPU", "CUDA"]
        )
        self.precision = combo(["FP32", "BF16", "FP16"])
        self.device.setCurrentText(self.settings.value("device", "CPU"))
        self.precision.setCurrentText(self.settings.value("precision", "FP32"))
        self.runbutton = button(
            "Run", self.dispatch, "play", "primary", "Run with Trace  ·  F5"
        )
        self.status = label("", "good")
        self.status.setMinimumWidth(10)
        toolbar = row(
            button("", self.open, "folder-open", "", "Open architecture"),
            self.name,
            button("Save", self.save, "save", "", "Save graph  ·  Ctrl+S"),
            button("", self.source, "code-xml", "", "Export PyTorch"),
            QFrame(objectName="divider"),
            button("", lambda: self.history(False), "undo-2", "", "Undo"),
            button("", lambda: self.history(True), "redo-2", "", "Redo"),
            (self.status, 1),
            self.dataset,
            self.weight_mode,
            self.device,
            self.precision,
            self.mode,
            self.runbutton,
            pad=9,
            gap=6,
            role="bar",
        )
        self.batch = spin(2, 512)
        self.seq = spin(32, 4096)
        self.steps = spin(10, 10000)
        self.profile = QCheckBox("Collect PyTorch operator profile on traced runs")
        self.profile.setChecked(self.settings.value("profile", False, type=bool))
        if on_wine():
            self.profile.setChecked(False)
            self.profile.setEnabled(False)
            self.profile.setText("PyTorch operator profiling unavailable under Wine")
        self.trace = Trace()
        self.work = Workbench(self)
        self.hardware = Hardware()
        self.lab = Lab(HOME / "lab.db", lambda: self.dispatch(True))
        for w in [
            self.studio(),
            self.trace,
            self.lab,
            self.hardware,
            self.models(),
            self.preferences(),
            self.work,
        ]:
            self.stack.addWidget(w)
        self.setCentralWidget(
            panel(header, toolbar, (self.stack, 1), self.footer(), gap=0)
        )
        for w in (self.batch, self.seq):
            w.valueChanged.connect(self.refresh)
        for key, fn in [
            ("Ctrl+S", self.save),
            ("Ctrl+Shift+S", self.save_as),
            ("Ctrl+O", self.open),
            ("F5", self.dispatch),
            ("Ctrl+Z", lambda: self.history(False)),
            ("Ctrl+Shift+Z", lambda: self.history(True)),
            (
                "Delete",
                lambda: (
                    self.change("remove", self.selected)
                    if self.stack.currentIndex() == 0
                    else None
                ),
            ),
            ("Ctrl+0", self.canvas.fit),
        ]:
            QShortcut(QKeySequence(key), self, activated=fn)
        self.monitor = Monitor()
        self.monitor.interval = self.poll.value()
        self.poll.valueChanged.connect(lambda ms: setattr(self.monitor, "interval", ms))
        self.monitor.precision = self.precision.currentText()
        self.precision.currentTextChanged.connect(
            lambda value: setattr(self.monitor, "precision", value)
        )
        self.monitor.sample.connect(self.telemetry)
        self.monitor.start()
        self.tick = QTimer(self)
        self.tick.timeout.connect(self.animate)
        self.tick.start(40)
        self.goto(0)
        self.refresh()
        style(self)
        if self.settings.contains("geometry"):
            self.restoreGeometry(self.settings.value("geometry"))
        if self.settings.contains("split"):
            self.mainSplit.restoreState(self.settings.value("split"))
        QTimer.singleShot(100, self.canvas.fit)

    def choose_data(self, index):
        if index in (0, 1):
            self.dataset_path = ("synthetic", "sample")[index]
        elif index == 2:
            path, _ = QFileDialog.getOpenFileName(
                self,
                "Select local dataset",
                "",
                "Datasets (*.txt *.json *.safetensors)",
            )
            self.dataset.blockSignals(True)
            if path:
                self.dataset_path = self.last_dataset = path
                if self.dataset.count() == 3:
                    self.dataset.addItem("")
                self.dataset.setItemText(3, Path(path).name)
            self.dataset.setCurrentIndex(
                {"synthetic": 0, "sample": 1}.get(self.dataset_path, 3)
            )
            self.dataset.blockSignals(False)
        elif index == 3:
            self.dataset_path = self.last_dataset
        self.dataset.setToolTip(self.dataset_path)

    def set_weights_mode(self, index):
        self.remember()
        self.g["ternary"] = index == 1
        self.g["quant"] = QUANT[index]
        self.refresh()

    def goto(self, i):
        self.stack.setCurrentIndex(i)
        for j, b in enumerate(self.nav):
            b.setChecked(j == i)
        if i == 1 and self.trace.view.blocks:
            QTimer.singleShot(10, self.trace.view.fit)

    def update_brand(self):
        # Use the monochrome Canva artwork as an opacity mask in both themes.
        source = QImage(str(assets / "atlas-ai.jpg"))
        if source.isNull():
            raise RuntimeError("Missing Atlas AI artwork")

        def render(region, color):
            mask = source.copy(region).convertToFormat(QImage.Format_Grayscale8)
            image = QImage(mask.size(), QImage.Format_ARGB32_Premultiplied)
            image.fill(QColor(color))
            image.setAlphaChannel(mask)
            return QPixmap.fromImage(image)

        symbol = QRect(64, 44, 72, 72)
        app_icon = QIcon(render(symbol, "#729eff"))
        self.setWindowIcon(app_icon)
        QApplication.setWindowIcon(app_icon)
        for widget, region, width in (
            (self.brand_mark, symbol, 32),
            (self.brand_logo, QRect(33, 50, 134, 88), 110),
        ):
            scale = self.devicePixelRatioF()
            pixmap = render(region, T["ink"]).scaledToWidth(
                round(width * scale), Qt.SmoothTransformation
            )
            pixmap.setDevicePixelRatio(scale)
            widget.setPixmap(pixmap)
            widget.setAccessibleName("Atlas AI")

    def toggle_theme(self):
        light = T["bg"] == "#0e1014"
        theme(light)
        self.update_brand()
        self.settings.setValue("light", light)
        style(self)
        self.themebtn.setIcon(icon("moon" if light else "sun", T["ink"]))
        self.refresh()

    def studio(self):
        self.canvas = Canvas()
        self.canvas.changed.connect(self.change)
        self.canvas.picked.connect(self.select)
        library = Library()
        self.library = library
        library.itemDoubleClicked.connect(
            lambda item: self.change("add", (item.text(), None))
        )
        search = QLineEdit()
        search.setPlaceholderText("Search layers")
        search.addAction(icon("search", T["muted"]), QLineEdit.LeadingPosition)
        search.textChanged.connect(library.search)
        left = panel(
            label("Components", "sub"),
            search,
            (library, 1),
            label("Drag or double-click", "muted"),
            pad=14,
            gap=12,
            role="surface",
        )
        left.setMinimumWidth(178)
        left.setMaximumWidth(340)
        self.valid = label("", "good")
        center = panel(
            (self.canvas, 1),
            row(
                (self.valid, 1),
                button("", lambda: self.canvas.zoom(0.85), "minus"),
                button("", lambda: self.canvas.zoom(1 / 0.85), "plus"),
                button("", self.canvas.fit, "maximize", "", "Fit graph"),
                pad=4,
                role="surface",
            ),
            gap=0,
        )
        center.setMinimumWidth(305)
        self.inspector = QScrollArea()
        self.inspector.setWidgetResizable(True)
        self.inspector.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.inspector.setMinimumWidth(248)
        self.inspector.setMaximumWidth(430)
        self.mainSplit = split(left, center, self.inspector)
        self.mainSplit.setSizes([219, 920, 288])
        self.mainSplit.setStretchFactor(1, 1)
        return self.mainSplit

    def models(self):
        self.pathlabel = label("Random initialization · seed 42", "muted")
        self.pathlabel.setWordWrap(True)
        cards = []
        for i, desc in enumerate(
            [
                "Causal attention with a residual path and transformer block",
                "Two transformer blocks with grouped-query attention",
                "Continuous 64-channel input with GELU and ReLU",
                "Four experts with top-2 routing",
                "Learned positions · 4 causal GPT blocks · 256 token context",
                "4 rotary blocks · QK normalization · squared ReLU",
            ]
        ):
            g = preset(i)
            cards.append(
                row(
                    label(g["name"], "sub"),
                    label(desc, "muted"),
                    None,
                    label(f"{analyze(g)['params']:,} params", "muted"),
                    button(
                        "Load",
                        lambda i=i: self.replace(preset(i)),
                        "workflow",
                        "outline",
                    ),
                    pad=14,
                    role="box",
                )
            )
        return scroll(
            panel(
                label("Models", "title"),
                row(
                    button("Open graph or config", self.open, "folder-open", "outline"),
                    button(
                        "New graph",
                        lambda: self.replace(
                            dict(version=1, name="Untitled", nodes=[])
                        ),
                        "plus",
                        "outline",
                    ),
                    button("Save graph", self.save, "save", "outline"),
                    button("Save as…", self.save_as, "save", "outline"),
                    button("Export PyTorch", self.source, "code-xml", "outline"),
                    None,
                ),
                label("BUILT-IN ARCHITECTURES", "caption"),
                *cards,
                label("WEIGHTS FOR CURRENT GRAPH", "caption"),
                self.pathlabel,
                row(
                    button("Attach weights", self.attach, "upload", "outline"),
                    button("Clear", self.clear_weights, "trash-2"),
                    button(
                        "Train & save weights", self.train_save, "download", "outline"
                    ),
                    None,
                ),
                None,
                pad=24,
                gap=14,
                role="surface",
            )
        )

    def configure_timer(self):
        self.autotimer.stop()
        if self.auto.isChecked():
            self.autotimer.start(self.period.value() * 1000)

    def preferences(self):
        self.auto = QCheckBox("Autosave recovery copies")
        self.period = spin(60, 3600, 5)
        self.period.setSuffix(" s")
        self.compute = spin(100, 100)
        self.memory = spin(100, 100)
        for field in (self.compute, self.memory):
            field.setSuffix(" %")
        self.threads = spin(2, max(2, min(128, os.cpu_count() or 2)))
        self.poll = spin(500, 5000, 100)
        self.poll.setSuffix(" ms")
        self.poll.setSingleStep(100)
        for key, field in dict(
            autosaveSeconds=self.period,
            gpuDuty=self.compute,
            gpuMemory=self.memory,
            cpuThreads=self.threads,
            telemetryMs=self.poll,
            traceSteps=self.steps,
            benchmarkSteps=self.lab.steps,
            warmups=self.lab.warm,
            batchSize=self.batch,
            sequenceLength=self.seq,
        ).items():
            field.setValue(self.settings.value(key, field.value(), type=int))
            field.valueChanged.connect(
                lambda value, k=key: self.settings.setValue(k, value)
            )
        self.auto.setChecked(self.settings.value("autosave", True, type=bool))
        self.auto.toggled.connect(lambda on: self.settings.setValue("autosave", on))
        self.auto.toggled.connect(self.configure_timer)
        self.auto.toggled.connect(self.period.setEnabled)
        self.period.setEnabled(self.auto.isChecked())
        self.period.valueChanged.connect(self.configure_timer)
        self.configure_timer()
        self.draft_status = label("", "muted")
        self.update_draft_status()

        return scroll(
            panel(
                label("Settings", "title"),
                label("SAVING   /   ARCHITECTURE", "caption"),
                row(
                    button("Save   Ctrl+S", self.save, "save", "outline"),
                    button(
                        "Save as…   Ctrl+Shift+S",
                        self.save_as,
                        "folder-open",
                        "outline",
                    ),
                    button("Recover draft…", self.recover, "undo-2", "outline"),
                    None,
                ),
                row(self.auto, label("Every"), self.period, None),
                self.draft_status,
                label(
                    "Recovery copies keep graph edits separate from saved files. Use Workbench checkpoints for training state.",
                    "muted",
                ),
                label("RESOURCE LIMITS   /   NEXT RUN", "caption"),
                row(
                    label("GPU compute target"),
                    self.compute,
                    label("CUDA memory cap"),
                    self.memory,
                    None,
                    gap=14,
                ),
                label(
                    "CUDA steps pause between batches to target a duty cycle. Short bursts can reach 100% utilization.",
                    "muted",
                ),
                label(
                    "Memory cap applies to the PyTorch allocator only. Lower limits may cause out-of-memory errors.",
                    "muted",
                ),
                row(
                    label("CPU threads"),
                    self.threads,
                    label("Sensor interval"),
                    self.poll,
                    None,
                    gap=14,
                ),
                label("EXECUTION", "caption"),
                label(
                    "Restricted · SafeTensors only · custom Python disabled"
                    if os.getenv("ATLAS_RESTRICTED") == "1"
                    else "Standard mode · custom Python requires explicit approval",
                    "muted",
                ),
                row(label("Traced steps"), self.steps, None),
                self.profile,
                label(
                    "Profiler and trace capture add overhead. Benchmarks disable both.",
                    "muted",
                ),
                label("MEASUREMENT METHOD", "caption"),
                label(
                    "Estimated forward work counts dense projections and attention matrix products at two operations per multiply-add.",
                    "muted",
                ),
                label(
                    "Training rates count forward work over full step time. Timing excludes validation and trace rendering.",
                    "muted",
                ),
                label(
                    "Memory estimates use FP32 weights, activations and AdamW state. Workspace and allocator overhead vary.",
                    "muted",
                ),
                label(
                    "Hardware counters, theoretical peak, and bandwidth are unavailable in this build.",
                    "muted",
                ),
                label("LOCAL STORAGE", "caption"),
                label(HOME, "muted"),
                row(button("Toggle theme", self.toggle_theme, "sun", "outline"), None),
                None,
                self.brand_logo,
                label("Atlas Forge    /    Atlas AI     ·     Preview  0.4.0", "muted"),
                pad=30,
                gap=16,
                role="surface",
            )
        )

    def footer(self):
        self.computeTitle = label("EST. MODEL COMPUTE", "caption")
        self.counter = label("0.00", "metric")
        self.unit = label("FLOPS", "sub")
        self.counter.mousePressEvent = lambda _: self.expand()
        self.counter.setCursor(Qt.PointingHandCursor)
        self.counter.setToolTip(
            "Click to expand · running average estimated forward operations per second"
        )
        self.spark = plot()
        self.spark.setMaximumHeight(58)
        self.stats = {}
        widgets = []
        for k in ["TOKENS / S", "CPU", "RAM", "GPU", "VRAM"]:
            self.stats[k] = label("N/A" if k in ["GPU", "VRAM"] else "—", "value")
            widgets.extend(
                [
                    QFrame(objectName="divider"),
                    panel(label(k, "caption"), self.stats[k], gap=6, pad=3),
                ]
            )
        return row(
            panel(self.computeTitle, row(self.counter, self.unit, None, gap=5), gap=1),
            (self.spark, 1),
            *widgets,
            pad=16,
            gap=22,
            role="counter",
        )

    def telemetry(self, m):
        self.hardware.update_data(m)
        for k in ["CPU", "GPU", "RAM", "VRAM"]:
            self.stats[k].setText(
                (f"{m[k]:.1f}" + ("%" if k in ["CPU", "GPU"] else " GiB"))
                if k in m
                else "N/A"
            )
            self.stats[k].setToolTip("Unavailable" if k not in m else k)

    def animate(self):
        if self.rate is None:
            self.counter.setText("—")
            self.unit.setText("Unavailable")
            return
        if abs(self.displayed - self.rate) < max(0.001, self.rate * 0.0001):
            self.displayed = self.rate
        else:
            self.displayed += (self.rate - self.displayed) * 0.22
        val, unit = number(self.displayed).split(" ")
        self.counter.setText(val)
        self.unit.setText(unit + "FLOPS")

    def expand(self):
        QMessageBox.information(
            self,
            "Estimated model compute",
            self.hardware.session.text()
            + "\nCurrent or last run · "
            + (f"{self.rate:,.0f} FLOPS" if self.rate != None else "Unavailable")
            + "\nCounts forward matrix operations only. See Settings for assumptions.",
        )

    def select(self, i):
        self.selected = i
        self.inspect()

    def inspect(self):
        n = next((n for n in self.g["nodes"] if n["id"] == self.selected), None)
        widgets = [label("Inspector", "sub")]

        def field(text, w):
            return row(label(text, "muted"), None, w)

        if n:
            k = n["kind"]
            glyph = label()
            glyph.setPixmap(icon(icons[k], colors[k]).pixmap(22, 22))
            widgets.append(
                row(
                    glyph,
                    label(k, "sub"),
                    None,
                    button(
                        "",
                        lambda: self.change("remove", n["id"]),
                        "trash-2",
                        "",
                        "Remove layer",
                    ),
                    pad=8,
                    role="box",
                )
            )
            if k in (
                "Attention",
                "Transformer",
                "ModGPT",
                "Linear",
                "State space",
                "Local attention",
                "Feed forward",
                "MoE",
            ):
                formats = combo(["Inherit"] + QUANT)
                formats.setCurrentText(n.get("quant", "Inherit"))

                def override(value):
                    self.remember()
                    if value == "Inherit":
                        n.pop("quant", None)
                    else:
                        n["quant"] = value
                    QTimer.singleShot(0, self.refresh)

                formats.currentTextChanged.connect(override)
                widgets.append(field("Weights", formats))
            for key, val in {
                **n["config"],
                "repeat": n["repeat"],
                "share": n["share"],
            }.items():
                if key == "path":
                    w = button("Choose .py", self.customfile, "braces", "outline")
                    w.setToolTip(val)
                elif isinstance(val, bool):
                    w = QCheckBox()
                    w.setChecked(val)
                    w.toggled.connect(lambda v, key=key: self.edit(key, v))
                else:
                    w = spin(val)
                    w.valueChanged.connect(lambda v, key=key: self.edit(key, v))
                widgets.append(
                    field(
                        {
                            "kv": "KV heads",
                            "top": "Top K",
                            "share": "Share weights",
                            "llama": "Llama block",
                        }.get(key, key.capitalize()),
                        w,
                    )
                )
            if k in ("Attention", "Transformer", "ModGPT"):
                c = n["config"]
                widgets.append(
                    label(
                        "Multi-head"
                        if c["kv"] == c["heads"]
                        else "Multi-query"
                        if c["kv"] == 1
                        else "Grouped-query",
                        "muted",
                    )
                )
        widgets.extend(
            [
                label("INPUT SHAPE", "caption"),
                field("Batch size", self.batch),
                field("Sequence", self.seq),
                label("ARCHITECTURE", "caption"),
            ]
        )
        if self.a:
            for title, key in [
                ("Parameters", "params"),
                ("Active / token", "active"),
                ("Forward FLOPs", "ops"),
                ("Inference est.", "infer"),
                ("Training est.", "train"),
                ("Complexity", "complexity"),
            ]:
                x = self.a[key]
                text = (
                    "Unavailable"
                    if self.a["unknown"]
                    else f"{x:,}"
                    if key in ["params", "active"]
                    else f"{x / 2**20:.2f} MiB"
                    if key in ["train", "infer"]
                    else number(x).strip()
                    if key == "ops"
                    else x
                )
                widgets.append(field(title, label(text, "sub")))
        else:
            err = label(self.canvas.error, "muted")
            err.setWordWrap(True)
            widgets.append(err)
        old = self.inspector.takeWidget()
        pos = self.inspector.verticalScrollBar().value()
        self.inspector.setWidget(panel(*widgets, None, pad=17, gap=12, role="surface"))
        if old:
            old.deleteLater()
        self.inspector.verticalScrollBar().setValue(pos)

    def refresh(self, *_):
        self.weight_mode.blockSignals(True)
        self.weight_mode.setCurrentText(weight_mode(self.g))
        self.weight_mode.blockSignals(False)
        self.update_name()
        try:
            self.a = analyze(self.g, self.batch.value(), self.seq.value())
            self.canvas.rows = self.a["rows"]
            self.canvas.error = ""
        except Exception as e:
            self.a = None
            self.canvas.rows = {}
            self.canvas.error = str(e)
        self.canvas.load(self.g, self.selected)
        self.valid.setText(
            f"  ✓   Valid graph    ·    {len(self.g['nodes'])} layers"
            if self.a
            else "  " + self.canvas.error[:48]
        )
        self.valid.setStyleSheet("color:" + T["good" if self.a else "error"])
        self.inspect()

    def remember(self):
        self.undo.append(deepcopy(self.g))
        del self.undo[:-60]
        self.redo.clear()

    def history(self, forward):
        src, dest = (self.redo, self.undo) if forward else (self.undo, self.redo)
        if src:
            dest.append(self.g)
            self.g = src.pop()
            self.clear_weights()
            self.refresh()

    def edit(self, key, val):
        n = self.canvas.blocks[self.selected].n
        self.remember()
        (n if key in ["repeat", "share"] else n["config"])[key] = val
        self.clear_weights()
        QTimer.singleShot(0, self.refresh)

    def change(self, op, arg):
        self.remember()
        nodes = self.g["nodes"]
        lookup = {n["id"]: n for n in nodes}
        if op == "move":
            for i, (x, y) in arg.items():
                lookup[i].update(x=x, y=y)
            self.update_name()
            return
        self.clear_weights()
        if op == "add":
            kind, p = arg
            parent = lookup.get(self.selected, nodes[-1] if nodes else None)
            i = max(lookup, default=-1) + 1
            if p is None:
                x, y = (parent["x"], parent["y"] + 100) if parent else (0, 0)
                for n in nodes:
                    if n["y"] >= y:
                        n["y"] += 100
                if parent:
                    for n in nodes:
                        n["inputs"] = [
                            i if a == parent["id"] else a for a in n["inputs"]
                        ]
            else:
                x, y = p.x(), p.y()
            nodes.append(
                node(
                    i,
                    kind,
                    [parent["id"]]
                    if parent
                    and (
                        p is None or not any(parent["id"] in n["inputs"] for n in nodes)
                    )
                    else [],
                    x,
                    y,
                )
            )
            self.selected = i
        elif op == "link":
            src, dst = arg
            n = lookup[dst]
            n["inputs"] = (
                [*n["inputs"][:1], src]
                if n["kind"] == "Residual" and n["inputs"]
                else [src]
            )
        elif op == "disconnect":
            lookup[arg]["inputs"] = []
        elif op == "remove" and arg in lookup:
            prev = lookup[arg]["inputs"][:1]
            nodes.remove(lookup[arg])
            for n in nodes:
                n["inputs"] = [
                    v for j in n["inputs"] for v in (prev if j == arg else [j])
                ]
            self.selected = prev[0] if prev else None
        self.refresh()
        if op == "add" and p is None:
            self.canvas.fit()

    def replace(self, g, path=None, recovered=False):
        if not self.confirm_changes():
            return
        self.new_draft()
        self.undo.clear()
        self.redo.clear()
        self.graph_path = path
        self.saved_graph = None if recovered else deepcopy(g)
        self.g = g
        self.selected = g["nodes"][0]["id"] if g["nodes"] else None
        self.clear_weights()
        self.goto(0)
        self.refresh()
        QTimer.singleShot(10, self.canvas.fit)

    def warn(self, text):
        QMessageBox.warning(self, "Atlas Forge", str(text))

    def new_draft(self):
        self.draft = self.recovery / (uuid4().hex + ".json")
        self.last_draft = None

    def update_name(self):
        self.name.setText(("• " if self.g != self.saved_graph else "") + self.g["name"])
        self.name.setToolTip(str(self.graph_path or "Unsaved architecture"))

    def update_draft_status(self):
        count = sum(1 for _ in self.recovery.glob("*.json"))
        self.draft_status.setText(f"{count} recovery copies  ·  {self.recovery}")
        self.draft_status.setWordWrap(True)

    def clear_draft(self):
        self.last_draft = None
        try:
            self.draft.unlink(missing_ok=True)
            self.update_draft_status()
        except OSError as error:
            self.draft_status.setText(str(error))

    def autosave(self):
        if not self.auto.isChecked():
            return
        if self.saved_graph == self.g:
            if self.last_draft is not None:
                self.clear_draft()
            return
        if self.last_draft == self.g and self.draft.exists():
            return
        try:
            self.recovery.mkdir(exist_ok=True)
            atomic_save(self.draft, json.dumps(self.g, indent=2))
            self.last_draft = deepcopy(self.g)
            self.update_draft_status()
            self.name.setToolTip(f"Recovery copy saved · {self.draft}")
        except OSError as error:
            self.status.setText("Autosave failed")
            self.draft_status.setText(str(error))

    def recover(self):
        if not any(self.recovery.glob("*.json")):
            return QMessageBox.information(
                self, "Recovery", "No recovery copies found."
            )
        path, _ = QFileDialog.getOpenFileName(
            self, "Recover architecture", str(self.recovery), "JSON (*.json)"
        )
        if path:
            self.load_graph(path, True)

    def confirm_changes(self):
        if self.g != self.saved_graph:
            choice = QMessageBox.question(
                self,
                "Unsaved architecture",
                f"Save changes to {self.g['name']}?",
                QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel,
                QMessageBox.Save,
            )
            if choice == QMessageBox.Save:
                return self.save()
            if choice != QMessageBox.Discard:
                return False
        self.clear_draft()
        return True

    def save(self):
        if not self.graph_path:
            return self.save_as()
        try:
            if (
                json.loads(self.graph_path.read_text(encoding="utf8"))
                != self.saved_graph
            ):
                return self.save_as()
        except (OSError, ValueError):
            return self.save_as()
        return self.write_graph(self.graph_path)

    def save_as(self):
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Save architecture",
            str(self.graph_path or (Path(self.g["name"]).name + ".json")),
            "JSON (*.json)",
        )
        if not path:
            return False
        return self.write_graph(Path(path))

    def write_graph(self, path):
        try:
            if path.resolve().parent == self.recovery.resolve():
                raise ValueError("Choose a destination outside the recovery folder.")
            saved = dict(self.g, name=path.stem)
            atomic_save(path, json.dumps(saved, indent=2))
            self.graph_path = path
            self.g["name"] = saved["name"]
            self.saved_graph = deepcopy(self.g)
            self.clear_draft()
            self.update_name()
            self.status.setText("Saved")
            return True
        except Exception as error:
            self.warn(error)
            return False

    def open(self):
        f, _ = QFileDialog.getOpenFileName(
            self,
            "Open Atlas graph, exported Python or Llama config",
            "",
            "Architecture (*.json *.py)",
        )
        if f:
            self.load_graph(f)

    def load_graph(self, f, recovered=False):
        try:
            path = Path(f)
            recovered = recovered or path.resolve().parent == self.recovery.resolve()
            native = path.suffix.lower() == ".json"
            if path.stat().st_size > 5000000:
                raise ValueError("Architecture file exceeds 5 MB")
            text = path.read_text(encoding="utf8")
            if f.endswith(".py"):
                g = import_python(text)
            else:
                g = json.loads(text)
            if "model_type" in g:
                native = False
                g = hf(g)
            if (
                g["version"] != 1
                or not isinstance(g["name"], str)
                or len(g["nodes"]) > 500
            ):
                raise ValueError("Invalid graph")
            seen = set()
            for n in g["nodes"]:
                if (
                    n["kind"] not in defaults
                    or type(n["id"]) != int
                    or n["id"] in seen
                    or not all(
                        isinstance(n[k], (int, float)) and abs(n[k]) < 1e6
                        for k in ("x", "y")
                    )
                    or not isinstance(n["inputs"], list)
                    or not all(type(v) == int for v in n["inputs"])
                    or type(n["repeat"]) != int
                    or type(n["share"]) != bool
                    or n["config"].keys() != defaults[n["kind"]].keys()
                    or any(
                        type(v) != type(defaults[n["kind"]][k])
                        for k, v in n["config"].items()
                    )
                ):
                    raise ValueError("Malformed layer")
                seen.add(n["id"])
            if type(g.get("ternary", False)) != bool:
                raise ValueError("Invalid ternary setting")
            self.replace(g, path if native and not recovered else None, recovered)
        except Exception as e:
            self.warn(e)

    def source(self):
        try:
            text = export(self.g)
            f, _ = QFileDialog.getSaveFileName(
                self, "Export standalone PyTorch", "atlas_model.py", "Python (*.py)"
            )
            if f:
                atomic_save(f, text)
        except Exception as e:
            self.warn(e)

    def customfile(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Select module with build(width)", "", "Python (*.py)"
        )
        if path:
            self.edit("path", path)

    def clear_weights(self):
        self.weights = ""
        self.pathlabel.setText("Random initialization · seed 42")

    def attach(self):
        f, _ = QFileDialog.getOpenFileName(
            self,
            "Attach matching state dictionary",
            "",
            "Weights (*.safetensors *.pt *.pth)",
        )
        if f:
            self.weights = f
            self.pathlabel.setText(f)

    def train_save(self):
        f, _ = QFileDialog.getSaveFileName(
            self,
            "Save trained state",
            "trained.safetensors",
            "SafeTensors (*.safetensors)",
        )
        if f and not self.proc:
            self.mode.setCurrentText("Training")
            self.dispatch(False, f)

    def dispatch(self, benchmark=False, output="", operation="", options=None):
        if self.proc:
            self.proc.kill()
            self.status.setText("Stopped")
            return
        if not self.a:
            self.warn(self.canvas.error)
            return
        try:
            check_inputs(self.g, self.weights)
        except PermissionError as error:
            self.warn(error)
            return
        if self.a["unknown"]:
            paths = [
                n["config"]["path"] for n in self.g["nodes"] if n["kind"] == "Custom"
            ]
            if (
                QMessageBox.question(
                    self,
                    "Authorize custom code",
                    "These files will run with your full local permissions. Only approve trusted code.\n"
                    + "\n".join(paths),
                    QMessageBox.Yes | QMessageBox.No,
                    QMessageBox.No,
                )
                != QMessageBox.Yes
            ):
                return
        self.job = dict(
            g=deepcopy(self.g),
            dataset=self.dataset_path,
            batch=self.batch.value(),
            seq=self.seq.value(),
            mode=self.mode.currentText(),
            device=self.device.currentText(),
            precision=self.precision.currentText(),
            steps=(self.lab.steps if benchmark else self.steps).value(),
            warm=self.lab.warm.value() if benchmark else 1,
            benchmark=benchmark,
            profile=self.profile.isChecked() and not benchmark,
            weights=self.weights,
            output=output,
        )
        self.job.update(self.work.settings())
        self.job.update(
            cpu_threads=self.threads.value(),
            gpu_duty=self.compute.value(),
            gpu_memory=self.memory.value(),
        )
        if operation:
            self.job.update(operation=operation, options=options or {})
            self.work.report(operation, "Running…")
        if not benchmark:
            if self.job["mode"] == "Training":
                self.job.update(
                    checkpoint=self.work.paths["checkpoint"].text(),
                    resume=self.work.paths["resume"].text(),
                    interval=self.work.interval.value(),
                )
            if self.job["profile"]:
                self.job.update(profile_path=self.work.paths["profile_path"].text())
            self.goto(1)
            self.trace.reset(self.job["g"], self.a["rows"])
        self.trace.openbutton.setEnabled(False)
        self.trace.save.setEnabled(False)
        self.lab.runbutton.setEnabled(False)
        self.runbutton.setText("Stop")
        self.runbutton.setIcon(icon("square", "#ffffff"))
        self.computeTitle.setText(
            "EST. FLOPS  /  " + self.job["precision"] + "  ·  LIVE"
        )
        self.hist.clear()
        self.spark.clear()
        self.rate = 0
        self.displayed = 0
        self.stats["TOKENS / S"].setText("—")
        self.status.setText("Starting PyTorch…")
        self.accounted = 0
        self.err = ""
        self.done = False
        self.proc = QProcess(self)
        self.proc.setWorkingDirectory(str(Path(__file__).parent))
        self.proc.readyReadStandardOutput.connect(self.receive)
        self.proc.readyReadStandardError.connect(self.stderr)
        self.proc.finished.connect(self.finished)
        python = Path(
            self.cuda_python
            if self.job["device"] == "CUDA" and self.cuda_python
            else sys.executable
        )
        if python.name.lower() == "pythonw.exe":
            python = python.with_name("python.exe")
        self.proc.errorOccurred.connect(self.process_error)
        self.proc.start(
            str(python),
            [
                "-B",
                "-X",
                "utf8",
                "-u",
                str(Path(__file__).with_name("worker.py").resolve()),
            ],
        )
        self.proc.write(json.dumps(self.job).encode() + b"\n")
        self.proc.closeWriteChannel()

    def process_error(self, error):
        if error == QProcess.FailedToStart:
            self.err = self.proc.errorString()
            self.finished(-1, QProcess.CrashExit)

    def stderr(self):
        self.err = (
            self.err + bytes(self.proc.readAllStandardError()).decode(errors="replace")
        )[-1800:]

    def receive(self):
        batch = []
        while self.proc.canReadLine():
            try:
                m = json.loads(bytes(self.proc.readLine()))
            except Exception:
                continue
            if "error" in m:
                self.err = m["error"]
            if "profile" in m:
                self.trace.prof.setPlainText(m["profile"])
                self.trace.prof.show()
            if "step" in m:
                if m["events"]:
                    for e in m["events"]:
                        e.update(step=m["step"], loss=m["loss"], token=m["token"])
                    batch.extend(m["events"])
                count = m["step"]
                remaining = max(0, self.job["steps"] - count) * m["elapsed"] / count
                self.status.setText(
                    f"{count} / {self.job['steps']} · ~{remaining:.1f}s left"
                )
                self.stats["TOKENS / S"].setText(f"{m['speed']:,.0f}")
                if m["ops"] is not None:
                    self.rate = m["ops"] * count / m["elapsed"]
                    key = (
                        self.job["device"]
                        + " · "
                        + self.job["precision"]
                        + (
                            (" · " + weight_mode(self.job["g"]))
                            if weight_mode(self.job["g"]) != "Dense"
                            else ""
                        )
                    )
                    values = self.session.setdefault(key, [0, 0])
                    values[0] += m["ops"] * (count - self.accounted)
                    self.accounted = count
                    values[1] = max(values[1], self.rate)
                    self.hardware.session.setText(
                        "\n".join(
                            f"{key}    /    Estimated forward total  {v[0]:,}    /    Peak {number(v[1])}FLOPS"
                            for key, v in self.session.items()
                        )
                    )
                    self.hist.append(self.rate)
                    del self.hist[:-120]
                else:
                    self.rate = None
            if "trial" in m:
                self.lab.add(m["trial"], m["architecture"])
            if "progress" in m:
                self.status.setText(m["progress"])
            if "report" in m:
                self.done = True
                self.work.report(self.job["operation"], m["report"])
                self.status.setText("Complete")
            if "result" in m:
                self.done = True
                self.lab.add(m["result"], self.job["g"])
                self.work.report("Latest run", m["result"])
                if self.job["mode"] == "Training":
                    self.stats["TOKENS / S"].setToolTip(
                        f"{m['result']['samples']:,.1f} training samples/s"
                    )
                else:
                    self.stats["TOKENS / S"].setToolTip(
                        "Generated tokens/s"
                        if self.job["mode"] == "Generate"
                        else "Input tokens/s"
                    )
                self.status.setText(f"Done  ·  {m['result']['ms']:.2f} ms")
        if batch:
            self.trace.append(batch)
        chart(self.spark, self.hist)

    def finished(self, code, status):
        self.receive()
        self.stderr()
        self.proc.deleteLater()
        self.proc = None
        self.trace.livebutton.setEnabled(False)
        self.trace.openbutton.setEnabled(True)
        self.trace.save.setEnabled(True)
        self.lab.runbutton.setEnabled(True)
        self.runbutton.setText("Run")
        self.runbutton.setIcon(icon("play", "#ffffff"))
        self.computeTitle.setText(
            "EST. FLOPS  /  " + self.job["precision"] + "  ·  LAST"
        )
        if not self.job["benchmark"] and self.trace.follow and self.trace.events:
            self.trace.replay()
        elif not self.job["benchmark"] and not self.trace.events:
            self.trace.status.setText("No capture")
        if not self.done and self.status.text() != "Stopped":
            self.status.setText("Failed")
            self.warn(self.err or "Worker exited unexpectedly")

    def closeEvent(self, e):
        if not self.confirm_changes():
            e.ignore()
            return
        self.autotimer.stop()
        self.monitor.requestInterruption()
        self.monitor.wait()
        if self.proc:
            self.status.setText("Stopped")
            self.proc.kill()
            self.proc.waitForFinished()
        for k, v in dict(
            geometry=self.saveGeometry(),
            split=self.mainSplit.saveState(),
            precision=self.precision.currentText(),
            device=self.device.currentText(),
            profile=self.profile.isChecked(),
        ).items():
            self.settings.setValue(k, v)
        self.settings.sync()
        self.lab.db.close()
        super().closeEvent(e)


def application():
    app = QApplication.instance() or QApplication(sys.argv)
    app.setStyle("Fusion")
    QFontDatabase.addApplicationFont(str(assets / "Inter.ttf"))
    app.setApplicationName("Atlas Forge")
    app.setOrganizationName("Atlas AI")
    return app


if __name__ == "__main__":
    app = application()
    window = Forge()
    window.show()
    sys.exit(app.exec())
