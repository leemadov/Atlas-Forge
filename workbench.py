"""Desktop research and training controls. Long operations run in the model process."""

from ui import *
from schedules import default_lr, default_schedule
import json, math
from experiments import compare, diagnose, roofline
from storage import atomic_save


def decimal(value, low, high):
    w = QDoubleSpinBox()
    w.setDecimals(6 if high <= 1 else 2)
    w.setRange(low, high)
    w.setValue(value)
    w.setSingleStep(value / 10 or 0.1)
    return w


class Workbench(QWidget):
    def __init__(self, window):
        super().__init__()
        self.host = window
        self.optimizer = combo(
            [
                "AdamW",
                "nanoGPT (AdamW)",
                "Muon",
                "modded-nanoGPT",
                "Lion",
                "Adafactor",
                "SGD",
            ]
        )
        self.optimizer.setToolTip(
            "nanoGPT uses AdamW with β=(0.9, 0.95) and 0.1 weight decay on matrices and higher ranks only.\n"
            "modded-nanoGPT uses Muon and AdamW with zero decay and a linear warmdown.\n"
            "Muon updates hidden matrices with AdamW for embeddings, output and vectors. SGD uses Nesterov momentum."
        )
        self.optimizer.setCurrentText(window.settings.value("optimizer", "AdamW"))
        self.optimizer.currentTextChanged.connect(
            lambda value: window.settings.setValue("optimizer", value)
        )
        self.lr = decimal(default_lr(self.optimizer.currentText()), 0.000001, 1)
        self.optimizer.currentTextChanged.connect(
            lambda name: self.lr.setValue(default_lr(name))
        )
        self.schedule = combo(["Constant", "Cosine", "Linear", "Step", "Warmdown"])
        self.schedule.setCurrentText(default_schedule(self.optimizer.currentText()))

        def update_schedule(name):
            if name == "modded-nanoGPT" or self.schedule.currentText() == "Warmdown":
                self.schedule.setCurrentText(default_schedule(name))

        self.optimizer.currentTextChanged.connect(update_schedule)
        self.horizon = spin(100)
        self.clip = decimal(0, 0, 1000)
        self.seed = spin(42, 2147483647, 0)
        self.interval = spin(10)
        self.val = spin(1, 100)
        self.head = spin(0, 1023, 0)
        self.budget = spin(8192, 1000000)
        self.prompt = QPlainTextEdit()
        self.prompt.setPlaceholderText("Enter a prompt")
        self.prompt.setMaximumHeight(110)
        self.temp = decimal(0.8, 0, 10)
        self.top = spin(10, 1000)
        self.filter = QLineEdit()
        self.filter.setPlaceholderText("Keep lines containing…")
        self.vocab = spin(512, 100000, 257)
        self.out = QPlainTextEdit()
        self.out.setReadOnly(True)
        self.out.setPlaceholderText("Run a study to see results here.")
        self.paths = {}
        self.tabs = QTabWidget()
        self.tabs.setStyleSheet(
            "QTabBar::tab {padding: 9px 10px; border:none; background: transparent;} QTabBar::tab:selected {border-bottom: 2px solid #729eff;}"
        )

        def line(name, w):
            return row(label(name, "muted"), None, w)

        def action(text, fn):
            return button(text, fn, "", "outline")

        def file(key, title, pattern, save=False):
            entry = QLineEdit()
            entry.setReadOnly(True)
            entry.setPlaceholderText("None")
            self.paths[key] = entry

            def pick():
                choose = (
                    QFileDialog.getSaveFileName if save else QFileDialog.getOpenFileName
                )
                f, _ = choose(self, title, "", pattern)
                if f:
                    entry.setText(f)
                    entry.setToolTip(f)

            return row(
                button(title, pick, "folder-open"),
                (entry, 1),
                button("", entry.clear, "trash-2"),
            )

        def page(title, *items):
            self.tabs.addTab(
                scroll(panel(*items, None, pad=14, gap=12, role="surface")), title
            )

        self.micro = spin(0, 512, 0)
        self.rank = spin(0, 128, 0)
        self.patience = spin(0, 1000, 0)
        self.sdpa = QCheckBox("PyTorch SDPA in benchmarks")
        self.recompute = QCheckBox("Recompute activations during backward")
        self.curve = plot("Learning rate by step")
        self.curve.setMinimumHeight(105)
        page(
            "Train",
            row(label("Optimizer"), self.optimizer, None),
            row(label("Learning rate"), self.lr, None, self.schedule),
            row(label("Horizon"), self.horizon, None, label("Clip norm"), self.clip),
            self.curve,
            row(label("Seed"), self.seed, None, label("Save every"), self.interval),
            file("checkpoint", "Checkpoint", "SafeTensors (*.safetensors)", True),
            file("resume", "Resume", "SafeTensors (*.safetensors)"),
            row(
                label(
                    "Steps in Settings · checkpoint paths apply to traced training",
                    "muted",
                ),
                None,
            ),
            action("Start training", self.train),
        )
        page(
            "Memory",
            label("TRAINING", "caption"),
            line("Microbatch size", self.micro),
            label(
                "0 uses the full batch. Smaller chunks accumulate gradients.", "muted"
            ),
            self.recompute,
            line("LoRA rank · dense weights", self.rank),
            label("0 trains all weights. Export merges adapters.", "muted"),
            line("Early stop · validation checks", self.patience),
            label("0 disables early stopping.", "muted"),
            label("ATTENTION", "caption"),
            self.sdpa,
            label("Trace uses explicit attention to capture heatmaps.", "muted"),
        )
        page(
            "Data",
            line("Validation batches", self.val),
            file("tokenizer", "Tokenizer", "Tokenizer (*.model *.json)"),
            action("Inspect selected dataset", lambda: self.study("Explore")),
            row(
                (self.filter, 1),
                action(
                    "Save filtered text",
                    lambda: self.target(
                        "Filter", "Text (*.txt)", filter=self.filter.text()
                    ),
                ),
            ),
            label("TRAIN TOKENIZER ON SELECTED TEXT", "caption"),
            line("Vocabulary", self.vocab),
            action(
                "Train byte BPE",
                lambda: self.target(
                    "Tokenizer", "BPE (*.json)", size=self.vocab.value()
                ),
            ),
            action(
                "Train SentencePiece",
                lambda: self.target(
                    "Tokenizer", "SentencePiece (*.model)", size=self.vocab.value()
                ),
            ),
        )
        page(
            "Play",
            label("Use the attached weights and selected tokenizer.", "muted"),
            self.prompt,
            line("Temperature · 0 for greedy", self.temp),
            line("Top K", self.top),
            file("second", "Compare weights", "SafeTensors (*.safetensors)"),
            action("Generate and inspect probabilities", self.play),
        )
        page(
            "Research",
            line("Memory budget · MiB", self.budget),
            action(
                "Predict · three-step calibration",
                lambda: self.study("Predict", budget=self.budget.value() * 2**20),
            ),
            action(
                "Optimize · test three learning rates", lambda: self.study("Optimize")
            ),
            action("Compare projection formats", lambda: self.study("Formats")),
            action(
                "Search attention and sharing variants", lambda: self.study("Research")
            ),
            action(
                "Probe batch sizes · full batches",
                lambda: self.study("Batch search", budget=self.budget.value() * 2**20),
            ),
            action(
                "Ablate selected layer · inference",
                lambda: self.study("Ablate", node=self.host.selected),
            ),
            action(
                "Ablate selected attention head · inference",
                lambda: self.study(
                    "Ablate", node=self.host.selected, head=self.head.value()
                ),
            ),
            action("Compare with saved graph", self.compare),
            action("Analyze roofline measurements", self.roofline),
            label(
                "Trials use benchmark steps. Results are saved in Benchmarks.", "muted"
            ),
        )
        page(
            "Export",
            action("PyTorch module", window.source),
            action(
                "ONNX · fixed input size",
                lambda: self.target("Convert", "ONNX (*.onnx)"),
            ),
            action(
                "GGUF · Llama with SentencePiece",
                lambda: self.target("Convert", "GGUF (*.gguf)"),
            ),
            action(
                "Pack projections · 2-bit ternary",
                lambda: self.target("Convert", "SafeTensors (*.safetensors)"),
            ),
            row(
                *[
                    action(
                        f"{kind} · INT4",
                        lambda k=kind: self.target(
                            "Calibrate", "SafeTensors (*.safetensors)", algorithm=k
                        ),
                    )
                    for kind in ("GPTQ", "AWQ")
                ]
            ),
            file("profile_path", "Profiler timeline", "Chrome trace (*.json)", True),
            line("Attention head · zero based", self.head),
            action("Compare current trace with recording", self.compare_trace),
        )
        self.title = label("Experiment results", "sub")
        self.extra = QPlainTextEdit()
        self.extra.setReadOnly(True)
        self.extra.hide()
        self.summary = QTableWidget()
        self.summary.setEditTriggers(QTableWidget.NoEditTriggers)
        self.summary.verticalHeader().hide()
        self.summary.hide()
        right = panel(
            row(self.title, None, action("Save report", self.save)),
            self.summary,
            (row((self.out, 1), (self.extra, 1)), 1),
            pad=15,
            role="surface",
        )
        self.tabs.setMinimumWidth(420)
        view = split(self.tabs, right)
        view.setSizes([515, 585])
        lay = QVBoxLayout(self)
        lay.addWidget(
            panel(
                row(
                    label("Workbench", "title"),
                    None,
                    label("Atlas AI   /   Research tools", "muted"),
                ),
                (view, 1),
                pad=12,
                gap=16,
            )
        )
        for w in (self.lr, self.horizon):
            w.valueChanged.connect(self.redraw)
        self.schedule.currentTextChanged.connect(self.redraw)
        self.redraw()

    def redraw(self, *_):
        h = self.horizon.value()
        x = np.linspace(0, h, min(h + 1, 500))
        from schedules import rate

        self.curve.clear()
        self.curve.plot(
            x,
            [rate(self.lr.value(), self.schedule.currentText(), i, h) for i in x],
            pen=pg.mkPen(T["accent"], width=2),
        )

    def settings(self):
        return dict(
            microbatch=self.micro.value(),
            lora_rank=self.rank.value(),
            patience=self.patience.value(),
            sdpa=self.sdpa.isChecked(),
            recompute=self.recompute.isChecked(),
            optimizer=self.optimizer.currentText(),
            lr=self.lr.value(),
            schedule=self.schedule.currentText(),
            clip=self.clip.value(),
            horizon=self.horizon.value(),
            seed=self.seed.value(),
            validation_batches=self.val.value(),
            tokenizer=self.paths["tokenizer"].text(),
            capture_head=self.head.value(),
        )

    def train(self):
        self.host.mode.setCurrentText("Training")
        if not self.host.proc:
            self.host.dispatch()

    def play(self):
        if not self.prompt.toPlainText():
            return self.host.warn("Enter a prompt")
        self.study(
            "Playground",
            second=self.paths["second"].text(),
            prompt=self.prompt.toPlainText(),
            temperature=self.temp.value(),
            top_k=self.top.value(),
        )

    def target(self, op, pattern, **values):
        f, _ = QFileDialog.getSaveFileName(self, op, "", pattern)
        if f:
            self.study(op, target=f, **values)

    def study(self, op, **options):
        if self.host.proc:
            return self.host.warn("Stop the current run first")
        self.host.dispatch(True, operation=op, options=options)

    def report(self, title, data):
        self.title.setText(title)
        self.extra.hide()
        self.summary.hide()
        if isinstance(data, list) and data and "option" in data[0]:
            fields = ["option", "validation", "accuracy", "ms", "tokens_s"]
            self.summary.setColumnCount(len(fields))
            self.summary.setRowCount(len(data))
            self.summary.setHorizontalHeaderLabels(
                ["Trial", "Loss", "Accuracy", "ms", "Tokens/s"]
            )
            for i, trial in enumerate(data):
                for j, k in enumerate(fields):
                    v = trial[k]
                    self.summary.setItem(
                        i,
                        j,
                        QTableWidgetItem(
                            "—"
                            if v is None
                            else f"{v:.5g}"
                            if isinstance(v, float)
                            else str(v)
                        ),
                    )
            self.summary.resizeColumnsToContents()
            self.summary.show()
        if isinstance(data, dict) and "comparison" in data:
            data = dict(data)
            other = data.pop("comparison")
            self.extra.setPlainText(
                other.pop("text") + "\n\n" + json.dumps(other, indent=2)
            )
            self.extra.show()
        if isinstance(data, dict) and "text" in data:
            self.out.setPlainText(
                data["text"]
                + "\n\n"
                + json.dumps({k: v for k, v in data.items() if k != "text"}, indent=2)
            )
        else:
            self.out.setPlainText(json.dumps(data, indent=2, ensure_ascii=False))

    def save(self):
        f, _ = QFileDialog.getSaveFileName(
            self, "Save report", "report.txt", "Text (*.txt)"
        )
        if f:
            atomic_save(
                f,
                self.out.toPlainText()
                + (
                    "\n\nComparison\n" + self.extra.toPlainText()
                    if not self.extra.isHidden()
                    else ""
                ),
            )

    def roofline(self):
        f, _ = QFileDialog.getOpenFileName(
            self, "Select roofline measurements", "", "JSON (*.json)"
        )
        if f:
            try:
                self.report("Roofline", roofline(f))
            except Exception as e:
                self.host.warn(e)

    def compare(self):
        f, _ = QFileDialog.getOpenFileName(self, "Compare graph", "", "JSON (*.json)")
        if f:
            try:
                self.report(
                    "Saved minus current",
                    compare(
                        self.host.g,
                        json.loads(Path(f).read_text(encoding="utf8")),
                        self.host.batch.value(),
                        self.host.seq.value(),
                    ),
                )
            except Exception as e:
                self.host.warn(e)

    def compare_trace(self):
        f, _ = QFileDialog.getOpenFileName(self, "Compare trace", "", "JSON (*.json)")
        if f:
            try:
                self.report(
                    "Trace comparison",
                    dict(
                        current=diagnose(self.host.trace.events),
                        saved=diagnose(
                            json.loads(Path(f).read_text(encoding="utf8"))["events"]
                        ),
                    ),
                )
            except Exception as e:
                self.host.warn(e)
