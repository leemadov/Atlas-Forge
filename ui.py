from canvas import *
import pyqtgraph as pg
import numpy as np


def label(text="", role=""):
    l = QLabel(str(text))
    l.setObjectName(role)
    l.setTextFormat(Qt.PlainText)
    return l


def button(text, fn, name="", role="", tip=""):
    b = QPushButton(text)
    b.setObjectName(role)
    b.setCursor(Qt.PointingHandCursor)
    if name:
        b.setProperty("glyph", name)
        b.setIcon(icon(name, T["ink"]))
        if not text:
            b.setFixedWidth(32)
    b.clicked.connect(lambda _: fn())
    if tip:
        b.setToolTip(tip)
    return b


def combo(items):
    w = QComboBox()
    w.addItems(items)
    return w


def spin(value, maximum=1000000, minimum=1):
    w = QSpinBox()
    w.setRange(minimum, maximum)
    w.setValue(value)
    w.setKeyboardTracking(False)
    w.setMinimumWidth(75)
    return w


def panel(*items, vertical=True, pad=0, gap=8, role=""):
    w = QFrame()
    w.setObjectName(role)
    layout = QVBoxLayout(w) if vertical else QHBoxLayout(w)
    layout.setContentsMargins(pad, pad, pad, pad)
    layout.setSpacing(gap)
    for it in items:
        if it is None:
            layout.addStretch()
        elif isinstance(it, tuple):
            layout.addWidget(*it)
        else:
            layout.addWidget(it)
    return w


def row(*items, **kwargs):
    return panel(*items, vertical=False, **kwargs)


def scroll(w):
    s = QScrollArea()
    s.setWidgetResizable(True)
    s.setWidget(w)
    s.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
    return s


def split(*items):
    s = QSplitter()
    for w in items:
        s.addWidget(w)
    s.setChildrenCollapsible(False)
    return s


def plot(title=""):
    p = pg.PlotWidget(background=T["panel"])
    p.setMinimumSize(80, 48)
    p.setMenuEnabled(False)
    p.hideButtons()
    if title:
        p.setTitle(title, color=T["muted"], size="10pt")
        p.showGrid(x=False, y=True, alpha=0.16)
    else:
        p.hideAxis("left")
        p.hideAxis("bottom")
        p.setMouseEnabled(False, False)
    return p


def chart(p, values, clr="accent"):
    p.clear()
    if len(values):
        p.plot(
            values,
            pen=pg.mkPen(T[clr], width=2),
            symbol="o" if len(values) == 1 else None,
        )


def style(root):
    root.setStyleSheet(
        """
    QWidget { color:%ink; background:transparent; font-family:Inter; font-size:13px; border:none; }
    QMainWindow, QStackedWidget {background:%bg}
    QFrame#surface,QScrollArea,QListWidget,QTableWidget,QMenu,QComboBox QAbstractItemView {background:%panel;}
    QFrame#bar {background:%panel;border-bottom:1px solid %line;}
    QFrame#counter {background:%panel;border-top:1px solid %line;}
    QFrame#box {background:%card;border:1px solid %line;border-radius:7px;}
    QFrame#divider {background:%line;max-width:1px;min-width:1px;}
    QLabel#title {font-size:20px;font-weight:600;}
    QLabel#brand {font-size:17px;font-weight:650;}
    QLabel#caption {font-size:10px;font-weight:650;letter-spacing:1px;color:%muted;}
    QLabel#muted {color:%muted;font-size:12px;}
    QLabel#good {color:%good;font-weight:550;font-size:12px;}
    QLabel#value {font-size:17px;font-weight:550;}
    QLabel#metric {font-size:29px;font-weight:550;}
    QLabel#sub {font-weight:600;font-size:13px;}
    QPushButton {font-weight:500;min-height:31px;padding:0 10px;border-radius:5px;}
    QPushButton#nav {color:%muted; padding:0 11px;}
    QPushButton#nav:checked,QPushButton:hover,QListWidget::item:hover,QMenu::item:selected {background:%line;color:%ink;}
    QPushButton#primary {background:#487ce9;color:white;font-weight:600;padding:0 16px;}
    QPushButton#primary:hover {background:#568bf7;}
    QPushButton#outline {border:1px solid %line;}
    QPushButton:disabled {color:%muted;}
    QSpinBox,QLineEdit,QComboBox,QPlainTextEdit {background:%bg;border:1px solid %line;min-height:29px;border-radius:5px;padding:0 7px;selection-background-color:#477ae4;}
    QCheckBox::indicator {width:15px;height:15px;border:1px solid %muted;border-radius:4px;background:%bg;}
    QCheckBox::indicator:checked {background:#487ce9;border-color:#487ce9;image:url(%check);}
    QSpinBox::up-button, QSpinBox::down-button {width:15px;background:%card;border-left:1px solid %line;}
    QSpinBox::up-arrow {image:url(%plus);width:10px;height:10px;}
    QSpinBox::down-arrow {image:url(%minus);width:10px;height:10px;}
    QSlider::handle:horizontal {background:%accent;width:12px;margin:-4px 0;border-radius:6px;}
    QSlider::groove:horizontal {background:%line;height:4px;}
    QSlider::sub-page:horizontal {background:%accent;}
    QSpinBox:focus,QLineEdit:focus,QComboBox:focus {border:1px solid %accent;}
    QListWidget::item {height:33px;padding:0 6px;border-radius:5px;}
    QListWidget::item:selected,QTableWidget::item:selected {background:%line;color:%ink;}
    QSplitter::handle {background:%line;width:1px;}
    QScrollBar:vertical {width:6px;background:transparent;}
    QScrollBar::handle:vertical {background:%line;border-radius:3px;min-height:25px;}
    QScrollBar::add-line:vertical,QScrollBar::sub-line:vertical {height:0;}
    QHeaderView::section {background:%card;color:%muted;padding:8px;border:none;}
    QTableWidget {gridline-color:%line;}
    QMenu::item {padding:8px 18px;}
    QToolTip {background:%card;color:%ink;border:1px solid %line;padding:5px;}
    """.replace("%check", (assets / "check.svg").as_posix())
        .replace("%plus", (assets / "plus.svg").as_posix())
        .replace("%minus", (assets / "minus.svg").as_posix())
        .replace("%ink", T["ink"])
        .replace("%bg", T["bg"])
        .replace("%panel", T["panel"])
        .replace("%card", T["card"])
        .replace("%line", T["line"])
        .replace("%muted", T["muted"])
        .replace("%good", T["good"])
        .replace("%accent", T["accent"])
    )
    for b in root.findChildren(QPushButton):
        name = b.property("glyph")
        if name:
            b.setIcon(
                icon(name, "#ffffff" if b.objectName() == "primary" else T["muted"])
            )
    for p in root.findChildren(pg.PlotWidget):
        p.setBackground(T["panel"])
    for c in root.findChildren(Canvas):
        c.lines()
        c.scene().update()


class Trace(QWidget):
    def __init__(self):
        super().__init__()
        self.view = Canvas()
        self.view.setInteractive(False)
        self.view.setAcceptDrops(False)
        self.view.readonly = True
        self.view.picked.connect(self.inspect)
        self.events = []
        self.pos = QSlider(Qt.Horizontal)
        self.pos.valueChanged.connect(self.showevent)
        self.hist = plot("Activation distribution · sampled")
        self.heat = plot("Attention")
        self.signal_choice = combo(
            [
                "Attention",
                "Head entropy",
                "Neurons",
                "Expert routing",
                "Gradient flow",
                "Output bytes",
                "CUDA allocation",
            ]
        )
        self.signal_choice.currentIndexChanged.connect(
            lambda _: self.showevent(self.pos.value())
        )
        self.timing = plot("Layer time · ms")
        self.detail = label("Run a model to capture activations.", "muted")
        self.detail.setWordWrap(True)
        self.status = label("No capture", "muted")
        self.tokens = label("", "muted")
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.advance)
        self.follow = True
        self.livebutton = button("Live", self.live, "radio")
        self.livebutton.setEnabled(False)
        self.control = button("Pause", self.toggle, "pause", "outline")
        self.save = button("Save", self.savefile, "save")
        self.openbutton = button("Open", self.openfile, "folder-open")
        self.prof = QPlainTextEdit()
        self.prof.setReadOnly(True)
        self.prof.hide()
        self.prof.setLineWrapMode(QPlainTextEdit.NoWrap)
        self.prof.setStyleSheet("font-family:monospace;font-size:11px")
        charts = panel(
            self.detail,
            (self.hist, 1),
            (self.heat, 1),
            (self.timing, 1),
            self.tokens,
            pad=15,
            role="surface",
        )
        self.split = split(self.view, charts)
        self.split.setSizes([650, 440])
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addWidget(
            row(
                label("Atlas Trace", "brand"),
                self.status,
                None,
                self.signal_choice,
                self.save,
                self.openbutton,
                pad=12,
                role="bar",
            )
        )
        lay.addWidget(self.split, 1)
        lay.addWidget(self.prof)
        lay.addWidget(
            row(
                button("Replay", self.replay, "rotate-ccw"),
                self.control,
                (self.pos, 1),
                self.livebutton,
                pad=12,
                role="counter",
            )
        )
        self.pos.sliderPressed.connect(self.pause)

    def reset(self, g, rows):
        self.timer.stop()
        self.events = []
        self.pos.setRange(0, 0)
        self.g = g
        self.view.rows = rows
        self.view.active = None
        self.view.load(g, None)
        self.follow = True
        self.livebutton.setEnabled(True)
        self.control.setText("Pause")
        self.control.setIcon(icon("pause", T["muted"]))
        self.prof.hide()
        self.tokens.clear()
        self.detail.clear()
        self.status.setText("Waiting for data")
        for p in (self.hist, self.heat, self.timing):
            p.clear()
        QTimer.singleShot(50, self.view.fit)

    def append(self, events):
        self.events.extend(events)
        if len(self.events) > 2048:
            if not self.follow:
                self.events = self.events[:2048]
                return
            self.events = self.events[-2048:]
        self.pos.setMaximum(len(self.events) - 1)
        if self.follow and not self.timer.isActive():
            self.timer.start(140)
        if self.follow and len(self.events) == len(events):
            self.showevent(0)

    def pause(self):
        self.follow = False
        self.timer.stop()
        self.control.setText("Resume")
        self.control.setIcon(icon("play", T["muted"]))

    def live(self):
        self.timer.stop()
        self.follow = True
        self.control.setText("Pause")
        self.control.setIcon(icon("pause", T["muted"]))
        self.pos.setValue(max(0, len(self.events) - 1))

    def toggle(self):
        if self.follow or self.timer.isActive():
            self.pause()
        else:
            self.timer.start(220)
            self.control.setText("Pause")
            self.control.setIcon(icon("pause", T["muted"]))

    def replay(self):
        if self.events:
            self.pause()
            self.pos.setValue(0)
            self.showevent(0)
            self.toggle()

    def advance(self):
        if self.follow:
            if self.events:
                j = self.pos.value() + 1
                if len(self.events) - j > 30:
                    j = len(self.events) - min(12, len(self.events))
                self.pos.setValue(min(j, len(self.events) - 1))
            return
        if self.pos.value() == len(self.events) - 1:
            self.pause()
        else:
            self.pos.setValue(self.pos.value() + 1)

    def inspect(self, i):
        self.pause()
        matches = [j for j, e in enumerate(self.events) if e["id"] == i]
        if matches:
            self.pos.setValue(min(matches, key=lambda j: abs(j - self.pos.value())))

    def showevent(self, j):
        if not 0 <= j < len(self.events):
            return
        e = self.events[j]
        i = e["id"]
        self.view.active = i
        self.view.pulse(i)
        self.view.lines()
        self.view.scene().update()
        step = [a for a in self.events if a["step"] == e["step"]]
        slow = max(step, key=lambda a: a["ms"])
        grad = f"{e['grad']:.4g}" if "grad" in e else "—"
        self.status.setText(
            ("Live   ·   " if self.follow else "Recorded   ·   ")
            + f"Step {e['step']}    /    Event {j + 1} of {len(self.events)}"
        )
        self.detail.setText(
            f"#{i}  {self.view.blocks[i].n['kind']}   ·   {e['ms']:.3f} ms   ·   Output {e['bytes'] / 1024:.1f} KiB\nMean {e['mean']:.4g}   ·   σ {e['std']:.4g}   ·   ∥∇output∥ {grad}\nSlowest call  #{slow['id']}  {slow['ms']:.3f} ms"
            + (f"    Loss {e['loss']:.4f}" if e.get("loss") != None else "")
        )
        self.hist.clear()
        edges = np.linspace(*e["bounds"], 33)
        self.hist.addItem(
            pg.BarGraphItem(
                x0=edges[:-1],
                x1=edges[1:],
                height=e["hist"],
                brush=T["accent"],
                pen=None,
            )
        )
        self.timing.clear()
        self.timing.addItem(
            pg.BarGraphItem(
                x=list(range(len(step))),
                height=[a["ms"] for a in step],
                width=0.7,
                brushes=[T["good"] if a is e else T["accent"] for a in step],
                pen=None,
            )
        )
        self.heat.clear()
        choice = self.signal_choice.currentText()
        self.heat.invertY(choice == "Attention")
        self.heat.setTitle(
            f"Attention · head {e.get('head', 0)}" if choice == "Attention" else choice
        )
        if choice == "Attention" and "heat" in e:
            im = pg.ImageItem(np.array(e["heat"]), axisOrder="row-major")
            im.setColorMap(pg.colormap.get("viridis"))
            self.heat.addItem(im)
        else:
            field = {
                "Gradient flow": "grad",
                "Output bytes": "bytes",
                "CUDA allocation": "allocated",
            }.get(choice)
            values = (
                [a.get(field, np.nan) for a in step]
                if field
                else e.get(
                    {
                        "Head entropy": "entropy",
                        "Neurons": "neurons",
                        "Expert routing": "routes",
                    }.get(choice),
                    [],
                )
            )
            if len(values) and np.isfinite(values).any():
                self.heat.addItem(
                    pg.BarGraphItem(
                        x=list(range(len(values))),
                        height=values,
                        width=0.8,
                        brush=T["accent"],
                        pen=None,
                    )
                )
                self.heat.setToolTip(
                    "  ".join(f"{n} = {v:.5g}" for n, v in enumerate(values))
                )
            else:
                self.heat.setToolTip("")
                self.heat.addItem(
                    pg.TextItem("Unavailable for this call", color=T["muted"])
                )
        self.heat.enableAutoRange()
        ids = {
            a["step"]: a.get("token")
            for a in self.events[: j + 1]
            if a.get("token") != None
        }
        self.tokens.setText(
            "Generated IDs   " + "  ".join(map(str, list(ids.values())[-10:]))
            if ids
            else ""
        )

    def savefile(self):
        import json

        if not self.events:
            return
        f, _ = QFileDialog.getSaveFileName(
            self, "Save trace", "capture.trace.json", "JSON (*.json)"
        )
        if f:
            Path(f).write_text(
                json.dumps(dict(g=self.g, events=self.events)), encoding="utf8"
            )

    def openfile(self):
        import json
        from graph import analyze

        f, _ = QFileDialog.getOpenFileName(self, "Open trace", "", "JSON (*.json)")
        if not f:
            return
        try:
            a = json.loads(Path(f).read_text(encoding="utf8"))
            info = analyze(a["g"])
            if not isinstance(a["events"], list) or not a["events"]:
                raise ValueError("Empty capture")
            for event in a["events"][-2048:]:
                if (
                    event["id"] not in info["rows"]
                    or len(event["hist"]) != 32
                    or len(event["bounds"]) != 2
                ):
                    raise ValueError("Invalid trace event")
                info["rows"][event["id"]]["shape"] = event["shape"]
            self.reset(a["g"], info["rows"])
            self.livebutton.setEnabled(False)
            self.events = a["events"][-2048:]
            self.pos.setMaximum(len(self.events) - 1)
            self.replay()
        except Exception as e:
            QMessageBox.warning(self, "Invalid capture", str(e))
