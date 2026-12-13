from pathlib import Path
from functools import lru_cache
from PySide6.QtCore import *
from PySide6.QtGui import *
from PySide6.QtWidgets import *
from PySide6.QtSvg import QSvgRenderer
from graph import defaults, number

assets = Path(__file__).parent / "assets"
T = {}


def theme(light):
    T.update(
        dict(
            zip(
                "bg panel card line ink muted dot accent good error".split(),
                (
                    "#f2f4f8",
                    "#ffffff",
                    "#ffffff",
                    "#d8dfe8",
                    "#192231",
                    "#556377",
                    "#d4dae4",
                    "#306de0",
                    "#07825f",
                    "#c14248",
                )
                if light
                else (
                    "#0e1014",
                    "#15171c",
                    "#1c1f26",
                    "#2b2f38",
                    "#eef1f7",
                    "#979faf",
                    "#272b34",
                    "#86afff",
                    "#52d6ac",
                    "#ff797c",
                ),
            )
        )
    )


theme(False)
icons = dict(
    zip(
        defaults,
        "grid-3x3 binary layers network workflow split sigma sigma chart-spline chart-spline chart-spline merge braces".split(),
    )
)
colors = dict(
    zip(
        defaults,
        [
            "#62ceba",
            "#77aaff",
            "#a793ff",
            "#80adff",
            "#ac94fa",
            "#d698e4",
            "#f2bb75",
            "#f2bb75",
            "#66c8cc",
            "#66c8cc",
            "#66c8cc",
            "#f69392",
            "#92a9cb",
        ],
    )
)


icons.update(
    {
        "ModGPT": "layers",
        "Position": "grid-3x3",
        "Local attention": "network",
        "State space": "workflow",
    }
)
colors.update(
    {
        "ModGPT": "#a793ff",
        "Position": "#62ceba",
        "Local attention": "#75bbef",
        "State space": "#82d6ad",
    }
)


@lru_cache(None)
def icon(name, color):
    svg = QSvgRenderer(
        (assets / (name + ".svg")).read_bytes().replace(b"currentColor", color.encode())
    )
    pix = QPixmap(64, 64)
    pix.fill(Qt.transparent)
    p = QPainter(pix)
    svg.render(p)
    p.end()
    return QIcon(pix)


def font(size, bold=False):
    f = QFont("Inter")
    f.setPixelSize(size)
    f.setWeight(QFont.DemiBold if bold else QFont.Normal)
    return f


class Library(QListWidget):
    def __init__(self):
        super().__init__()
        self.setDragEnabled(True)
        self.setIconSize(QSize(17, 17))
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        for group, items in [
            (
                "CORE",
                [
                    "Embedding",
                    "Position",
                    "Linear",
                    "Transformer",
                    "ModGPT",
                    "Attention",
                    "Feed forward",
                    "MoE",
                ],
            ),
            ("NORMALIZATION", ["LayerNorm", "RMSNorm"]),
            ("ACTIVATION", ["GELU", "ReLU", "SiLU"]),
            ("RESEARCH", ["State space", "Local attention"]),
            ("STRUCTURE", ["Residual", "Custom"]),
        ]:
            header = QListWidgetItem(group, self)
            header.setFlags(Qt.NoItemFlags)
            header.setFont(font(10, True))
            header.setForeground(QColor(T["muted"]))
            for k in items:
                item = QListWidgetItem(icon(icons[k], colors[k]), k, self)
                item.setToolTip("Drag onto the canvas or double-click to insert")

    def startDrag(self, actions):
        if not self.currentItem():
            return
        d = QDrag(self)
        mime = QMimeData()
        mime.setText(self.currentItem().text())
        d.setMimeData(mime)
        d.setPixmap(self.currentItem().icon().pixmap(28, 28))
        d.exec(Qt.CopyAction)

    def search(self, q):
        for i in range(self.count()):
            it = self.item(i)
            it.setHidden(q.lower() not in it.text().lower())


class Block(QGraphicsItem):
    def __init__(self, n, view):
        super().__init__()
        self.n = n
        self.view = view
        self.setPos(n["x"], n["y"])
        self.setFlags(
            self.GraphicsItemFlag.ItemIsMovable
            | self.GraphicsItemFlag.ItemIsSelectable
            | self.GraphicsItemFlag.ItemSendsGeometryChanges
        )
        self.setCursor(Qt.OpenHandCursor)
        self.setZValue(1)
        self.setToolTip(
            "Drag from bottom port to top port to connect. Right-click to disconnect or remove."
        )

    def boundingRect(self):
        return QRectF(-12, -12, 324, 94)

    def itemChange(self, change, val):
        if change == self.GraphicsItemChange.ItemPositionHasChanged:
            self.view.lines()
        return super().itemChange(change, val)

    def paint(self, p, option, widget):
        n = self.n
        k = n["kind"]
        i = n["id"]
        c = n["config"]
        selected = self.isSelected()
        active = self.view.active == i
        clr = colors[k]
        border = (
            T["error"]
            if self.view.error.startswith(f"#{i} ")
            else T["good"]
            if active
            else T["accent"]
            if selected
            else T["line"]
        )
        p.setPen(QPen(QColor(border), 1.8 if active or selected else 1.4))
        p.setBrush(QColor(T["card"]))
        p.drawRoundedRect(QRectF(0, 0, 300, 70), 9, 9)
        p.setPen(Qt.NoPen)
        shade = QColor(clr)
        shade.setAlpha(28)
        p.setBrush(shade)
        p.drawRoundedRect(QRectF(14, 15, 40, 40), 8, 8)
        icon(icons[k], clr).paint(p, QRect(23, 24, 22, 22))
        p.setFont(font(14, True))
        p.setPen(QColor(T["ink"]))
        label = k
        if k == "Attention":
            label = {1: "Multi-query", c["heads"]: "Multi-head"}.get(
                c["kv"], "Grouped-query"
            ) + " attention"
        if n["repeat"] > 1:
            label += f" ×{n['repeat']}"
        p.drawText(66, 29, label)
        row = self.view.rows.get(i, {})
        p.setFont(font(12))
        p.setPen(QColor(T["muted"]))
        info = " × ".join(map(str, row.get("shape", [])))
        if k == "Attention":
            info = f"{c['heads']} heads   ·   " + info
        elif k == "Embedding":
            info = f"{c['vocab']} tokens   ·   " + info
        elif row.get("params"):
            info += f"   ·   {number(row['params']).strip() if row['params'] >= 1000 else row['params']} params"
        p.drawText(66, 50, info)
        p.setFont(font(11, True))
        p.drawText(QRect(248, 12, 37, 23), Qt.AlignRight | Qt.AlignVCenter, f"{i:02}")
        p.setBrush(QColor(T["card"]))
        p.setPen(QPen(QColor(border if selected or active else T["muted"]), 2))
        for x, y in [(150, 0), (150, 70)] + ([(0, 35)] if k == "Residual" else []):
            p.drawEllipse(QPointF(x, y), 4, 4)


class Canvas(QGraphicsView):
    picked = Signal(int)
    changed = Signal(str, object)

    def __init__(self):
        super().__init__()
        self.setScene(QGraphicsScene(self))
        self.setSceneRect(-5000, -5000, 10000, 10000)
        self.setRenderHint(QPainter.Antialiasing)
        self.setDragMode(self.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(self.ViewportAnchor.AnchorUnderMouse)
        self.setAcceptDrops(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.blocks = {}
        self.edges = []
        self.active = None
        self.wire = None
        self.readonly = False
        self.animation = QVariantAnimation(self)
        self.animation.setDuration(190)
        self.animation.setStartValue(0.0)
        self.animation.setEndValue(1.0)
        self.animation.valueChanged.connect(self.animate)
        self.dots = []
        self.rows = {}
        self.error = ""

    def pulse(self, i):
        self.animation.stop()
        for dot, path in self.dots:
            self.scene().removeItem(dot)
        self.dots = []
        for edge in self.edges:
            path = edge.path()
            if (
                self.blocks[i]
                .boundingRect()
                .contains(path.currentPosition() - self.blocks[i].pos())
            ):
                dot = self.scene().addEllipse(
                    -4, -4, 8, 8, QPen(Qt.NoPen), QColor(T["good"])
                )
                dot.setPos(path.pointAtPercent(0))
                dot.setZValue(3)
                self.dots.append((dot, path))
        self.animation.start()

    def animate(self, t):
        for dot, path in self.dots:
            dot.setPos(path.pointAtPercent(t))
            dot.setOpacity(1 - t * t)

    def drawBackground(self, p, r):
        p.fillRect(r, QColor(T["bg"]))
        p.setPen(QPen(QColor(T["dot"]), 1.8, Qt.SolidLine, Qt.RoundCap))
        spacing = 20 if self.transform().m11() > 0.45 else 60
        p.drawPoints(
            [
                QPointF(x, y)
                for x in range(
                    int(r.left()) // spacing * spacing, int(r.right()) + 1, spacing
                )
                for y in range(
                    int(r.top()) // spacing * spacing, int(r.bottom()) + 1, spacing
                )
            ]
        )

    def load(self, g, selected):
        self.animation.stop()
        self.dots = []
        self.scene().clear()
        self.edges = []
        self.blocks = {}
        self.wire = None
        for n in g["nodes"]:
            block = Block(n, self)
            self.blocks[n["id"]] = block
            self.scene().addItem(block)
            block.setSelected(n["id"] == selected)
        self.lines()

    def lines(self):
        for edge in self.edges:
            self.scene().removeItem(edge)
        self.edges = []
        for i, block in self.blocks.items():
            for j, src in enumerate(block.n["inputs"]):
                if src not in self.blocks:
                    continue
                a = self.blocks[src].pos() + QPointF(150, 70)
                b = block.pos() + QPointF(150, 0)
                path = QPainterPath(a)
                if j:
                    b += QPointF(-150, 35)
                    x = min(a.x() - 200, b.x() - 40)
                    path.cubicTo(
                        a + QPointF(0, 28),
                        QPointF(x, a.y() - 12),
                        QPointF(x, a.y() + 34),
                    )
                    path.lineTo(x, b.y() - 22)
                    path.quadTo(x, b.y(), x + 22, b.y())
                    path.lineTo(b)
                else:
                    dy = max(15, (b.y() - a.y()) / 2)
                    path.cubicTo(a + QPointF(0, dy), b - QPointF(0, dy), b)
                pen = QPen(
                    QColor(
                        T["good"]
                        if i == self.active
                        else T["accent"]
                        if j
                        else T["muted"]
                    ),
                    1.6,
                )
                if j:
                    pen.setStyle(Qt.DashLine)
                self.edges.append(self.scene().addPath(path, pen))

    def fit(self):
        if not self.blocks:
            return
        self.resetTransform()
        r = self.scene().itemsBoundingRect().adjusted(-32, -22, 32, 22)
        z = min(
            1.2,
            self.viewport().width() / r.width(),
            self.viewport().height() / r.height(),
        )
        self.scale(z, z)
        self.centerOn(r.center())

    def zoom(self, z):
        if 0.12 < self.transform().m11() * z < 3:
            self.scale(z, z)

    def wheelEvent(self, e):
        self.zoom(1.12 if e.angleDelta().y() > 0 else 1 / 1.12)

    def dragEnterEvent(self, e):
        if e.mimeData().text() in defaults:
            e.acceptProposedAction()

    def dragMoveEvent(self, e):
        e.acceptProposedAction()

    def dropEvent(self, e):
        if e.mimeData().text() in defaults:
            self.changed.emit(
                "add",
                (
                    e.mimeData().text(),
                    self.mapToScene(e.position().toPoint()) - QPointF(150, 35),
                ),
            )
            e.acceptProposedAction()

    def mousePressEvent(self, e):
        pos = e.position().toPoint()
        block = self.itemAt(pos)
        if isinstance(block, Block):
            i = block.n["id"]
            p = self.mapToScene(pos) - block.pos()
            self.picked.emit(i)
            if self.readonly:
                return
            if e.button() == Qt.RightButton:
                menu = QMenu(self)
                for label, action in [
                    ("Disconnect inputs", "disconnect"),
                    ("Delete layer", "remove"),
                ]:
                    menu.addAction(label, lambda a=action: self.changed.emit(a, i))
                menu.popup(e.globalPosition().toPoint())
                self.menu = menu
                return
            if (p - QPointF(150, 70)).manhattanLength() < 16:
                self.wire = (
                    i,
                    block.pos() + QPointF(150, 70),
                    self.scene().addLine(QLineF(), QPen(QColor(T["accent"]), 2)),
                )
                return
        super().mousePressEvent(e)

    def mouseMoveEvent(self, e):
        if self.readonly:
            return super().mouseMoveEvent(e)
        if self.wire:
            self.wire[2].setLine(
                QLineF(self.wire[1], self.mapToScene(e.position().toPoint()))
            )
            return
        super().mouseMoveEvent(e)

    def mouseReleaseEvent(self, e):
        if self.wire:
            i, _, edge = self.wire
            self.scene().removeItem(edge)
            self.wire = None
            target = self.itemAt(e.position().toPoint())
            if isinstance(target, Block) and target.n["id"] != i:
                self.changed.emit("link", (i, target.n["id"]))
            return
        super().mouseReleaseEvent(e)
        moves = {
            i: (b.x(), b.y())
            for i, b in self.blocks.items()
            if (b.x(), b.y()) != (b.n["x"], b.n["y"])
        }
        if moves:
            self.changed.emit("move", moves)
