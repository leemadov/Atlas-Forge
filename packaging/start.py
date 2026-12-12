"""Portable Windows GUI entry point. Write errors locally for windowed Python."""

import os, sys, traceback
from pathlib import Path
from datetime import datetime

os.environ["ATLAS_CPU_BUILD"] = "1"
home = Path(os.environ.get("ATLAS_HOME", Path.home() / ".atlas-forge"))
home.mkdir(exist_ok=True, parents=True)
if sys.stderr is None:
    sys.stderr = open(home / "startup.log", "a", encoding="utf-8", buffering=1)
    sys.stdout = sys.stderr

try:
    from forge import application, Forge

    app = application()
    window = Forge()
    window.show()
    sys.exit(app.exec())
except Exception:
    print(datetime.now(), file=sys.stderr)
    traceback.print_exc()
    sys.exit(1)
