"""Local storage and optional input restrictions shared by the GUI and worker."""

from pathlib import Path
import tempfile
import os


def atomic_save(path, text):
    path = Path(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as file:
        tmp = Path(file.name)
    try:
        with tmp.open("w", encoding="utf-8") as file:
            file.write(text)
            file.flush()
            os.fsync(file.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def check_inputs(graph, weights):
    if os.getenv("ATLAS_RESTRICTED") == "1":
        if any(n["kind"] == "Custom" for n in graph["nodes"]):
            raise PermissionError(
                "Custom Python modules are disabled in restricted mode."
            )
        if weights and Path(weights).suffix.lower() != ".safetensors":
            raise PermissionError("Restricted mode requires SafeTensors weights.")
