from pathlib import Path
import json, os
BASE=Path(__file__).resolve().parent
p=Path(os.environ.get("RECON_CONFIG",str(BASE/"config.json")))
if not p.exists(): p=BASE/"config.example.json"
CONFIG=json.loads(p.read_text(encoding="utf-8"))
ROOT=Path(CONFIG["source_root"])
ENV=Path(CONFIG["environment_root"])
PORT=int(CONFIG.get("port",8765))

# Isolate child processes from the machine-wide Python 3.13 user packages.
os.environ["PYTHONNOUSERSITE"] = "1"
os.environ["PYTHONPATH"] = str(ROOT.parent / "OG-CAD")
