import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
OUT = Path(os.environ.get("PRIORFLAT_OUT", ROOT / "outputs"))  # new runs: answers, adapters, cut curves

MODELS = yaml.safe_load((ROOT / "configs" / "models.yaml").read_text())
PAPER = yaml.safe_load((ROOT / "configs" / "paper.yaml").read_text())
