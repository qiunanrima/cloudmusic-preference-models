"""Export all retrained methods on one library and one held-out comparison."""
from pathlib import Path
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score

from msclap_audio import PREPROCESS_ID

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "outputs"
STAMP = "20261030_128k_liked_files_v1"
DIRS = {name: ROOT / "models_archive" / name / STAMP for name in (
    "knn_preference", "replay_net", "random_forest_replay", "diffusion_preference",
    "conditional_diffusion", "diffusion_background", "ar_preference")}


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def readrows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def writecsv(path, records):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
