""" Problem 2: Code shared by all scripts."""

import os
import sys

from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
import pandas as pd

# The five labels
LABELS = ["background", "objective", "methods", "results", "conclusions"]
COLORS = dict(zip(LABELS, ["tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple"]))
SEED = 42

FOLDER = Path(__file__).resolve().parent
DATA = FOLDER.parent / "data"
FIGURES = FOLDER.parent / "figures"
RESULTS = FOLDER.parent / "results"
for folder in [FIGURES, RESULTS]:
    folder.mkdir(exist_ok = True)

pd.set_option("display.width", 120)
pd.set_option("display.max_columns", 20)
pd.set_option("display.max_colwidth", 90)

def load_split(split):
    """ Load data as a table with one row per sentence. """
    if split not in ["train", "validation"]:
        raise ValueError("Only train and validation may be used before question 3.2.")
    file = DATA / "pubmed-rct20k" / {"train": "train.jsonl", "validation": "dev.jsonl"}[split]
    if not file.exists():
        raise FileNotFoundError(f"File {file} does not exists")

    # One JSON object per line, keep IDs and text as is
    df = pd.read_json(file, lines = True, dtype = {"abstract_id": str, "text": str, "label": str}, convert_dates = False)

    # Keep the sentences of each abstract together in the right order
    return df.sort_values(["abstract_id", "sentence_id"], kind = "stable").reset_index(drop = True)

def save_figure(name):
    """ Save current figure in folder /figures. """
    plt.tight_layout()
    plt.savefig(FIGURES / f"{name}.png", dpi = 200)
    plt.close()

    print(f"[figure saved: figures/{name}.png]")

class _Tee:
    """ Write everything that is printed both to the terminal and to a file. """
    def __init__(self, path):
        self.terminal = sys.stdout
        self.file = open(path, "w", encoding = "utf-8")

    def write(self, message):
        self.terminal.write(message)
        self.file.write(message)

    def flush(self):
        self.terminal.flush()
        self.file.flush()

def start_log(name):
    """ Save everything printed from now on in results/<name>_output.txt. """
    sys.stdout = _Tee(RESULTS / f"{name}_output.txt")

def heading(text):
    print(f"\n{"=" * 80}\n{text}\n{"=" * 80}")