"""Shared paths and CSV helpers. All outputs are relative to the project."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SEED = 42
DATA = ROOT / 'data'
OUTPUT = ROOT / 'outputs'
PLOTS = ROOT / 'plots'
REPORTS = ROOT / 'reports'
for folder in (DATA, OUTPUT, PLOTS, REPORTS):
    folder.mkdir(parents=True, exist_ok=True)


def write_csv(path, header, rows):
    with path.open('w', newline='', encoding='utf-8') as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def write_text(path, value):
    path.write_text(value.strip() + '\n', encoding='utf-8')
