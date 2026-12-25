"""Check the numbers printed in the paper against the saved tables.

docs/paper_values.csv lists each printed number with the table, row and column it comes from.
Every number is read again from its table, rounded as printed and compared. Nothing is written.

usage: python code/src/check_paper_values.py [package_root]
"""
import csv
import sys
from pathlib import Path

ROOT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parents[2]


def saved_value(entry):
    """Row numbers are line numbers of the file (the header is row 1); several rows are added up."""
    with (ROOT / entry["table"]).open(encoding="utf-8-sig", newline="") as f:
        lines = list(csv.reader(f))
    column = lines[0].index(entry["column"])
    total = sum(float(lines[int(row) - 1][column]) for row in entry["row"].split("+"))
    return total * 100 if entry["unit"] == "percent" else total


def agrees(printed, value):
    text = printed.replace("\u2212", "-").replace(",", "")
    decimals = len(text.partition(".")[2])
    return abs(value - float(text)) <= 0.5 * 10 ** -decimals + 1e-9


def main():
    with (ROOT / "docs/paper_values.csv").open(encoding="utf-8", newline="") as f:
        entries = list(csv.DictReader(f))
    wrong = [(e, v) for e in entries if not agrees(e["printed"], v := saved_value(e))]
    for entry, value in wrong:
        print(f"{entry['table']}, row {entry['row']}, {entry['column']}: printed {entry['printed']}, saved {value}")
    print(f"{len(entries) - len(wrong)} of {len(entries)} printed values agree with the saved tables")
    return 1 if wrong else 0


if __name__ == "__main__":
    raise SystemExit(main())
