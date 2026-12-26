"""Shared table for the claim scripts: one row per number the note prints.

Each row compares the value as the note prints it with a value recomputed from the committed run
outputs. A row is OK when the recomputed value rounds to the printed value at the printed
precision. Levels:

    RAW       recomputed from per-run or per-cluster data (logs, per-seed results, .npz tables)
    SUMMARY   read from, or computed from, an aggregate the original scorer wrote
    NOT-HERE  cannot be recomputed from what is committed; the row says what is missing

A row that does not reproduce is MISMATCH and makes the script exit 1. A row marked DIFFERS is a
mismatch that was found while this package was built and is written up in the README under "Where
the note and the outputs disagree"; it is printed on every run and does not fail the script.
"""
from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EXP = ROOT / "experiments"
T2 = 4.303  # Student t, 97.5%, 2 degrees of freedom (three seeds)


def exp_dir(mb_id: str) -> Path:
    """The folder of one experiment, e.g. exp_dir("MB-06")."""
    (d,) = [p for p in EXP.iterdir() if re.search(rf"-{re.escape(mb_id)}-", p.name)]
    return d


def load(path: Path):
    return json.loads(Path(path).read_text())


def rel(path: Path) -> str:
    return str(Path(path).resolve().relative_to(ROOT))


def mean_ci(xs, t=None):
    """Mean and a Student-t 95% interval over seeds."""
    n = len(xs)
    m = sum(xs) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1))
    tq = t if t is not None else {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571}[n]
    h = tq * sd / math.sqrt(n)
    return m, (m - h, m + h)


def _parse(printed: str):
    """'5,062' -> (5062.0, 0); '16%' -> (16.0, 0); '0.055' -> (0.055, 3); '−0.4' -> (-0.4, 1)."""
    s = printed.replace(",", "").replace("%", "").replace("−", "-").replace("×", "").strip()
    s = re.sub(r"[^0-9.eE+-]", "", s)
    dec = len(s.split(".")[1]) if "." in s else 0
    return float(s), dec


class Table:
    def __init__(self, title: str):
        self.title = title
        self.rows = []

    def row(self, where: str, what: str, printed: str, value, source, level: str, note: str = "", known: str = ""):
        """`value` is in the units the note prints (a percentage as 16.0, not 0.16)."""
        src = rel(source) if isinstance(source, Path) else str(source)
        if level == "NOT-HERE" or value is None:
            self.rows.append((where, what, printed, "", "NOT-HERE", "", src, note))
            return
        target, dec = _parse(printed)
        ok = abs(float(value) - target) <= 0.5 * 10 ** (-dec) + 1e-9
        shown = f"{float(value):.{dec + 2}f}"
        status = "OK" if ok else ("DIFFERS" if known else "MISMATCH")
        if known and ok:
            status, note = "MISMATCH", "marked as a known difference but it reproduces: remove the mark"
        elif known:
            note = known
        self.rows.append((where, what, printed, shown, level, status, src, note))

    def rng(self, where, what, printed_lo, printed_hi, lo, hi, source, level, note=""):
        """A printed range a–b: both ends are checked."""
        self.row(where, what + " (low end)", printed_lo, lo, source, level, note)
        self.row(where, what + " (high end)", printed_hi, hi, source, level, note)

    def info(self, where: str, what: str, text: str, source="", note: str = ""):
        """A line that is reported and not compared."""
        src = rel(source) if isinstance(source, Path) else str(source)
        self.rows.append((where, what, "", "", "INFO", "", src, text + (" | " + note if note else "")))

    def finish(self) -> int:
        print(self.title)
        print("=" * len(self.title))
        head = ("where", "what", "note prints", "recomputed", "level", "", "source")
        body = [r[:7] for r in self.rows]
        w = [max(len(str(x[i])) for x in [head] + body) for i in range(7)]
        w[1] = min(w[1], 62)
        line = lambda r: "  ".join(str(c)[: w[i]].ljust(w[i]) for i, c in enumerate(r)).rstrip()
        print(line(head))
        print("  ".join("-" * x for x in w))
        for r in self.rows:
            print(line(r[:7]))
            if r[7]:
                print(" " * (w[0] + 2) + "^ " + r[7])
        counts = {}
        for r in self.rows:
            counts[r[4]] = counts.get(r[4], 0) + 1
        bad = [r for r in self.rows if r[5] == "MISMATCH"]
        print()
        print("rows: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())) + f"; MISMATCH {len(bad)}")
        diff = [r for r in self.rows if r[5] == "DIFFERS"]
        print(f"DIFFERS (documented in the README) {len(diff)}")
        for r in diff + bad:
            print(f"  {r[5]}  {r[0]}  {r[1]}: note prints {r[2]}, recomputed {r[3]}")
        return 1 if bad else 0


def main(build):
    """Run a claim script: `build` fills and returns a Table."""
    sys.exit(build().finish())
