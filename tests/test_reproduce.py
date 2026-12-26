"""Clean-checkout checks for the verification package.

    uv run --with numpy --with pytest pytest -q

Each claim script must exit 0 (no row disagrees with the note beyond the documented differences)
and print exactly the committed *_RESULTS.txt. The comparison itself is tested on a planted wrong
value first, so a pass here is not a check that cannot fail.
"""
from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from check import Table  # noqa: E402

CLAIMS = ("formula", "what_moves_rho", "step_cost", "rollouts_distillation", "standins")


def test_a_wrong_value_is_a_mismatch(capsys):
    t = Table("planted")
    t.row("x", "right", "45.6", 45.58, "none", "RAW")
    t.row("x", "wrong in the last printed digit", "45.6", 45.66, "none", "RAW")
    t.row("x", "thousands separator and percent", "5,062", 5061.9, "none", "RAW")
    t.row("x", "unicode minus", "−1.8%", -1.84, "none", "RAW")
    assert [r[5] for r in t.rows] == ["OK", "MISMATCH", "OK", "OK"]
    assert t.finish() == 1
    capsys.readouterr()


def test_a_known_difference_that_reproduces_is_flagged():
    t = Table("planted")
    t.row("x", "marked known but equal", "1.48", 1.48, "none", "RAW", known="stale mark")
    assert t.rows[0][5] == "MISMATCH"


@pytest.mark.parametrize("claim", CLAIMS)
def test_claim_reproduces_and_matches_committed_output(claim):
    script = ROOT / claim / f"{claim}.py"
    run = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, cwd=ROOT)
    assert run.returncode == 0, run.stdout[-3000:] + run.stderr[-3000:]
    assert run.stdout == (ROOT / claim / f"{claim}_RESULTS.txt").read_text()


def test_headline_step_cost_from_raw_logs():
    """The note's Summary item 9, 16M model: 16% and 35% more steps, recomputed from the logs."""
    sys.path.insert(0, str(ROOT / "step_cost"))
    import step_cost as S

    t = Table("headline")
    S.mb06(t)
    got = {r[1]: (r[3], r[4], r[5]) for r in t.rows}
    assert got["late target, 8 x 8: extra steps %"][1:] == ("RAW", "OK")
    assert got["late target, 4 x 16: extra steps %"][1:] == ("RAW", "OK")
    assert round(float(got["late target, 8 x 8: extra steps %"][0])) == 16
    assert round(float(got["late target, 4 x 16: extra steps %"][0])) == 35


def test_paper_pdf_is_the_published_file():
    """md5 of the version 1 PDF as Zenodo records it for record 25130594."""
    assert hashlib.md5((ROOT / "paper" / "note.pdf").read_bytes()).hexdigest() == "4cc7a3db5033b75c230d7b553886deac"
