"""Pytest functional tests for sdf_sorter.py."""

import subprocess
import sys
from pathlib import Path

import pytest
from rdkit import Chem

from conftest import SORTER_SCRIPT

FIXTURE_DIR = Path(__file__).parent / "fixtures" / "sorter"


def _load_fixture_cases():
    cases = []
    for case_dir in sorted(FIXTURE_DIR.iterdir()):
        if not case_dir.is_dir():
            continue
        args = case_dir / "args.txt"
        cases.append(pytest.param(case_dir, args.read_text().split(), id=case_dir.name))
    return cases


@pytest.mark.parametrize("case_dir,args", _load_fixture_cases())
def test_sorter_fixture(case_dir, args, tmp_path):
    outfile = tmp_path / "out.sdf"
    result = subprocess.run(
        [sys.executable, str(SORTER_SCRIPT),
         "-in", str(case_dir / "input.sdf"),
         "-out", str(outfile), *args],
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr

    actual   = [m.GetProp("_Name") for m in Chem.SDMolSupplier(str(outfile)) if m]
    expected = [m.GetProp("_Name") for m in Chem.SDMolSupplier(str(case_dir / "expected.sdf")) if m]
    assert actual == expected


def names(mols):
    return [m.GetProp("_Name") for m in mols]

def tag(mol, t):
    return mol.GetProp(t) if mol.HasProp(t) else None


# ── string sort ───────────────────────────────────────────────────────────────

def test_sort_string_ascending(sort):
    _, mols = sort([
        ("cherry", "CCC", {"label": "cherry"}),
        ("apple",  "C",   {"label": "apple"}),
        ("banana", "CC",  {"label": "banana"}),
    ], "-sortTag", "label")
    assert [tag(m, "label") for m in mols] == ["apple", "banana", "cherry"]


def test_sort_string_descending(sort):
    _, mols = sort([
        ("cherry", "CCC", {"label": "cherry"}),
        ("apple",  "C",   {"label": "apple"}),
        ("banana", "CC",  {"label": "banana"}),
    ], "-desc", "-sortTag", "label")
    assert [tag(m, "label") for m in mols] == ["cherry", "banana", "apple"]


# ── numeric sort ──────────────────────────────────────────────────────────────

def test_sort_numeric_ascending(sort):
    _, mols = sort([
        ("m1", "C",   {"score": "10"}),
        ("m2", "CC",  {"score": "2"}),
        ("m3", "CCC", {"score": "1"}),
    ], "-numeric", "-sortTag", "score")
    assert [tag(m, "score") for m in mols] == ["1", "2", "10"]


def test_sort_numeric_descending(sort):
    _, mols = sort([
        ("m1", "C",   {"score": "10"}),
        ("m2", "CC",  {"score": "2"}),
        ("m3", "CCC", {"score": "1"}),
    ], "-numeric", "-desc", "-sortTag", "score")
    assert [tag(m, "score") for m in mols] == ["10", "2", "1"]


def test_numeric_vs_string_sort_differ(sort):
    """'10' sorts before '2' numerically but after '2' lexicographically."""
    input_mols = [
        ("m1", "C",   {"score": "10"}),
        ("m2", "CC",  {"score": "2"}),
        ("m3", "CCC", {"score": "1"}),
    ]
    _, string_mols = sort(input_mols, "-sortTag", "score")
    _, numeric_mols = sort(input_mols, "-numeric", "-sortTag", "score")

    assert [tag(m, "score") for m in string_mols]  == ["1", "10", "2"]
    assert [tag(m, "score") for m in numeric_mols] == ["1", "2", "10"]


def test_sort_numeric_with_floats(sort):
    """Float values sort by magnitude, not lexicographically."""
    _, mols = sort([
        ("m1", "C",   {"score": "2.5"}),
        ("m2", "CC",  {"score": "10.0"}),
        ("m3", "CCC", {"score": "0.5"}),
    ], "-numeric", "-sortTag", "score")
    assert [tag(m, "score") for m in mols] == ["0.5", "2.5", "10.0"]


# ── sort by title ─────────────────────────────────────────────────────────────

def test_sort_by_title(sort):
    """'title' is a special alias for the molecule name (_Name)."""
    _, mols = sort([
        ("cherry", "CCC", {}),
        ("apple",  "C",   {}),
        ("banana", "CC",  {}),
    ], "-sortTag", "title")
    assert names(mols) == ["apple", "banana", "cherry"]


# ── multi-key sort ────────────────────────────────────────────────────────────

def test_multi_key_sort_primary_then_secondary(sort):
    """Primary key is used first; secondary resolves ties."""
    _, mols = sort([
        ("m1", "C",    {"group": "B", "score": "3"}),
        ("m2", "CC",   {"group": "A", "score": "2"}),
        ("m3", "CCC",  {"group": "A", "score": "1"}),
        ("m4", "CCCC", {"group": "B", "score": "1"}),
    ], "-sortTag", "group", "-numeric", "-sortTag", "score")
    # group A before B (string asc); within A: score 1 before 2 (numeric asc)
    assert names(mols) == ["m3", "m2", "m4", "m1"]


def test_multi_key_sort_mixed_directions(sort):
    """Different modes per key: first numeric desc, second string asc."""
    _, mols = sort([
        ("m1", "C",    {"score": "10", "name": "b"}),
        ("m2", "CC",   {"score": "10", "name": "a"}),
        ("m3", "CCC",  {"score": "1",  "name": "c"}),
    ], "-numeric", "-desc", "-sortTag", "score",
       "-string", "-asc", "-sortTag", "name")
    # score desc: m1 & m2 (10) before m3 (1); within score=10: name asc → m2 then m1
    assert names(mols) == ["m2", "m1", "m3"]


# ── missing / empty tag values ────────────────────────────────────────────────

def test_numeric_missing_sorts_last_ascending(sort):
    """Empty/absent tag sorts after all real values in numeric ascending sort."""
    _, mols = sort([
        ("missing", "C",   {}),
        ("high",    "CC",  {"score": "9"}),
        ("low",     "CCC", {"score": "1"}),
    ], "-numeric", "-sortTag", "score")
    assert names(mols) == ["low", "high", "missing"]


def test_numeric_missing_sorts_last_descending(sort):
    """Empty/absent tag still sorts last even in descending numeric sort."""
    _, mols = sort([
        ("missing", "C",   {}),
        ("high",    "CC",  {"score": "9"}),
        ("low",     "CCC", {"score": "1"}),
    ], "-numeric", "-desc", "-sortTag", "score")
    assert names(mols) == ["high", "low", "missing"]


def test_string_missing_treated_as_empty_string(sort):
    """Missing tag is treated as '' in string sort — sorts before any real value."""
    _, mols = sort([
        ("b",       "CC",  {"label": "b"}),
        ("missing", "C",   {}),
        ("a",       "CCC", {"label": "a"}),
    ], "-sortTag", "label")
    assert names(mols) == ["missing", "a", "b"]


# ── flag ordering ─────────────────────────────────────────────────────────────

def test_flags_apply_only_to_subsequent_sorttag(sort):
    """-numeric/-desc set before a -sortTag only affect that tag, not later ones."""
    _, mols = sort([
        ("m1", "C",   {"score": "1",  "label": "b"}),
        ("m2", "CC",  {"score": "10", "label": "a"}),
        ("m3", "CCC", {"score": "10", "label": "c"}),
    ], "-numeric", "-desc", "-sortTag", "score",
       "-string", "-asc",  "-sortTag", "label")
    # score desc: m2&m3 (10) before m1 (1); within score=10 ties: label asc → m2 then m3
    assert names(mols) == ["m2", "m3", "m1"]


# ── -maxOut ───────────────────────────────────────────────────────────────────

def test_maxout_limits_output_count(sort):
    _, mols = sort([
        ("m1", "C",    {"score": "1"}),
        ("m2", "CC",   {"score": "2"}),
        ("m3", "CCC",  {"score": "3"}),
        ("m4", "CCCC", {"score": "4"}),
    ], "-numeric", "-sortTag", "score", "-maxOut", "2")
    assert len(mols) == 2
    assert names(mols) == ["m1", "m2"]


def test_maxout_larger_than_input_writes_all(sort):
    """maxOut larger than the record count should not error or truncate."""
    _, mols = sort([
        ("m1", "C",  {"score": "1"}),
        ("m2", "CC", {"score": "2"}),
    ], "-numeric", "-sortTag", "score", "-maxOut", "100")
    assert len(mols) == 2


def test_maxout_one_writes_top_record(sort):
    _, mols = sort([
        ("m1", "C",   {"score": "3"}),
        ("m2", "CC",  {"score": "1"}),
        ("m3", "CCC", {"score": "2"}),
    ], "-numeric", "-sortTag", "score", "-maxOut", "1")
    assert len(mols) == 1
    assert tag(mols[0], "score") == "1"


# ── -limitRepeats ─────────────────────────────────────────────────────────────

def test_limit_repeats_caps_consecutive_records(sort):
    """At most N consecutive records sharing the same tag value are written."""
    _, mols = sort([
        ("m1", "C",    {"group": "A"}),
        ("m2", "CC",   {"group": "A"}),
        ("m3", "CCC",  {"group": "A"}),   # 3rd consecutive A → skipped
        ("m4", "CCCC", {"group": "B"}),
    ], "-sortTag", "group", "-limitRepeats", "group=2")
    assert names(mols) == ["m1", "m2", "m4"]


def test_limit_repeats_resets_counter_on_new_value(sort):
    """When the tag value changes, the consecutive counter resets."""
    _, mols = sort([
        ("m1", "C",      {"score": "1", "group": "A"}),
        ("m2", "CC",     {"score": "2", "group": "A"}),   # 2nd A → skipped (limit=1)
        ("m4", "CCCC",   {"score": "3", "group": "B"}),
        ("m5", "CCCCC",  {"score": "4", "group": "A"}),   # A again after B → counter resets
        ("m6", "CCCCCC", {"score": "5", "group": "A"}),   # 2nd A after reset → skipped
    ], "-numeric", "-sortTag", "score", "-limitRepeats", "group=1")
    assert names(mols) == ["m1", "m4", "m5"]


def test_limit_repeats_and_maxout_combined(sort):
    """Both -limitRepeats and -maxOut apply; whichever triggers first wins."""
    _, mols = sort([
        ("m1", "C",      {"score": "1", "group": "A"}),
        ("m2", "CC",     {"score": "2", "group": "A"}),
        ("m3", "CCC",    {"score": "3", "group": "A"}),   # 3rd A → skipped by limitRepeats
        ("m4", "CCCC",   {"score": "4", "group": "B"}),
        ("m5", "CCCCC",  {"score": "5", "group": "B"}),
    ], "-numeric", "-sortTag", "score",
       "-limitRepeats", "group=2", "-maxOut", "3")
    # After limitRepeats: m1, m2, m4, m5  →  maxOut 3 cuts to m1, m2, m4
    assert names(mols) == ["m1", "m2", "m4"]


# ── error handling ────────────────────────────────────────────────────────────

def test_missing_sorttag_exits_nonzero(sort):
    result, _ = sort([("m", "C", {})])   # no -sortTag
    assert result.returncode != 0


def test_missing_all_required_args_exits_nonzero():
    result = subprocess.run(
        [sys.executable, str(SORTER_SCRIPT)],
        capture_output=True, text=True,
    )
    assert result.returncode != 0


def test_bad_limitrepeats_no_equals_exits_nonzero(sort):
    result, _ = sort([("m", "C", {})],
                     "-sortTag", "group", "-limitRepeats", "grouponly")
    assert result.returncode != 0


def test_bad_limitrepeats_non_numeric_count_exits_nonzero(sort):
    result, _ = sort([("m", "C", {})],
                     "-sortTag", "group", "-limitRepeats", "group=abc")
    assert result.returncode != 0


# ── stability, correctness, preservation ──────────────────────────────────────

def test_stable_sort_preserves_input_order_on_ties(sort):
    """Ties in sort key must preserve the original input order (stable sort)."""
    _, mols = sort([
        ("first",  "C",   {"group": "A"}),
        ("second", "CC",  {"group": "A"}),
        ("third",  "CCC", {"group": "A"}),
    ], "-sortTag", "group")
    assert names(mols) == ["first", "second", "third"]


def test_sd_tags_preserved_after_sort(sort):
    """All SD data tags must be intact after sorting."""
    _, mols = sort([
        ("mol", "C", {"score": "3.14", "series": "A", "notes": "hello"}),
    ], "-numeric", "-sortTag", "score")
    m = mols[0]
    assert tag(m, "score")  == "3.14"
    assert tag(m, "series") == "A"
    assert tag(m, "notes")  == "hello"


def test_single_molecule_passes_through(sort):
    result, mols = sort([("only", "CCO", {"score": "42"})],
                        "-numeric", "-sortTag", "score")
    assert result.returncode == 0, result.stderr
    assert len(mols) == 1
    assert mols[0].GetProp("_Name") == "only"


def test_already_sorted_input_unchanged(sort):
    _, mols = sort([
        ("first",  "C",   {"score": "1"}),
        ("second", "CC",  {"score": "2"}),
        ("third",  "CCC", {"score": "3"}),
    ], "-numeric", "-sortTag", "score")
    assert names(mols) == ["first", "second", "third"]
