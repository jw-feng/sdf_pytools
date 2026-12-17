"""Pytest functional tests for sdf2tab.py."""

import csv
import io
import subprocess
import sys
from pathlib import Path

import pytest
from rdkit import Chem

from conftest import SDF2TAB_SCRIPT, _write_sdf


def _run_sdf2tab(tmp_path, input_mols, *args, out_to_file=False):
    """Write input mols to SDF, run sdf2tab.py, return (result, csv_text)."""
    infile  = tmp_path / "in.sdf"
    outfile = tmp_path / "out.csv"
    _write_sdf(infile, input_mols)
    cmd = [sys.executable, str(SDF2TAB_SCRIPT), "-in", str(infile), *args]
    if out_to_file:
        cmd += ["-out", str(outfile)]
    result = subprocess.run(cmd, capture_output=True, text=True)
    csv_text = outfile.read_text() if out_to_file and outfile.exists() else result.stdout
    return result, csv_text


def parse_csv(text, sep=","):
    return list(csv.reader(io.StringIO(text), delimiter=sep))


# ── default behaviour ─────────────────────────────────────────────────────────

def test_default_output_contains_header(tmp_path):
    """By default a header row listing tag names is produced."""
    _, text = _run_sdf2tab(tmp_path, [
        ("mol1", "C", {"score": "1.0"}),
    ])
    rows = parse_csv(text)
    assert len(rows) >= 2
    assert "score" in rows[0]


def test_default_output_contains_data_row(tmp_path):
    """Data rows follow the header."""
    _, text = _run_sdf2tab(tmp_path, [
        ("mol1", "C", {"score": "1.0"}),
    ])
    rows = parse_csv(text)
    data_rows = rows[1:]
    assert any("1.0" in row for row in data_rows)


def test_multiple_records_produce_multiple_rows(tmp_path):
    """Each molecule produces one data row."""
    _, text = _run_sdf2tab(tmp_path, [
        ("m1", "C",  {"score": "1"}),
        ("m2", "CC", {"score": "2"}),
    ])
    rows = parse_csv(text)
    assert len(rows) == 3   # 1 header + 2 data


# ── -tags ─────────────────────────────────────────────────────────────────────

def test_tags_selects_specific_columns(tmp_path):
    """Only the requested tags appear in output."""
    _, text = _run_sdf2tab(tmp_path, [
        ("mol1", "C", {"score": "5", "series": "A", "other": "X"}),
    ], "-tags", "score|series")
    rows = parse_csv(text)
    assert rows[0] == ["score", "series"]
    assert "other" not in rows[0]


def test_tags_order_is_preserved(tmp_path):
    """Column order matches the -tags pipe-separated order."""
    _, text = _run_sdf2tab(tmp_path, [
        ("mol1", "C", {"a": "1", "b": "2", "c": "3"}),
    ], "-tags", "c|a|b")
    rows = parse_csv(text)
    assert rows[0] == ["c", "a", "b"]


def test_tags_smiles_special_keyword(tmp_path):
    """SMILES is a special keyword that outputs canonical SMILES."""
    _, text = _run_sdf2tab(tmp_path, [
        ("mol1", "CCO", {}),
    ], "-tags", "SMILES")
    rows = parse_csv(text)
    assert rows[0] == ["SMILES"]
    smi = rows[1][0]
    assert Chem.MolFromSmiles(smi) is not None


def test_tags_title_special_keyword(tmp_path):
    """TITLE is a special keyword that outputs the molecule name."""
    _, text = _run_sdf2tab(tmp_path, [
        ("mymol", "C", {}),
    ], "-tags", "TITLE")
    rows = parse_csv(text)
    assert rows[1][0] == "mymol"


# ── -insertSmiles / -insertTitle ──────────────────────────────────────────────

def test_insert_smiles_adds_first_column(tmp_path):
    """-insertSmiles prepends a SMILES column."""
    _, text = _run_sdf2tab(tmp_path, [
        ("mol1", "CCO", {"score": "3"}),
    ], "-insertSmiles")
    rows = parse_csv(text)
    assert rows[0][0] == "SMILES"
    assert Chem.MolFromSmiles(rows[1][0]) is not None


def test_insert_title_adds_first_column(tmp_path):
    """-insertTitle prepends a TITLE column with the molecule name."""
    _, text = _run_sdf2tab(tmp_path, [
        ("named_mol", "CCO", {"score": "5"}),
    ], "-insertTitle")
    rows = parse_csv(text)
    assert rows[0][0] == "TITLE"
    assert rows[1][0] == "named_mol"


# ── -suppressHead ─────────────────────────────────────────────────────────────

def test_suppress_head_omits_header_row(tmp_path):
    """-suppressHead produces no header line — only data rows."""
    _, text = _run_sdf2tab(tmp_path, [
        ("mol1", "C", {"score": "9"}),
    ], "-suppressHead", "-tags", "score")
    rows = parse_csv(text)
    # With one molecule and no header, exactly 1 row
    assert len(rows) == 1
    assert rows[0] == ["9"]


# ── -parseAll ─────────────────────────────────────────────────────────────────

def test_parse_all_discovers_tags_from_all_records(tmp_path):
    """-parseAll includes tags that only appear on later records."""
    _, text = _run_sdf2tab(tmp_path, [
        ("m1", "C",  {"shared": "1"}),
        ("m2", "CC", {"shared": "2", "only_in_second": "X"}),
    ], "-parseAll")
    rows = parse_csv(text)
    assert "only_in_second" in rows[0]


def test_without_parse_all_missing_tags_not_in_header(tmp_path):
    """Without -parseAll, tags absent from the first record are not included."""
    _, text = _run_sdf2tab(tmp_path, [
        ("m1", "C",  {"shared": "1"}),
        ("m2", "CC", {"shared": "2", "only_in_second": "X"}),
    ])
    rows = parse_csv(text)
    assert "only_in_second" not in rows[0]


# ── -tagRE ────────────────────────────────────────────────────────────────────

def test_tag_re_filters_columns_by_regex(tmp_path):
    """-tagRE includes only tags whose full name matches the regex."""
    _, text = _run_sdf2tab(tmp_path, [
        ("mol1", "C", {"score_1": "a", "score_2": "b", "other": "c"}),
    ], "-tagRE", "score_.*")
    rows = parse_csv(text)
    assert all(h.startswith("score_") for h in rows[0])
    assert "other" not in rows[0]


# ── -skip ─────────────────────────────────────────────────────────────────────

def test_skip_omits_first_n_records(tmp_path):
    """-skip N skips the first N records in the SDF."""
    _, text = _run_sdf2tab(tmp_path, [
        ("m1", "C",  {"val": "skip_me"}),
        ("m2", "CC", {"val": "keep_me"}),
    ], "-skip", "1", "-tags", "val")
    rows = parse_csv(text)
    values = [r[0] for r in rows[1:]]
    assert "skip_me" not in values
    assert "keep_me" in values


# ── -sep ─────────────────────────────────────────────────────────────────────

def test_sep_tab_delimiter(tmp_path):
    """-sep sets the field delimiter; tab-separated output can be parsed."""
    _, text = _run_sdf2tab(tmp_path, [
        ("mol1", "C", {"score": "1", "series": "A"}),
    ], "-tags", "score|series", "-sep", "\t")
    rows = parse_csv(text, sep="\t")
    assert rows[0] == ["score", "series"]
    assert rows[1] == ["1", "A"]


# ── -out to file ──────────────────────────────────────────────────────────────

def test_out_flag_writes_to_file(tmp_path):
    """-out writes output to a file rather than stdout."""
    result, text = _run_sdf2tab(tmp_path, [
        ("mol1", "C", {"score": "42"}),
    ], "-tags", "score", out_to_file=True)
    assert result.returncode == 0, result.stderr
    rows = parse_csv(text)
    assert rows[1][0] == "42"


# ── missing tag produces empty string ─────────────────────────────────────────

def test_missing_tag_produces_empty_string(tmp_path):
    """When a molecule doesn't have a requested tag, the cell is empty."""
    _, text = _run_sdf2tab(tmp_path, [
        ("m1", "C",  {"score": "5"}),
        ("m2", "CC", {}),           # no 'score' tag
    ], "-tags", "score")
    rows = parse_csv(text)
    assert rows[2][0] == ""   # m2's score cell is empty
