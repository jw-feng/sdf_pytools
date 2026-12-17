"""Pytest functional tests for tab2sdf.py."""

import subprocess
import sys

import pytest
from rdkit import Chem

from conftest import TAB2SDF_SCRIPT


def _write_csv(path, rows, sep="\t"):
    with open(path, "w") as f:
        f.write("\n".join(sep.join(str(c) for c in row) for row in rows))
        f.write("\n")


def _run_tab2sdf(tmp_path, rows, *args, sep="\t"):
    infile  = tmp_path / "in.csv"
    outfile = tmp_path / "out.sdf"
    _write_csv(infile, rows, sep=sep)
    result = subprocess.run(
        [sys.executable, str(TAB2SDF_SCRIPT),
         "-in", str(infile), "-out", str(outfile), *args],
        capture_output=True, text=True,
    )
    mols = []
    if outfile.exists():
        try:
            mols = [m for m in Chem.SDMolSupplier(str(outfile), removeHs=False) if m is not None]
        except OSError:
            pass   # empty SDF (no valid molecules) is a valid empty result
    return result, mols


def names(mols):
    return [m.GetProp("_Name") for m in mols]


# ── basic conversion ──────────────────────────────────────────────────────────

def test_basic_conversion_produces_correct_molecule(tmp_path):
    """Column 0 is parsed as SMILES and becomes the molecule structure."""
    result, mols = _run_tab2sdf(tmp_path, [
        ["smiles", "name"],
        ["CCO",    "ethanol"],
    ])
    assert result.returncode == 0, result.stderr
    assert len(mols) == 1
    assert Chem.MolToSmiles(mols[0]) == Chem.MolToSmiles(Chem.MolFromSmiles("CCO"))


def test_all_columns_become_sd_tags(tmp_path):
    """Every column (including SMILES) is stored as an SD data field."""
    result, mols = _run_tab2sdf(tmp_path, [
        ["smiles", "name",    "score"],
        ["CCO",    "ethanol", "3.14"],
    ])
    assert result.returncode == 0, result.stderr
    m = mols[0]
    assert m.HasProp("smiles")
    assert m.HasProp("name")
    assert m.HasProp("score")
    assert m.GetProp("score") == "3.14"


def test_multiple_records_all_converted(tmp_path):
    """All data rows (after the header) are converted."""
    result, mols = _run_tab2sdf(tmp_path, [
        ["smiles", "id"],
        ["C",      "m1"],
        ["CC",     "m2"],
        ["CCC",    "m3"],
    ])
    assert result.returncode == 0, result.stderr
    assert len(mols) == 3


def test_header_row_not_treated_as_data(tmp_path):
    """The first row (header) is not output as a molecule."""
    result, mols = _run_tab2sdf(tmp_path, [
        ["smiles", "id"],
        ["C",      "only_mol"],
    ])
    assert result.returncode == 0, result.stderr
    assert len(mols) == 1   # only one data row


# ── separator ─────────────────────────────────────────────────────────────────

def test_default_separator_is_tab(tmp_path):
    """Default separator is tab; no -sep flag needed for TSV input."""
    result, mols = _run_tab2sdf(tmp_path, [
        ["smiles", "score"],
        ["CCO",    "5"],
    ], sep="\t")
    assert result.returncode == 0, result.stderr
    assert mols[0].GetProp("score") == "5"


def test_sep_comma_parses_csv(tmp_path):
    """-sep , correctly parses comma-separated input."""
    result, mols = _run_tab2sdf(tmp_path, [
        ["smiles", "score"],
        ["CCO",    "7"],
    ], "-sep", ",", sep=",")
    assert result.returncode == 0, result.stderr
    assert mols[0].GetProp("score") == "7"


# ── invalid SMILES ────────────────────────────────────────────────────────────

def test_invalid_smiles_is_skipped(tmp_path):
    """Rows with unparseable SMILES are skipped; valid rows still appear."""
    result, mols = _run_tab2sdf(tmp_path, [
        ["smiles", "id"],
        ["NOT_A_SMILES", "bad"],
        ["CCO",          "good"],
    ])
    assert result.returncode == 0, result.stderr
    assert len(mols) == 1
    assert mols[0].GetProp("id") == "good"


def test_invalid_smiles_triggers_warning(tmp_path):
    """A warning is printed to stderr when a SMILES cannot be parsed."""
    result, _ = _run_tab2sdf(tmp_path, [
        ["smiles", "id"],
        ["NOT_A_SMILES", "bad"],
    ])
    assert "warning" in result.stderr.lower() or "could not parse" in result.stderr.lower()


def test_all_invalid_smiles_produces_empty_sdf(tmp_path):
    """An input where all SMILES are invalid produces zero output molecules."""
    result, mols = _run_tab2sdf(tmp_path, [
        ["smiles", "id"],
        ["INVALID1", "m1"],
        ["INVALID2", "m2"],
    ])
    assert result.returncode == 0, result.stderr
    assert len(mols) == 0


# ── SD tag content ────────────────────────────────────────────────────────────

def test_numeric_string_tags_preserved_as_text(tmp_path):
    """Numeric-looking values are stored as text strings, not numbers."""
    result, mols = _run_tab2sdf(tmp_path, [
        ["smiles", "count", "score"],
        ["C",      "42",    "3.14"],
    ])
    assert result.returncode == 0, result.stderr
    m = mols[0]
    assert m.GetProp("count") == "42"
    assert m.GetProp("score") == "3.14"


def test_extra_columns_beyond_header_are_ignored(tmp_path):
    """Data rows with more columns than the header don't cause errors."""
    result, mols = _run_tab2sdf(tmp_path, [
        ["smiles", "name"],
        ["CCO",    "ethanol", "extra_col_no_header"],
    ])
    assert result.returncode == 0, result.stderr
    assert len(mols) == 1


# ── output location ───────────────────────────────────────────────────────────

def test_out_flag_writes_to_file(tmp_path):
    """-out writes the SDF to a file."""
    result, mols = _run_tab2sdf(tmp_path, [
        ["smiles", "id"],
        ["CCO",    "m1"],
    ])
    assert result.returncode == 0, result.stderr
    assert len(mols) == 1
