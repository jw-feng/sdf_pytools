"""Pytest functional tests for sdf_smarts_grep.py."""

import subprocess
import sys

import pytest
from rdkit import Chem

from conftest import GREP_SCRIPT, _write_sdf


def _run_grep(tmp_path, input_mols, *args):
    infile  = tmp_path / "in.sdf"
    outfile = tmp_path / "out.sdf"
    _write_sdf(infile, input_mols)
    result = subprocess.run(
        [sys.executable, str(GREP_SCRIPT),
         "-in", str(infile), "-out", str(outfile), *args],
        capture_output=True, text=True,
    )
    mols = []
    if outfile.exists():
        try:
            mols = [m for m in Chem.SDMolSupplier(str(outfile), removeHs=False) if m is not None]
        except OSError:
            pass   # empty SDF (no molecules written) is a valid empty result
    return result, mols


def names(mols):
    return [m.GetProp("_Name") for m in mols]


# ── basic match / no-match ────────────────────────────────────────────────────

def test_matching_molecules_are_written(tmp_path):
    """Molecules that contain the SMARTS substructure are written to output."""
    result, mols = _run_grep(tmp_path, [
        ("ethanol", "CCO"),
        ("methane", "C"),
    ], "O")
    assert result.returncode == 0, result.stderr
    assert names(mols) == ["ethanol"]


def test_non_matching_molecules_excluded(tmp_path):
    """Molecules that do NOT match the SMARTS are excluded."""
    result, mols = _run_grep(tmp_path, [
        ("methane", "C"),
        ("propane", "CCC"),
    ], "O")
    assert result.returncode == 0, result.stderr
    assert mols == []


def test_all_molecules_match(tmp_path):
    """When all molecules match, all are written."""
    result, mols = _run_grep(tmp_path, [
        ("ethanol", "CCO"),
        ("water",   "O"),
    ], "O")
    assert result.returncode == 0, result.stderr
    assert len(mols) == 2


def test_mixed_input_only_matching_written(tmp_path):
    """Only the subset of records matching the SMARTS is written."""
    result, mols = _run_grep(tmp_path, [
        ("amine",  "CCN"),
        ("alcohol","CCO"),
        ("alkane", "CCC"),
    ], "N")
    assert result.returncode == 0, result.stderr
    assert names(mols) == ["amine"]


# ── invert (-v) ───────────────────────────────────────────────────────────────

def test_invert_writes_non_matching(tmp_path):
    """-v inverts the filter: non-matching molecules are written instead."""
    result, mols = _run_grep(tmp_path, [
        ("amine",  "CCN"),
        ("alcohol","CCO"),
        ("alkane", "CCC"),
    ], "-v", "O")
    assert result.returncode == 0, result.stderr
    assert names(mols) == ["amine", "alkane"]


def test_invert_all_match_produces_empty(tmp_path):
    """-v on a query that matches all produces an empty output."""
    result, mols = _run_grep(tmp_path, [
        ("ethanol", "CCO"),
        ("water",   "O"),
    ], "-v", "O")
    assert result.returncode == 0, result.stderr
    assert mols == []


# ── hydrogen handling ─────────────────────────────────────────────────────────

def test_make_h_explicit_does_not_break_match(tmp_path):
    """-makeHExplicit: basic substructure match still works."""
    result, mols = _run_grep(tmp_path, [
        ("ethanol", "CCO"),
        ("methane", "C"),
    ], "-makeHExplicit", "O")
    assert result.returncode == 0, result.stderr
    assert len(mols) == 1
    assert mols[0].GetProp("_Name") == "ethanol"


def test_make_h_explicit_gives_hydrogens_coordinates(tmp_path):
    """Added hydrogens must be placed next to their heavy atom, not at the origin."""
    result, mols = _run_grep(tmp_path, [("ethanol", "CCO")], "-makeHExplicit", "O")
    assert result.returncode == 0, result.stderr
    mol = mols[0]
    conf = mol.GetConformer()
    h_atoms = [a for a in mol.GetAtoms() if a.GetAtomicNum() == 1]
    assert len(h_atoms) == 6
    for atom in h_atoms:
        parent = atom.GetNeighbors()[0].GetIdx()
        dist = conf.GetAtomPosition(atom.GetIdx()).Distance(conf.GetAtomPosition(parent))
        assert 0.8 < dist < 1.3


def test_make_h_implicit_does_not_break_match(tmp_path):
    """-makeHImplicit: basic substructure match still works."""
    result, mols = _run_grep(tmp_path, [
        ("ethanol", "CCO"),
        ("methane", "C"),
    ], "-makeHImplicit", "O")
    assert result.returncode == 0, result.stderr
    assert len(mols) == 1
    assert mols[0].GetProp("_Name") == "ethanol"


# ── SD properties preserved ───────────────────────────────────────────────────

def test_sd_tags_preserved_in_output(tmp_path):
    """SD data tags on matching molecules must be preserved in output."""
    result, mols = _run_grep(tmp_path, [
        ("mol", "CCO", {"score": "3.14", "series": "A"}),
    ], "O")
    assert result.returncode == 0, result.stderr
    assert mols[0].GetProp("score") == "3.14"
    assert mols[0].GetProp("series") == "A"


# ── error handling ────────────────────────────────────────────────────────────

def test_invalid_smarts_exits_nonzero(tmp_path):
    """An unparseable SMARTS string must cause a non-zero exit."""
    result, _ = _run_grep(tmp_path, [("mol", "C")], "not[valid{{smarts")
    assert result.returncode != 0


def test_no_smarts_no_h_flag_exits_nonzero(tmp_path):
    """Running without a SMARTS and without any H-flag must error."""
    result, _ = _run_grep(tmp_path, [("mol", "C")])
    assert result.returncode != 0


def test_missing_required_args_exits_nonzero():
    """Running without -in/-out must exit non-zero."""
    result = subprocess.run(
        [sys.executable, str(GREP_SCRIPT)],
        capture_output=True, text=True,
    )
    assert result.returncode != 0


# ── aromatic SMARTS ───────────────────────────────────────────────────────────

def test_aromatic_smarts_matches_aromatic_ring(tmp_path):
    """Aromatic SMARTS must match aromatic systems."""
    result, mols = _run_grep(tmp_path, [
        ("benzene", "c1ccccc1"),
        ("hexane",  "CCCCCC"),
    ], "c1ccccc1")
    assert result.returncode == 0, result.stderr
    assert names(mols) == ["benzene"]
