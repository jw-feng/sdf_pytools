"""Pytest functional tests for sdf_sdf_merger.py."""

import subprocess
import sys

import pytest
from rdkit import Chem

from conftest import MERGER_SCRIPT, _write_sdf


def _run_merger(tmp_path, master_mols, second_mols, master_tag, second_tag, extra_args=()):
    master_file = tmp_path / "master.sdf"
    second_file = tmp_path / "second.sdf"
    out_file    = tmp_path / "out.sdf"
    _write_sdf(master_file, master_mols)
    _write_sdf(second_file, second_mols)
    result = subprocess.run(
        [
            sys.executable, str(MERGER_SCRIPT),
            "-master", str(master_file),
            "-second", str(second_file),
            "-out",    str(out_file),
            "-masterTag", master_tag,
            "-secondTag", second_tag,
            *extra_args,
        ],
        capture_output=True, text=True,
    )
    mols = []
    if out_file.exists():
        mols = [m for m in Chem.SDMolSupplier(str(out_file), removeHs=False) if m is not None]
    return result, mols


def names(mols):
    return [m.GetProp("_Name") for m in mols]

def tag(mol, t):
    return mol.GetProp(t) if mol.HasProp(t) else None


# ── basic merge ───────────────────────────────────────────────────────────────

def test_tags_from_second_appear_in_output(tmp_path):
    """A matched second record's tags are copied onto the master record."""
    master = [("mol1", "C",  {"id": "A"})]
    second = [("mol2", "CC", {"id": "A", "activity": "7.5"})]
    result, mols = _run_merger(tmp_path, master, second, "id", "id")
    assert result.returncode == 0, result.stderr
    assert len(mols) == 1
    assert tag(mols[0], "activity") == "7.5"


def test_master_tags_are_not_overwritten(tmp_path):
    """Tags already present in master are never replaced by second's values."""
    master = [("mol1", "C",  {"id": "A", "score": "original"})]
    second = [("mol2", "CC", {"id": "A", "score": "new_value"})]
    result, mols = _run_merger(tmp_path, master, second, "id", "id")
    assert result.returncode == 0, result.stderr
    assert tag(mols[0], "score") == "original"


def test_multiple_master_records_merged_independently(tmp_path):
    """Each master record is matched and enriched independently."""
    master = [
        ("molA", "C",   {"id": "A"}),
        ("molB", "CC",  {"id": "B"}),
    ]
    second = [
        ("s1", "CCC",  {"id": "A", "src": "from-A"}),
        ("s2", "CCCC", {"id": "B", "src": "from-B"}),
    ]
    result, mols = _run_merger(tmp_path, master, second, "id", "id")
    assert result.returncode == 0, result.stderr
    assert len(mols) == 2
    assert tag(mols[0], "src") == "from-A"
    assert tag(mols[1], "src") == "from-B"


# ── unmatched records ─────────────────────────────────────────────────────────

def test_unmatched_master_record_still_written(tmp_path):
    """A master record with no match in second is still written to output."""
    master = [("mol1", "C",  {"id": "MISSING"})]
    second = [("mol2", "CC", {"id": "OTHER", "activity": "1.0"})]
    result, mols = _run_merger(tmp_path, master, second, "id", "id")
    assert result.returncode == 0, result.stderr
    assert len(mols) >= 1
    assert mols[0].GetProp("_Name") == "mol1"


def test_unmatched_second_record_appended_to_output(tmp_path):
    """Second records with no match in master are appended at the end."""
    master = [("mol1", "C",  {"id": "A"})]
    second = [
        ("s1", "CC",  {"id": "A", "extra": "matched"}),
        ("s2", "CCC", {"id": "Z", "extra": "unmatched"}),
    ]
    result, mols = _run_merger(tmp_path, master, second, "id", "id")
    assert result.returncode == 0, result.stderr
    assert len(mols) == 2
    assert tag(mols[1], "extra") == "unmatched"


# ── title join ────────────────────────────────────────────────────────────────

def test_join_on_title(tmp_path):
    """'title' as a tag joins on the molecule name (_Name)."""
    master = [("compoundX", "C",  {})]
    second = [("compoundX", "CC", {"pIC50": "8.0"})]
    result, mols = _run_merger(tmp_path, master, second, "title", "title")
    assert result.returncode == 0, result.stderr
    assert tag(mols[0], "pIC50") == "8.0"


def test_join_on_different_tag_names(tmp_path):
    """masterTag and secondTag can have different names as long as values match."""
    master = [("m1", "C",  {"master_id": "X"})]
    second = [("s1", "CC", {"second_id": "X", "score": "5"})]
    result, mols = _run_merger(tmp_path, master, second, "master_id", "second_id")
    assert result.returncode == 0, result.stderr
    assert tag(mols[0], "score") == "5"


# ── duplicate key in second ───────────────────────────────────────────────────

def test_duplicate_key_in_second_last_wins(tmp_path):
    """When second has duplicate keys, the later record's data is used."""
    master = [("mol1", "C",  {"id": "A"})]
    second = [
        ("s1", "CC",  {"id": "A", "val": "first"}),
        ("s2", "CCC", {"id": "A", "val": "second"}),
    ]
    result, mols = _run_merger(tmp_path, master, second, "id", "id")
    assert result.returncode == 0, result.stderr
    assert tag(mols[0], "val") == "second"


def test_duplicate_key_in_second_triggers_warning(tmp_path):
    """Duplicate key in second must emit a warning to stderr."""
    master = [("mol1", "C",  {"id": "A"})]
    second = [
        ("s1", "CC",  {"id": "A", "val": "first"}),
        ("s2", "CCC", {"id": "A", "val": "second"}),
    ]
    result, _ = _run_merger(tmp_path, master, second, "id", "id")
    assert "unique" in result.stderr.lower() or "overwrites" in result.stderr.lower()


# ── error handling ────────────────────────────────────────────────────────────

def test_missing_required_args_exits_nonzero(tmp_path):
    result = subprocess.run(
        [sys.executable, str(MERGER_SCRIPT)],
        capture_output=True, text=True,
    )
    assert result.returncode != 0


def test_output_preserves_master_molecule_name(tmp_path):
    """The _Name field of master molecules is preserved in output."""
    master = [("named_mol", "C", {"id": "X"})]
    second = [("other",     "CC", {"id": "X", "tag": "val"})]
    result, mols = _run_merger(tmp_path, master, second, "id", "id")
    assert result.returncode == 0, result.stderr
    assert mols[0].GetProp("_Name") == "named_mol"
