"""Pytest functional tests for sdf_tab_merger.py."""

import subprocess
import sys

import pytest
from rdkit import Chem

from conftest import TAB_MERGER_SCRIPT, _write_sdf


# ── helpers ───────────────────────────────────────────────────────────────────

MOLS = [
    ("m1", "CCO",      {"ID": "A"}),
    ("m2", "c1ccccc1", {"ID": "B"}),
    ("m3", "CCN",      {"ID": "C"}),
]

TAB = (
    "ID\tval\tnote\n"
    "A\t1\tfirstA\n"
    "B\t2\tonlyB\n"
    "A\t3\tlastA\n"
)


def _run(tmp_path, input_mols, tab_text, *args, stdin=None):
    """Run sdf_tab_merger.py and return (CompletedProcess, list of output Mols)."""
    infile = tmp_path / "in.sdf"
    tabfile = tmp_path / "in.tsv"
    outfile = tmp_path / "out.sdf"
    _write_sdf(infile, input_mols)
    tabfile.write_text(tab_text)
    tab_arg = "-" if stdin is not None else str(tabfile)
    result = subprocess.run(
        [sys.executable, str(TAB_MERGER_SCRIPT),
         "-sdf", str(infile), "-tab", tab_arg, "-out", str(outfile), *args],
        capture_output=True, text=True, input=stdin,
    )
    mols = []
    if outfile.exists():
        mols = [m for m in Chem.SDMolSupplier(str(outfile), sanitize=False, removeHs=False)
                if m is not None]
    return result, mols


def _prop(mol, tag):
    return mol.GetProp(tag) if mol.HasProp(tag) else None


def _summary(mols, *tags):
    return [(m.GetProp("_Name"), *(_prop(m, t) for t in tags)) for m in mols]


# ── merge modes ───────────────────────────────────────────────────────────────

def test_default_last(tmp_path):
    result, mols = _run(tmp_path, MOLS, TAB, "-mergeTag", "ID", "-mergeCol", "ID")
    assert result.returncode == 0, result.stderr
    assert _summary(mols, "val", "note") == [
        ("m1", "3", "lastA"), ("m2", "2", "onlyB"), ("m3", None, None)]
    assert "No entry in tab file for: C" in result.stderr


def test_first(tmp_path):
    _, mols = _run(tmp_path, MOLS, TAB, "-mergeTag", "ID", "-mergeCol", "ID",
                   "-mergeMode", "first")
    assert _summary(mols, "val") == [("m1", "1"), ("m2", "2"), ("m3", None)]


def test_multi_record(tmp_path):
    _, mols = _run(tmp_path, MOLS, TAB, "-mergeTag", "ID", "-mergeCol", "ID",
                   "-mergeMode", "multiRecord")
    assert _summary(mols, "val", "duplicates") == [
        ("m1", "1", "first"), ("m1", "3", "duplicate"),
        ("m2", "2", "first"), ("m3", None, "first")]


def test_multi_record_keep_template_all(tmp_path):
    _, mols = _run(tmp_path, MOLS, TAB, "-mergeTag", "ID", "-mergeCol", "ID",
                   "-mergeMode", "multiRecordKeepTemplate")
    # unmatched template m3 is output only as original
    assert _summary(mols, "val", "duplicates") == [
        ("m1", None, "original"), ("m1", "1", "duplicate"), ("m1", "3", "duplicate"),
        ("m2", None, "original"), ("m2", "2", "duplicate"),
        ("m3", None, "original")]


def test_multi_record_keep_template_selected(tmp_path):
    mols_in = [
        ("m1", "CCO", {"ID": "A", "kind": "tmpl"}),
        ("m2", "CCC", {"ID": "B", "kind": "other"}),
    ]
    _, mols = _run(tmp_path, mols_in, TAB, "-mergeTag", "ID", "-mergeCol", "ID",
                   "-mergeMode", "multiRecordKeepTemplate", "-templateRecord", "kind=tmpl")
    assert _summary(mols, "val", "duplicates") == [
        ("m1", None, "original"), ("m1", "1", "duplicate"), ("m1", "3", "duplicate"),
        ("m2", None, None)]


# ── options ───────────────────────────────────────────────────────────────────

def test_merge_on_title(tmp_path):
    tab = "name\tval\nm2\tx\n"
    _, mols = _run(tmp_path, MOLS, tab, "-mergeTag", "title", "-mergeCol", "name")
    assert _summary(mols, "val") == [("m1", None), ("m2", "x"), ("m3", None)]


def test_out_all(tmp_path):
    mols_in = [("m1", "CCO", {"ID": "A"}), ("m2", "CCC")]
    result, mols = _run(tmp_path, mols_in, TAB, "-mergeTag", "ID", "-mergeCol", "ID")
    assert [m.GetProp("_Name") for m in mols] == ["m1"]
    assert "No value for mergeTag in sdfRecord (m2)" in result.stderr

    _, mols = _run(tmp_path, mols_in, TAB, "-mergeTag", "ID", "-mergeCol", "ID", "-outAll")
    assert [m.GetProp("_Name") for m in mols] == ["m1", "m2"]


def test_add_empty_values(tmp_path):
    tab = "ID\tval\tnote\nA\t\t\nB\t5\n"
    _, mols = _run(tmp_path, MOLS[:2], tab, "-mergeTag", "ID", "-mergeCol", "ID")
    assert _summary(mols, "val", "note") == [("m1", None, None), ("m2", "5", None)]

    _, mols = _run(tmp_path, MOLS[:2], tab, "-mergeTag", "ID", "-mergeCol", "ID",
                   "-addEmptyValues")
    assert _summary(mols, "val", "note") == [("m1", "", ""), ("m2", "5", "")]


def test_quiet(tmp_path):
    result, _ = _run(tmp_path, MOLS, TAB, "-mergeTag", "ID", "-mergeCol", "ID", "-quiet")
    assert result.returncode == 0
    assert result.stderr == ""


def test_tab_from_stdin(tmp_path):
    _, mols = _run(tmp_path, MOLS, "", "-mergeTag", "ID", "-mergeCol", "ID", stdin=TAB)
    assert _summary(mols, "val") == [("m1", "3"), ("m2", "2"), ("m3", None)]


def test_spaces_around_tabs_trimmed(tmp_path):
    tab = " ID \t val \nA \t 7\n"
    _, mols = _run(tmp_path, MOLS[:1], tab, "-mergeTag", "ID", "-mergeCol", "ID")
    assert _summary(mols, "val") == [("m1", "7")]


@pytest.mark.parametrize("sep", ["\t", ","], ids=["tab", "csv"])
def test_blank_first_header_keeps_columns_aligned(tmp_path, sep):
    """A table with an unnamed index column (as pandas writes) merges correctly."""
    table = "\tID\tval\n0\tA\t7\n1\tB\t8\n".replace("\t", sep)
    result, mols = _run(tmp_path, MOLS[:2], table,
                        "-mergeTag", "ID", "-mergeCol", "ID", "-sep", sep)
    assert result.returncode == 0, result.stderr
    assert _summary(mols, "ID", "val") == [("m1", "A", "7"), ("m2", "B", "8")]
    assert set(mols[0].GetPropNames()) == {"ID", "val"}
    assert "skipping column(s) with no header: 1" in result.stderr


def test_unsanitizable_record_passes_through(tmp_path):
    infile = tmp_path / "in.sdf"
    # pentavalent carbon: fails sanitization but must still be output
    mol = Chem.MolFromSmiles("C(C)(C)(C)(C)C", sanitize=False)
    mol.SetProp("_Name", "bad")
    mol.SetProp("ID", "A")
    writer = Chem.SDWriter(str(infile))
    writer.write(mol)
    writer.close()
    tabfile = tmp_path / "in.tsv"
    tabfile.write_text(TAB)
    outfile = tmp_path / "out.sdf"
    result = subprocess.run(
        [sys.executable, str(TAB_MERGER_SCRIPT), "-sdf", str(infile), "-tab", str(tabfile),
         "-out", str(outfile), "-mergeTag", "ID", "-mergeCol", "ID"],
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    out = list(Chem.SDMolSupplier(str(outfile), sanitize=False))
    assert _summary(out, "val") == [("bad", "3")]


# ── -sep ──────────────────────────────────────────────────────────────────────

def test_csv(tmp_path):
    csv_text = (
        "ID,val,note\n"
        "A,1,\"Smith, J.\"\n"
        "B, 2 ,\"say \"\"hi\"\"\"\n"
    )
    result, mols = _run(tmp_path, MOLS[:2], csv_text, "-mergeTag", "ID", "-mergeCol", "ID",
                        "-sep", ",")
    assert result.returncode == 0, result.stderr
    assert _summary(mols, "val", "note") == [
        ("m1", "1", "Smith, J."), ("m2", "2", 'say "hi"')]


def test_csv_crlf_and_blank_lines(tmp_path):
    csv_text = "ID,val\r\n\r\nA,1\r\n"
    _, mols = _run(tmp_path, MOLS[:1], csv_text, "-mergeTag", "ID", "-mergeCol", "ID",
                   "-sep", ",")
    assert _summary(mols, "val") == [("m1", "1")]


def test_csv_from_stdin(tmp_path):
    _, mols = _run(tmp_path, MOLS[:1], "", "-mergeTag", "ID", "-mergeCol", "ID",
                   "-sep", ",", stdin="ID,val\nA,9\n")
    assert _summary(mols, "val") == [("m1", "9")]


def test_sep_backslash_t_means_tab(tmp_path):
    _, mols = _run(tmp_path, MOLS, TAB, "-mergeTag", "ID", "-mergeCol", "ID", "-sep", "\\t")
    assert _summary(mols, "val") == [("m1", "3"), ("m2", "2"), ("m3", None)]


def test_csv_without_sep_fails(tmp_path):
    result, _ = _run(tmp_path, MOLS, "ID,val\nA,1\n", "-mergeTag", "ID", "-mergeCol", "ID")
    assert result.returncode == 1
    assert "Could not find header called (ID)" in result.stderr


def test_bad_sep(tmp_path):
    result, _ = _run(tmp_path, MOLS, TAB, "-mergeTag", "ID", "-mergeCol", "ID", "-sep", ",,")
    assert result.returncode == 1
    assert "-sep must be a single character" in result.stderr


# ── errors ────────────────────────────────────────────────────────────────────

def test_bad_merge_mode(tmp_path):
    result, _ = _run(tmp_path, MOLS, TAB, "-mergeTag", "ID", "-mergeCol", "ID",
                     "-mergeMode", "bogus")
    assert result.returncode == 1
    assert "Valid -mergeMode" in result.stderr


def test_bad_template_record(tmp_path):
    result, _ = _run(tmp_path, MOLS, TAB, "-mergeTag", "ID", "-mergeCol", "ID",
                     "-mergeMode", "multiRecordKeepTemplate", "-templateRecord", "kind")
    assert result.returncode == 1
    assert "invalid format" in result.stderr


def test_template_record_requires_keep_template(tmp_path):
    result, _ = _run(tmp_path, MOLS, TAB, "-mergeTag", "ID", "-mergeCol", "ID",
                     "-templateRecord", "kind=tmpl")
    assert result.returncode == 1
    assert "only allowed" in result.stderr


def test_missing_merge_col(tmp_path):
    result, _ = _run(tmp_path, MOLS, TAB, "-mergeTag", "ID", "-mergeCol", "nope")
    assert result.returncode == 1
    assert "Could not find header called (nope)" in result.stderr
