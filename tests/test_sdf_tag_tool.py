"""Pytest functional tests for sdf_tag_tool.py."""

import subprocess
import sys

import pytest
from rdkit import Chem

from conftest import TAG_TOOL_SCRIPT, _write_sdf

ETHANOL = ("ethanol", "CCO", {"ID": "CPD-001", "Assay": "12.345", "Note": "first"})
BENZENE = ("benzene", "c1ccccc1", {"ID": "CPD-002", "Assay": "7.5", "Note": "second"})


def _run_tool(*args, **kw):
    kw.setdefault("stdin", subprocess.DEVNULL)
    return subprocess.run([sys.executable, str(TAG_TOOL_SCRIPT), *map(str, args)],
                          capture_output=True, **kw)


def _read(path):
    return [m for m in Chem.SDMolSupplier(str(path), removeHs=False) if m is not None]


def _tags(mol):
    """SD tags of mol as {name: string value}, in file order."""
    return {p: mol.GetProp(p) for p in mol.GetPropNames()}


def _title(mol):
    return mol.GetProp("_Name")


@pytest.fixture
def tag_tool(tmp_path):
    """Run the tool on (name, smiles[, props]) tuples; return (result, output mols)."""
    def _run(input_mols, *args):
        infile, outfile = tmp_path / "in.sdf", tmp_path / "out.sdf"
        _write_sdf(infile, input_mols)
        result = _run_tool("-in", infile, "-out", outfile, *args, text=True)
        return result, _read(outfile) if outfile.exists() else []
    return _run


@pytest.fixture
def ok(tag_tool):
    """Like tag_tool, but require success and return only the output mols."""
    def _run(input_mols, *args):
        result, mols = tag_tool(input_mols, *args)
        assert result.returncode == 0, result.stderr
        return mols
    return _run


# ── basics and I/O ────────────────────────────────────────────────────────────

def test_no_options_passes_records_through(ok):
    mols = ok([ETHANOL, BENZENE])
    assert [_title(m) for m in mols] == ["ethanol", "benzene"]
    assert [_tags(m) for m in mols] == [ETHANOL[2], BENZENE[2]]
    assert [Chem.MolToSmiles(m) for m in mols] == ["CCO", "c1ccccc1"]


@pytest.mark.parametrize("given", [["-in", "x.sdf"], ["-out", "x.sdf"]])
def test_in_and_out_are_required(given):
    assert _run_tool(*given).returncode != 0


def test_stdin_stdout(tmp_path):
    infile, outfile = tmp_path / "in.sdf", tmp_path / "out.sdf"
    _write_sdf(infile, [ETHANOL])
    result = _run_tool("-in", ".sdf", "-out", ".sdf", "-add", "Source=test",
                       stdin=None, input=infile.read_bytes())
    assert result.returncode == 0, result.stderr
    outfile.write_bytes(result.stdout)
    assert _tags(_read(outfile)[0])["Source"] == "test"


def test_relative_path_with_leading_dot(tmp_path):
    _write_sdf(tmp_path / "in.sdf", [ETHANOL])
    result = _run_tool("-in", "./in.sdf", "-out", "./out.sdf", cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    assert len(_read(tmp_path / "out.sdf")) == 1


def test_unparseable_record_is_skipped_with_warning(tmp_path):
    infile, outfile = tmp_path / "in.sdf", tmp_path / "out.sdf"
    _write_sdf(infile, [ETHANOL])
    infile.write_text("bad\n\n\nnot a counts line\nM  END\n$$$$\n" + infile.read_text())
    result = _run_tool("-in", infile, "-out", outfile, text=True)
    assert result.returncode == 0, result.stderr
    assert "skipping unparseable molecule" in result.stderr
    assert [_title(m) for m in _read(outfile)] == ["ethanol"]


@pytest.mark.parametrize("versions, expected, warns", [
    ((False, False), "V2000", False),
    ((True, True), "V3000", False),
    ((False, True), "V2000", True),
])
def test_ctab_version(tmp_path, versions, expected, warns):
    """Output is V3000 only when every input record is V3000."""
    infile, outfile = tmp_path / "in.sdf", tmp_path / "out.sdf"
    mol = Chem.MolFromSmiles("CCO")
    infile.write_text("".join(
        Chem.MolToMolBlock(mol, forceV3000=v3000) + "$$$$\n" for v3000 in versions))
    result = _run_tool("-in", infile, "-out", outfile, text=True)
    assert result.returncode == 0, result.stderr
    records = outfile.read_text().split("$$$$\n")[:-1]
    assert [r.splitlines()[3].split()[-1] for r in records] == [expected] * 2
    assert ("mixes V2000 and V3000" in result.stderr) == warns


# ── remove / keep ─────────────────────────────────────────────────────────────

def test_remove(ok):
    assert _tags(ok([ETHANOL], "-remove", "ID|Note|Missing")[0]) == {"Assay": "12.345"}


def test_remove_title(ok):
    mol = ok([ETHANOL], "-remove", "TITLE")[0]
    assert _title(mol) == ""
    assert _tags(mol) == ETHANOL[2]


def test_tag_list_from_txt_file(ok, tmp_path):
    tag_file = tmp_path / "tags.txt"
    tag_file.write_text("ID\n\nNote\n")
    assert _tags(ok([ETHANOL], "-remove", tag_file)[0]) == {"Assay": "12.345"}


def test_remove_re_needs_full_match(ok):
    mols = ok([("m", "C", {"Calc_A": "1", "Calc_B": "2", "My_Calc_A": "3"})],
              "-removeRE", "Calc_.*")
    assert _tags(mols[0]) == {"My_Calc_A": "3"}


def test_keep(ok):
    mol = ok([ETHANOL], "-keep", "ID")[0]
    assert _tags(mol) == {"ID": "CPD-001"}
    assert _title(mol) == "ethanol"


def test_keep_numeric(ok):
    assert _tags(ok([ETHANOL], "-keep", "ID", "-keepNumeric")[0]) == {
        "ID": "CPD-001", "Assay": "12.345"}


# ── copy / append / rename / prefix / reorder ─────────────────────────────────

def test_copy_is_dest_equals_source(ok):
    tags = _tags(ok([ETHANOL], "-copy", "Copy=ID|Other=Missing")[0])
    assert tags == {**ETHANOL[2], "Copy": "CPD-001"}


def test_copy_to_and_from_title(ok):
    mol = ok([ETHANOL], "-copy", "Name=TITLE|TITLE=ID")[0]
    assert _tags(mol)["Name"] == "ethanol"
    assert _title(mol) == "CPD-001"


def test_append(ok):
    tags = _tags(ok([ETHANOL], "-append", "Note=ID|New=ID|ID=Missing")[0])
    assert tags["Note"] == "first CPD-001"
    assert tags["New"] == "CPD-001"
    assert tags["ID"] == "CPD-001"


def test_rename_is_new_equals_old(ok):
    tags = _tags(ok([ETHANOL], "-rename", "Name=ID|X=Missing|Note=Note")[0])
    assert tags == {"Name": "CPD-001", "Assay": "12.345", "Note": "first"}


def test_rename_to_title(ok):
    mol = ok([ETHANOL], "-rename", "TITLE=ID")[0]
    assert _title(mol) == "CPD-001"
    assert "ID" not in _tags(mol)


def test_prefix(ok):
    mol = ok([ETHANOL], "-prefix", "X_")[0]
    assert _tags(mol) == {"X_ID": "CPD-001", "X_Assay": "12.345", "X_Note": "first"}


def test_keep_sees_renamed_and_prefixed_tags(ok):
    tags = _tags(ok([ETHANOL], "-rename", "Name=ID", "-prefix", "X_", "-keep", "X_Name")[0])
    assert tags == {"X_Name": "CPD-001"}


def test_reorder(ok):
    tags = _tags(ok([ETHANOL], "-reorder", "Note|Missing|Assay")[0])
    assert list(tags) == ["Note", "Missing", "Assay", "ID"]
    assert tags == {**ETHANOL[2], "Missing": ""}


# ── add / addAll / computed tags ──────────────────────────────────────────────

def test_add_constants(ok):
    mols = ok([ETHANOL, BENZENE], "-add", "Source=test|ID=same|TITLE=mol")
    for mol in mols:
        assert _title(mol) == "mol"
        assert _tags(mol)["Source"] == "test"
        assert _tags(mol)["ID"] == "same"


def test_add_all_uses_first_record_and_add_wins(ok, tmp_path):
    constants = tmp_path / "const.sdf"
    _write_sdf(constants, [("ref", "C", {"Batch": "B1", "Site": "east"}),
                           ("ignored", "C", {"Batch": "B2"})])
    mol = ok([ETHANOL], "-addAll", constants, "-add", "Site=west")[0]
    assert _title(mol) == "ref"
    assert _tags(mol) == {**ETHANOL[2], "Batch": "B1", "Site": "west"}


def test_add_smi_keeps_stereo(ok):
    smiles = "C[C@H](N)C(=O)O"
    tag = _tags(ok([("alanine", smiles)], "-addSmi")[0])["SMI"]
    assert "@" in tag
    assert tag == Chem.CanonSmiles(smiles)


def test_inchikey(ok):
    assert _tags(ok([ETHANOL], "-InChiKey")[0])["InChiKey"] == "LFQSCWFLJHTTHZ-UHFFFAOYSA-N"


def test_add_counter(ok):
    assert [_tags(m)["counter"] for m in ok([ETHANOL, BENZENE], "-addCounter")] == ["1", "2"]


def test_counter_tag_and_start(ok):
    mols = ok([ETHANOL, BENZENE], "-addCounter", "-counterTag", "recno", "-counterStart", "5")
    assert [_tags(m)["recno"] for m in mols] == ["5", "6"]


@pytest.mark.parametrize("value, expected", [
    ("ID", ["CPD-001", "CPD-002"]),
    ("counter", ["1", "2"]),
])
def test_title(ok, value, expected):
    assert [_title(m) for m in ok([ETHANOL, BENZENE], "-title", value)] == expected


# ── transform ─────────────────────────────────────────────────────────────────

def test_transform_deletes_match(ok):
    assert _tags(ok([ETHANOL], "-transform", "ID/CPD-//")[0])["ID"] == "001"


def test_transform_title(ok):
    assert _title(ok([ETHANOL], "-transform", "TITLE/eth/meth/")[0]) == "methanol"


def test_transform_escaping(ok):
    r"""'\/' is a literal slash; regex backslashes and group references are doubled."""
    mol = ("m", "C", {"Path": "a/b12"})
    assert _tags(ok([mol], "-transform", r"Path/\//_/")[0])["Path"] == "a_b12"
    assert _tags(ok([mol], "-transform", r"Path/b(\\d+)/<\\1>/")[0])["Path"] == "a/<12>"


# ── format ────────────────────────────────────────────────────────────────────

def test_format(ok):
    tags = _tags(ok([ETHANOL], "-format", "Label={TITLE}: {ID}/{Assay}")[0])
    assert tags["Label"] == "ethanol: CPD-001/12.345"


def test_format_rounding(ok):
    assert _tags(ok([ETHANOL], "-format", "Label={Assay:r1}")[0])["Label"] == "12.3"


def test_format_missing_value(ok):
    args = ("-format", "Label={ID}-{Missing}")
    assert _tags(ok([ETHANOL], *args)[0])["Label"] == "CPD-001-_"
    mols = ok([ETHANOL], *args, "-formatNullReplacement", "NA")
    assert _tags(mols[0])["Label"] == "CPD-001-NA"


def test_format_rounding_non_numeric_value_warns_and_continues(tag_tool):
    result, mols = tag_tool([ETHANOL, ("m", "C", {"Assay": "abc"}), BENZENE],
                            "-format", "Label={Assay:r1}", "-formatNullReplacement", "NA")
    assert result.returncode == 0, result.stderr
    assert [_tags(m)["Label"] for m in mols] == ["12.3", "NA", "7.5"]
    assert "Warning: cannot round non-numeric value of 'Assay' in molecule 'm'" in result.stderr


# ── repeats ───────────────────────────────────────────────────────────────────

def _series(*values):
    return [(f"m{i}", "C", {"Series": v}) for i, v in enumerate(values)]


def test_number_repeats_counts_consecutive_values(ok):
    mols = ok(_series("A", "A", "B", "A"), "-numberRepeats", "Series")
    assert [_tags(m)["Series_Num"] for m in mols] == ["1", "2", "1", "1"]


def test_mark_as_repeat_tag_ignores_unique_values(ok):
    mols = ok(_series("A", "B", "A"), "-markAsRepeatTag", "Series")
    assert [_tags(m).get("Repeat Series") for m in mols] == ["1", None, "2"]


def test_rm_repeat_tag_limits_each_value(ok):
    mols = ok(_series("A", "A", "B", "A", "B"), "-rmRepeatTag", "Series=1")
    assert [_title(m) for m in mols] == ["m0", "m2"]
    mols = ok(_series("A", "A", "B", "A", "B"), "-rmRepeatTag", "Series=2")
    assert [_title(m) for m in mols] == ["m0", "m1", "m2", "m4"]


def test_rm_repeat_tag_keeps_records_without_the_tag(ok):
    assert len(ok([("a", "C"), ("b", "C")], "-rmRepeatTag", "Series=1")) == 2


# ── invalid arguments ─────────────────────────────────────────────────────────

@pytest.mark.parametrize("option, value, message", [
    ("-transform", "ID/only", "Invalid transform"),
    ("-transform", "/a/b/", "Invalid transform"),
    ("-rmRepeatTag", "Series", "invalid rmRepeatTag"),
    ("-rmRepeatTag", "Series=x", "invalid rmRepeatTag"),
    ("-format", "no template", "invalid format string"),
])
def test_invalid_argument_exits_with_message(tag_tool, option, value, message):
    result, mols = tag_tool([ETHANOL], option, value)
    assert result.returncode != 0
    assert message in result.stderr
    assert mols == []
