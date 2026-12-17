"""Pytest functional tests for sdf_2d_align.py."""

import math
import subprocess
import sys

import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from conftest import ALIGN_SCRIPT, _write_sdf


# ── helpers ───────────────────────────────────────────────────────────────────

def _run_align(tmp_path, input_mols, templates_arg, *extra_args):
    """Run sdf_2d_align.py and return (CompletedProcess, list of output Mols)."""
    infile  = tmp_path / "in.sdf"
    outfile = tmp_path / "out.sdf"
    _write_sdf(infile, input_mols)
    result = subprocess.run(
        [sys.executable, str(ALIGN_SCRIPT),
         "-in", str(infile), "-out", str(outfile),
         "-templates", templates_arg, *extra_args],
        capture_output=True, text=True,
    )
    mols = []
    if outfile.exists():
        try:
            mols = [m for m in Chem.SDMolSupplier(str(outfile), removeHs=False)
                    if m is not None]
        except OSError:
            pass
    return result, mols


def _write_template_sdf(path, *smiles_list):
    """Write one or more SMILES as SDF template mols with 2D coords."""
    writer = Chem.SDWriter(str(path))
    for i, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(smi)
        mol.SetProp("_Name", f"tmpl_{i}")
        AllChem.Compute2DCoords(mol)
        writer.write(mol)
    writer.close()


def _has_nontrivial_2d(mol):
    """Return True if mol has a 2D conformer with at least one non-zero position."""
    if not mol.GetNumConformers():
        return False
    conf = mol.GetConformer()
    if conf.Is3D():
        return False
    return any(
        abs(conf.GetAtomPosition(i).x) > 1e-4 or abs(conf.GetAtomPosition(i).y) > 1e-4
        for i in range(mol.GetNumAtoms())
    )


def _rmsd_2d(mol, ref, match):
    """2D RMSD between matched atoms; match[i] is the mol atom for ref atom i."""
    conf = mol.GetConformer()
    ref_conf = ref.GetConformer()
    sq_sum = sum(
        (conf.GetAtomPosition(match[i]).x - ref_conf.GetAtomPosition(i).x) ** 2 +
        (conf.GetAtomPosition(match[i]).y - ref_conf.GetAtomPosition(i).y) ** 2
        for i in range(len(match))
    )
    return math.sqrt(sq_sum / len(match))  # unchanged — match indexing is separate from atom_map


# ── SMARTS template ───────────────────────────────────────────────────────────

def test_smarts_template_gives_2d_coords(tmp_path):
    """A SMARTS template causes the output molecule to have 2D coordinates."""
    result, mols = _run_align(tmp_path, [("toluene", "Cc1ccccc1")], "c1ccccc1")
    assert result.returncode == 0, result.stderr
    assert len(mols) == 1
    assert _has_nontrivial_2d(mols[0])


def test_smarts_printed_to_stderr(tmp_path):
    """Loading a SMARTS template is reported to stderr."""
    result, _ = _run_align(tmp_path, [("toluene", "Cc1ccccc1")], "c1ccccc1")
    assert result.returncode == 0, result.stderr
    assert "SMARTS" in result.stderr


# ── file template ─────────────────────────────────────────────────────────────

def test_file_template_gives_2d_coords(tmp_path):
    """An SDF file template causes the output molecule to have 2D coordinates."""
    tmpl_file = tmp_path / "tmpl.sdf"
    _write_template_sdf(tmpl_file, "c1ccccc1")
    result, mols = _run_align(tmp_path, [("toluene", "Cc1ccccc1")], str(tmpl_file))
    assert result.returncode == 0, result.stderr
    assert len(mols) == 1
    assert _has_nontrivial_2d(mols[0])


def test_file_template_name_printed_to_stderr(tmp_path):
    """Loading an SDF file template prints each template's name to stderr."""
    tmpl_file = tmp_path / "tmpl.sdf"
    _write_template_sdf(tmpl_file, "c1ccccc1")
    result, _ = _run_align(tmp_path, [("toluene", "Cc1ccccc1")], str(tmpl_file))
    assert result.returncode == 0, result.stderr
    assert "tmpl_0" in result.stderr


def test_file_template_without_2d_coords_gets_them_generated(tmp_path):
    """An SDF template lacking 2D coords has them generated before use."""
    # Write a template mol without coords (conftest _write_sdf writes zero coords)
    tmpl_file = tmp_path / "tmpl.sdf"
    _write_sdf(tmpl_file, [("benzene", "c1ccccc1")])
    result, mols = _run_align(tmp_path, [("toluene", "Cc1ccccc1")], str(tmpl_file))
    assert result.returncode == 0, result.stderr
    assert len(mols) == 1
    assert _has_nontrivial_2d(mols[0])


# ── alignment quality ─────────────────────────────────────────────────────────

def test_matched_atoms_placed_at_template_positions(tmp_path):
    """After alignment, matched substructure atoms should be at template coordinates."""
    tmpl = Chem.MolFromSmiles("c1ccccc1")
    AllChem.Compute2DCoords(tmpl)
    tmpl_file = tmp_path / "tmpl.sdf"
    w = Chem.SDWriter(str(tmpl_file))
    w.write(tmpl)
    w.close()

    result, mols = _run_align(tmp_path, [("toluene", "Cc1ccccc1")], str(tmpl_file))
    assert result.returncode == 0, result.stderr
    assert len(mols) == 1

    out_mol = mols[0]
    query = Chem.MolFromSmiles("c1ccccc1")
    match = out_mol.GetSubstructMatch(query)
    assert match, "benzene substructure should be found in toluene"

    rmsd = _rmsd_2d(out_mol, tmpl, match)
    assert rmsd < 0.01, f"matched atoms should be at template positions, RMSD={rmsd:.4f}"


def test_smarts_alignment_quality(tmp_path):
    """SMARTS-generated template also produces well-aligned output coordinates."""
    smarts = "c1ccccc1"
    result, mols = _run_align(tmp_path, [("toluene", "Cc1ccccc1")], smarts)
    assert result.returncode == 0, result.stderr
    out_mol = mols[0]

    # Reproduce the same template the script would use
    from rdkit.Chem import rdDepictor
    qmol = Chem.MolFromSmarts(smarts)
    rwmol = Chem.RWMol(qmol)
    AllChem.Compute2DCoords(rwmol)
    tmpl = rwmol.GetMol()

    match = out_mol.GetSubstructMatch(qmol)
    assert match
    rmsd = _rmsd_2d(out_mol, tmpl, match)
    assert rmsd < 0.01, f"RMSD={rmsd:.4f}"


# ── first-match-wins ──────────────────────────────────────────────────────────

def test_first_matching_template_used(tmp_path):
    """When multiple templates are present, the first matching one is used."""
    # Template 0: benzene ring. Template 1: alcohol (CCO).
    # Toluene matches template 0; verify template 0's coords are used (not template 1).
    tmpl0 = Chem.MolFromSmiles("c1ccccc1")
    AllChem.Compute2DCoords(tmpl0)
    tmpl0.SetProp("_Name", "ring_template")

    tmpl1 = Chem.MolFromSmiles("CCO")
    AllChem.Compute2DCoords(tmpl1)
    tmpl1.SetProp("_Name", "alcohol_template")

    tmpl_file = tmp_path / "tmpl.sdf"
    w = Chem.SDWriter(str(tmpl_file))
    w.write(tmpl0)
    w.write(tmpl1)
    w.close()

    result, mols = _run_align(tmp_path, [("toluene", "Cc1ccccc1")], str(tmpl_file), "-debug")
    assert result.returncode == 0, result.stderr

    # debug line "matched 'ring_template'" should appear, not "matched 'alcohol_template'"
    matched_lines = [l for l in result.stderr.splitlines() if "matched" in l]
    assert any("ring_template" in l for l in matched_lines)
    assert not any("alcohol_template" in l for l in matched_lines)

    # And verify alignment: toluene ring atoms should be at tmpl0 positions
    out_mol = mols[0]
    query = Chem.MolFromSmiles("c1ccccc1")
    match = out_mol.GetSubstructMatch(query)
    assert match
    rmsd = _rmsd_2d(out_mol, tmpl0, match)
    assert rmsd < 0.01


def test_second_template_used_when_first_does_not_match(tmp_path):
    """A molecule that skips the first non-matching template aligns to the second."""
    tmpl_file = tmp_path / "tmpl.sdf"
    # Template 0: alcohol (won't match pure benzene ring with no OH)
    # Template 1: benzene ring
    _write_template_sdf(tmpl_file, "CCO", "c1ccccc1")

    result, mols = _run_align(tmp_path, [("benzene", "c1ccccc1")], str(tmpl_file))
    assert result.returncode == 0, result.stderr
    assert len(mols) == 1
    assert _has_nontrivial_2d(mols[0])


# ── no-match behaviour ────────────────────────────────────────────────────────

def test_no_match_molecule_still_written(tmp_path):
    """Molecules that match no template are still written to the output."""
    result, mols = _run_align(tmp_path, [("propane", "CCC")], "c1ccccc1")
    assert result.returncode == 0, result.stderr
    assert len(mols) == 1


def test_no_match_molecule_has_2d_coords(tmp_path):
    """Unmatched molecules receive independently generated 2D coordinates."""
    result, mols = _run_align(tmp_path, [("propane", "CCC")], "c1ccccc1")
    assert result.returncode == 0, result.stderr
    assert _has_nontrivial_2d(mols[0])


# ── multiple molecules ────────────────────────────────────────────────────────

def test_all_input_molecules_written(tmp_path):
    """All molecules in the input, matched or not, appear in the output."""
    result, mols = _run_align(tmp_path, [
        ("toluene", "Cc1ccccc1"),
        ("benzene", "c1ccccc1"),
        ("methane", "C"),
    ], "c1ccccc1")
    assert result.returncode == 0, result.stderr
    assert len(mols) == 3


def test_multiple_molecules_each_get_2d_coords(tmp_path):
    """Every output molecule, matched or not, has non-trivial 2D coordinates."""
    result, mols = _run_align(tmp_path, [
        ("toluene", "Cc1ccccc1"),
        ("propane", "CCC"),
    ], "c1ccccc1")
    assert result.returncode == 0, result.stderr
    assert all(_has_nontrivial_2d(m) for m in mols)


# ── -reset flag ───────────────────────────────────────────────────────────────

def test_reset_flag_does_not_crash(tmp_path):
    """The -reset flag runs without error."""
    result, mols = _run_align(tmp_path, [("toluene", "Cc1ccccc1")], "c1ccccc1", "-reset")
    assert result.returncode == 0, result.stderr
    assert len(mols) == 1
    assert _has_nontrivial_2d(mols[0])


# ── -debug flag ───────────────────────────────────────────────────────────────

def test_debug_reports_match(tmp_path):
    """-debug prints a 'matched' line to stderr when a template matches."""
    result, _ = _run_align(tmp_path, [("toluene", "Cc1ccccc1")], "c1ccccc1", "-debug")
    assert result.returncode == 0, result.stderr
    assert "matched" in result.stderr


def test_debug_reports_no_match(tmp_path):
    """-debug prints a 'No substructure match' line when nothing matches."""
    result, _ = _run_align(tmp_path, [("methane", "C")], "c1ccccc1", "-debug")
    assert result.returncode == 0, result.stderr
    assert "No substructure match" in result.stderr


def test_debug_includes_rmsd(tmp_path):
    """-debug output for a matched molecule includes an RMSD value."""
    result, _ = _run_align(tmp_path, [("toluene", "Cc1ccccc1")], "c1ccccc1", "-debug")
    assert result.returncode == 0, result.stderr
    assert "rmsd" in result.stderr


# ── SD tag preservation ───────────────────────────────────────────────────────

def test_sd_tags_preserved_on_matched_molecule(tmp_path):
    """SD data tags on matched molecules are passed through unchanged."""
    result, mols = _run_align(tmp_path, [
        ("mol", "Cc1ccccc1", {"IC50": "1.5", "series": "A"}),
    ], "c1ccccc1")
    assert result.returncode == 0, result.stderr
    assert mols[0].GetProp("IC50") == "1.5"
    assert mols[0].GetProp("series") == "A"


def test_sd_tags_preserved_on_unmatched_molecule(tmp_path):
    """SD data tags on unmatched molecules are also passed through."""
    result, mols = _run_align(tmp_path, [
        ("mol", "C", {"note": "alkane"}),
    ], "c1ccccc1")
    assert result.returncode == 0, result.stderr
    assert mols[0].GetProp("note") == "alkane"


# ── error handling ────────────────────────────────────────────────────────────

def test_invalid_smarts_exits_nonzero(tmp_path):
    """An unparseable SMARTS string causes a non-zero exit."""
    result, _ = _run_align(tmp_path, [("mol", "C")], "not[valid{{smarts")
    assert result.returncode != 0


def test_missing_templates_arg_exits_nonzero(tmp_path):
    """Omitting -templates causes a non-zero exit."""
    infile  = tmp_path / "in.sdf"
    outfile = tmp_path / "out.sdf"
    _write_sdf(infile, [("mol", "C")])
    result = subprocess.run(
        [sys.executable, str(ALIGN_SCRIPT),
         "-in", str(infile), "-out", str(outfile)],
        capture_output=True, text=True,
    )
    assert result.returncode != 0


def test_missing_in_arg_exits_nonzero():
    """Omitting -in causes a non-zero exit."""
    result = subprocess.run(
        [sys.executable, str(ALIGN_SCRIPT)],
        capture_output=True, text=True,
    )
    assert result.returncode != 0
