"""Pytest functional tests for sdf_3d_align.py."""

import copy
import math
import subprocess
import sys
from pathlib import Path

import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

ALIGN_SCRIPT = Path(__file__).resolve().parent.parent / "src" / "sdf_3d_align.py"


# ── helpers ───────────────────────────────────────────────────────────────────

def _write_sdf_3d(path, entries, seed=42):
    """Write SDF with embedded 3D conformers.

    Each entry is (name, smiles) or (name, smiles, {tag: value}).
    """
    writer = Chem.SDWriter(str(path))
    for entry in entries:
        name, smi = entry[0], entry[1]
        props = entry[2] if len(entry) > 2 else {}
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        mol.SetProp("_Name", name)
        mol_h = Chem.AddHs(mol)
        params = AllChem.ETKDGv3()
        params.randomSeed = seed
        if AllChem.EmbedMolecule(mol_h, params) == -1:
            # Fallback: use distance geometry without ring constraints
            AllChem.EmbedMolecule(mol_h, AllChem.ETDG())
        mol_out = Chem.RemoveHs(mol_h)
        mol_out.SetProp("_Name", name)
        for k, v in props.items():
            mol_out.SetProp(k, str(v))
        writer.write(mol_out)
    writer.close()


def _run_align(tmp_path, input_entries, ref_entries=None, *extra_args, seed=42):
    """Run sdf_3d_align.py and return (CompletedProcess, list of output Mols)."""
    infile  = tmp_path / "in.sdf"
    outfile = tmp_path / "out.sdf"
    _write_sdf_3d(infile, input_entries, seed=seed)

    cmd = [sys.executable, str(ALIGN_SCRIPT), "-in", str(infile), "-out", str(outfile)]

    if ref_entries is not None:
        reffile = tmp_path / "ref.sdf"
        _write_sdf_3d(reffile, ref_entries, seed=seed)
        cmd += ["-ref", str(reffile)]

    cmd += list(extra_args)

    result = subprocess.run(cmd, capture_output=True, text=True)
    mols = []
    if outfile.exists():
        try:
            mols = [m for m in Chem.SDMolSupplier(str(outfile), removeHs=False)
                    if m is not None]
        except OSError:
            pass
    return result, mols


def _get_coords(mol) -> list:
    """Return list of (x,y,z) tuples for all atoms."""
    conf = mol.GetConformer()
    return [(conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z)
            for i in range(mol.GetNumAtoms())]


def _heavy_atom_count(mol) -> int:
    return sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() != 1)


# ── basic plumbing ────────────────────────────────────────────────────────────

def test_exits_zero(tmp_path):
    """Tool runs successfully with minimum required args."""
    result, mols = _run_align(tmp_path, [("benzene", "c1ccccc1")],
                               [("benzene_ref", "c1ccccc1")])
    assert result.returncode == 0, result.stderr
    assert len(mols) == 1


def test_all_molecules_written(tmp_path):
    """Every input molecule appears in the output."""
    result, mols = _run_align(
        tmp_path,
        [("toluene", "Cc1ccccc1"), ("naphthalene", "c1ccc2ccccc2c1"), ("ethane", "CC")],
        [("benzene", "c1ccccc1")],
    )
    assert result.returncode == 0, result.stderr
    assert len(mols) == 3


def test_missing_in_exits_nonzero(tmp_path):
    """Omitting -in causes a non-zero exit."""
    outfile = tmp_path / "out.sdf"
    result = subprocess.run(
        [sys.executable, str(ALIGN_SCRIPT), "-out", str(outfile)],
        capture_output=True, text=True,
    )
    assert result.returncode != 0


def test_missing_out_exits_nonzero(tmp_path):
    """Omitting -out causes a non-zero exit."""
    infile = tmp_path / "in.sdf"
    _write_sdf_3d(infile, [("benzene", "c1ccccc1")])
    result = subprocess.run(
        [sys.executable, str(ALIGN_SCRIPT), "-in", str(infile)],
        capture_output=True, text=True,
    )
    assert result.returncode != 0


def test_invalid_method_exits_nonzero(tmp_path):
    """-method bogus causes a non-zero exit."""
    result, _ = _run_align(tmp_path, [("benzene", "c1ccccc1")],
                            [("benzene", "c1ccccc1")], "-method", "bogus")
    assert result.returncode != 0


def test_ref_as_first_mol_in_input(tmp_path):
    """Without -ref, the first molecule in -in is used as the reference."""
    # First mol (ref) + second mol to align
    result, mols = _run_align(
        tmp_path,
        [("benzene", "c1ccccc1"), ("toluene", "Cc1ccccc1")],
    )
    assert result.returncode == 0, result.stderr
    assert len(mols) == 2


# ── RMSD tags ─────────────────────────────────────────────────────────────────

def test_rmsd_tag_written(tmp_path):
    """-rmsdTag causes the RMSD property to appear on output molecules."""
    result, mols = _run_align(tmp_path, [("toluene", "Cc1ccccc1")],
                               [("benzene", "c1ccccc1")], "-rmsdTag", "RMSD")
    assert result.returncode == 0, result.stderr
    assert len(mols) == 1
    assert mols[0].HasProp("RMSD")
    assert float(mols[0].GetProp("RMSD")) >= 0


def test_rmsd_is_small_for_self_alignment(tmp_path):
    """Aligning a molecule to itself gives near-zero RMSD."""
    result, mols = _run_align(tmp_path, [("benzene", "c1ccccc1")],
                               [("benzene", "c1ccccc1")], "-rmsdTag", "RMSD")
    assert result.returncode == 0, result.stderr
    assert float(mols[0].GetProp("RMSD")) < 0.1


def test_align_size_and_pct_written(tmp_path):
    """AlignSize and AlignPct tags appear when -rmsdTag is given."""
    result, mols = _run_align(tmp_path, [("toluene", "Cc1ccccc1")],
                               [("benzene", "c1ccccc1")], "-rmsdTag", "RMSD")
    assert result.returncode == 0, result.stderr
    assert mols[0].HasProp("AlignSize")
    assert mols[0].HasProp("AlignPct")


def test_align_pct_100_for_self_alignment(tmp_path):
    """Self-alignment should give AlignPct=100.0."""
    result, mols = _run_align(tmp_path, [("benzene", "c1ccccc1")],
                               [("benzene", "c1ccccc1")], "-rmsdTag", "RMSD")
    assert result.returncode == 0, result.stderr
    assert float(mols[0].GetProp("AlignPct")) == pytest.approx(100.0, abs=0.1)


def test_rmsd_tag_not_written_without_flag(tmp_path):
    """Without -rmsdTag the RMSD property is absent from output molecules."""
    result, mols = _run_align(tmp_path, [("toluene", "Cc1ccccc1")],
                               [("benzene", "c1ccccc1")])
    assert result.returncode == 0, result.stderr
    assert not mols[0].HasProp("RMSD")


# ── outputMol options ─────────────────────────────────────────────────────────

def test_output_aligned_changes_coordinates(tmp_path):
    """In 'aligned' mode the probe coordinates change to match the reference."""
    infile  = tmp_path / "in.sdf"
    reffile = tmp_path / "ref.sdf"
    outfile = tmp_path / "out.sdf"

    # Build ref benzene at origin
    ref = Chem.MolFromSmiles("c1ccccc1")
    mol_h = Chem.AddHs(ref)
    AllChem.EmbedMolecule(mol_h, AllChem.ETKDGv3())
    ref_mol = Chem.RemoveHs(mol_h)
    ref_mol.SetProp("_Name", "ref")
    w = Chem.SDWriter(str(reffile))
    w.write(ref_mol)
    w.close()

    # Build probe as deep copy, then translate by 10 Å
    probe = copy.deepcopy(ref_mol)
    conf = probe.GetConformer()
    for i in range(probe.GetNumAtoms()):
        pos = conf.GetAtomPosition(i)
        conf.SetAtomPosition(i, (pos.x + 10, pos.y, pos.z))
    probe.SetProp("_Name", "probe")
    w = Chem.SDWriter(str(infile))
    w.write(probe)
    w.close()

    result = subprocess.run(
        [sys.executable, str(ALIGN_SCRIPT),
         "-in", str(infile), "-out", str(outfile), "-ref", str(reffile),
         "-rmsdTag", "RMSD"],
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    mols = [m for m in Chem.SDMolSupplier(str(outfile), removeHs=False) if m]
    assert len(mols) == 1
    assert float(mols[0].GetProp("RMSD")) < 0.1


def test_output_original_preserves_coordinates(tmp_path):
    """In 'original' mode the probe coordinates are unchanged."""
    infile  = tmp_path / "in.sdf"
    reffile = tmp_path / "ref.sdf"
    outfile = tmp_path / "out.sdf"

    ref = Chem.MolFromSmiles("c1ccccc1")
    mol_h = Chem.AddHs(ref)
    AllChem.EmbedMolecule(mol_h, AllChem.ETKDGv3())
    ref_mol = Chem.RemoveHs(mol_h)
    ref_mol.SetProp("_Name", "ref")
    w = Chem.SDWriter(str(reffile))
    w.write(ref_mol)
    w.close()

    probe = copy.deepcopy(ref_mol)
    conf = probe.GetConformer()
    for i in range(probe.GetNumAtoms()):
        pos = conf.GetAtomPosition(i)
        conf.SetAtomPosition(i, (pos.x + 5, pos.y, pos.z))
    probe.SetProp("_Name", "probe")
    orig_coords = _get_coords(probe)
    w = Chem.SDWriter(str(infile))
    w.write(probe)
    w.close()

    result = subprocess.run(
        [sys.executable, str(ALIGN_SCRIPT),
         "-in", str(infile), "-out", str(outfile), "-ref", str(reffile),
         "-rmsdTag", "RMSD", "-outputMol", "original"],
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    mols = [m for m in Chem.SDMolSupplier(str(outfile), removeHs=False) if m]
    assert len(mols) == 1
    out_coords = _get_coords(mols[0])
    for (ox, oy, oz), (ix, iy, iz) in zip(out_coords, orig_coords):
        assert abs(ox - ix) < 0.01
        assert abs(oy - iy) < 0.01
        assert abs(oz - iz) < 0.01
    # RMSD tag should still reflect the alignment quality
    assert mols[0].HasProp("RMSD")


# ── doNotOptimize ─────────────────────────────────────────────────────────────

def test_do_not_optimize_does_not_move_molecule(tmp_path):
    """With -doNotOptimize the probe coordinates are unchanged."""
    infile  = tmp_path / "in.sdf"
    reffile = tmp_path / "ref.sdf"
    outfile = tmp_path / "out.sdf"

    ref = Chem.MolFromSmiles("c1ccccc1")
    mol_h = Chem.AddHs(ref)
    AllChem.EmbedMolecule(mol_h, AllChem.ETKDGv3())
    ref_mol = Chem.RemoveHs(mol_h)
    ref_mol.SetProp("_Name", "ref")
    w = Chem.SDWriter(str(reffile))
    w.write(ref_mol)
    w.close()

    probe = copy.deepcopy(ref_mol)
    probe.SetProp("_Name", "probe")
    orig_coords = _get_coords(probe)
    w = Chem.SDWriter(str(infile))
    w.write(probe)
    w.close()

    result = subprocess.run(
        [sys.executable, str(ALIGN_SCRIPT),
         "-in", str(infile), "-out", str(outfile), "-ref", str(reffile),
         "-rmsdTag", "RMSD", "-doNotOptimize"],
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    mols = [m for m in Chem.SDMolSupplier(str(outfile), removeHs=False) if m]
    assert len(mols) == 1
    out_coords = _get_coords(mols[0])
    for (ox, oy, oz), (ix, iy, iz) in zip(out_coords, orig_coords):
        assert abs(ox - ix) < 0.01


# ── method options ────────────────────────────────────────────────────────────

def test_method_mcs_self_alignment(tmp_path):
    """MCS method: self-alignment gives near-zero RMSD."""
    result, mols = _run_align(tmp_path, [("benzene", "c1ccccc1")],
                               [("benzene", "c1ccccc1")],
                               "-method", "mcs", "-rmsdTag", "RMSD")
    assert result.returncode == 0, result.stderr
    assert float(mols[0].GetProp("RMSD")) < 0.1


def test_method_sss_self_alignment(tmp_path):
    """SSS method: self-alignment gives near-zero RMSD."""
    result, mols = _run_align(tmp_path, [("benzene", "c1ccccc1")],
                               [("benzene", "c1ccccc1")],
                               "-method", "sss", "-rmsdTag", "RMSD")
    assert result.returncode == 0, result.stderr
    assert float(mols[0].GetProp("RMSD")) < 0.1


def test_method_sss_substructure_match(tmp_path):
    """SSS method: toluene aligned to benzene ref writes a valid output."""
    result, mols = _run_align(tmp_path, [("toluene", "Cc1ccccc1")],
                               [("benzene", "c1ccccc1")],
                               "-method", "sss", "-rmsdTag", "RMSD")
    assert result.returncode == 0, result.stderr
    assert len(mols) == 1
    assert mols[0].HasProp("RMSD")
    assert float(mols[0].GetProp("RMSD")) >= 0


def test_method_fss_self_alignment(tmp_path):
    """FSS method: self-alignment gives near-zero RMSD."""
    result, mols = _run_align(tmp_path, [("benzene", "c1ccccc1")],
                               [("benzene", "c1ccccc1")],
                               "-method", "fss", "-rmsdTag", "RMSD")
    assert result.returncode == 0, result.stderr
    assert len(mols) == 1
    assert float(mols[0].GetProp("RMSD")) < 0.1


def test_method_fss_different_atom_count_no_rmsd(tmp_path):
    """FSS method: when atom counts differ, no RMSD tag is written."""
    result, mols = _run_align(tmp_path, [("toluene", "Cc1ccccc1")],
                               [("benzene", "c1ccccc1")],
                               "-method", "fss", "-rmsdTag", "RMSD")
    assert result.returncode == 0, result.stderr
    assert len(mols) == 1
    assert not mols[0].HasProp("RMSD")


def test_method_clique_self_alignment(tmp_path):
    """Clique method: self-alignment gives near-zero RMSD."""
    result, mols = _run_align(tmp_path, [("naphthalene", "c1ccc2ccccc2c1")],
                               [("naphthalene", "c1ccc2ccccc2c1")],
                               "-method", "clique", "-rmsdTag", "RMSD")
    assert result.returncode == 0, result.stderr
    assert len(mols) == 1
    assert float(mols[0].GetProp("RMSD")) < 0.1


# ── FSS error handling ────────────────────────────────────────────────────────

def test_fss_atom_deviation_tag_exits_nonzero(tmp_path):
    """-method fss combined with -atomDeviationTag causes a non-zero exit."""
    result, _ = _run_align(tmp_path, [("benzene", "c1ccccc1")],
                            [("benzene", "c1ccccc1")],
                            "-method", "fss", "-atomDeviationTag", "Devs")
    assert result.returncode != 0


def test_fss_atom_map_tags_exits_nonzero(tmp_path):
    """-method fss combined with -atomMapTags causes a non-zero exit."""
    result, _ = _run_align(tmp_path, [("benzene", "c1ccccc1")],
                            [("benzene", "c1ccccc1")],
                            "-method", "fss", "-atomMapTags", "SomeTag")
    assert result.returncode != 0


def test_atom_map_tags_without_ref_exits_nonzero(tmp_path):
    """-atomMapTags without -ref causes a non-zero exit."""
    infile  = tmp_path / "in.sdf"
    outfile = tmp_path / "out.sdf"
    _write_sdf_3d(infile, [("benzene", "c1ccccc1")])
    result = subprocess.run(
        [sys.executable, str(ALIGN_SCRIPT),
         "-in", str(infile), "-out", str(outfile), "-atomMapTags", "SomeTag"],
        capture_output=True, text=True,
    )
    assert result.returncode != 0


# ── atomDeviationTag ──────────────────────────────────────────────────────────

def test_atom_deviation_tag_written(tmp_path):
    """-atomDeviationTag causes a comma-separated per-atom distance tag."""
    result, mols = _run_align(tmp_path, [("benzene", "c1ccccc1")],
                               [("benzene", "c1ccccc1")],
                               "-atomDeviationTag", "Devs")
    assert result.returncode == 0, result.stderr
    assert mols[0].HasProp("Devs")
    vals_str = mols[0].GetProp("Devs")
    vals = vals_str.split(",")
    assert len(vals) == _heavy_atom_count(mols[0])


def test_atom_deviation_length_equals_atom_count(tmp_path):
    """atomDeviationTag value has one entry per heavy atom."""
    result, mols = _run_align(tmp_path, [("toluene", "Cc1ccccc1")],
                               [("benzene", "c1ccccc1")],
                               "-atomDeviationTag", "Devs")
    assert result.returncode == 0, result.stderr
    vals = mols[0].GetProp("Devs").split(",")
    assert len(vals) == _heavy_atom_count(mols[0])


# ── atomMapTags ───────────────────────────────────────────────────────────────

def test_atom_map_tags_transferred(tmp_path):
    """Per-atom tag values from the ref are remapped to matched probe atoms."""
    infile  = tmp_path / "in.sdf"
    reffile = tmp_path / "ref.sdf"
    outfile = tmp_path / "out.sdf"

    # Build benzene ref with per-atom AtomType tag
    ref = Chem.MolFromSmiles("c1ccccc1")
    mol_h = Chem.AddHs(ref)
    AllChem.EmbedMolecule(mol_h, AllChem.ETKDGv3())
    ref_mol = Chem.RemoveHs(mol_h)
    ref_mol.SetProp("_Name", "ref")
    n_heavy = ref_mol.GetNumAtoms()
    ref_mol.SetProp("AtomType", ",".join([f"C{i}" for i in range(n_heavy)]))
    w = Chem.SDWriter(str(reffile))
    w.write(ref_mol)
    w.close()

    # Same molecule as probe (deep copy)
    probe = copy.deepcopy(ref_mol)
    probe.ClearProp("AtomType")
    probe.SetProp("_Name", "probe")
    w = Chem.SDWriter(str(infile))
    w.write(probe)
    w.close()

    result = subprocess.run(
        [sys.executable, str(ALIGN_SCRIPT),
         "-in", str(infile), "-out", str(outfile),
         "-ref", str(reffile), "-atomMapTags", "AtomType"],
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    mols = [m for m in Chem.SDMolSupplier(str(outfile), removeHs=False) if m]
    assert len(mols) == 1
    assert mols[0].HasProp("AtomType")
    vals = mols[0].GetProp("AtomType").split(",")
    assert len(vals) == n_heavy
    # All values should be non-empty for a perfect self-alignment
    assert all(v for v in vals)


# ── atomMatch options ─────────────────────────────────────────────────────────

def test_atom_match_none_allows_cross_element_mcs(tmp_path):
    """atomMatch=none lets dissimilar elements form an MCS match."""
    # Benzene (C6) vs pyridine (C5N): with atomMatch=none both have 6 atoms in MCS
    result, mols = _run_align(tmp_path, [("pyridine", "c1ccncc1")],
                               [("benzene", "c1ccccc1")],
                               "-atomMatch", "none", "-rmsdTag", "RMSD")
    assert result.returncode == 0, result.stderr
    assert len(mols) == 1
    # With element-agnostic matching we expect a larger (or equal) MCS
    assert mols[0].HasProp("AlignSize")
    assert int(mols[0].GetProp("AlignSize")) >= 5


def test_bond_match_none_runs_successfully(tmp_path):
    """bondMatch=none runs without error."""
    result, mols = _run_align(tmp_path, [("toluene", "Cc1ccccc1")],
                               [("benzene", "c1ccccc1")],
                               "-bondMatch", "none", "-rmsdTag", "RMSD")
    assert result.returncode == 0, result.stderr
    assert len(mols) == 1


# ── multiple references ───────────────────────────────────────────────────────

def test_multiple_refs_best_rmsd_selected(tmp_path):
    """When multiple refs are provided, the one with lowest RMSD is used."""
    infile  = tmp_path / "in.sdf"
    reffile = tmp_path / "ref.sdf"
    outfile = tmp_path / "out.sdf"

    # ref1 = naphthalene (matches probe partially), ref2 = benzene (full match)
    ref1 = Chem.MolFromSmiles("c1ccc2ccccc2c1")
    ref2 = Chem.MolFromSmiles("c1ccccc1")
    for mol in [ref1, ref2]:
        mol_h = Chem.AddHs(mol)
        AllChem.EmbedMolecule(mol_h, AllChem.ETKDGv3())
        mol = Chem.RemoveHs(mol_h)
    w = Chem.SDWriter(str(reffile))
    for smi, name in [("c1ccc2ccccc2c1", "naphthalene"), ("c1ccccc1", "benzene")]:
        mol = Chem.MolFromSmiles(smi)
        mol_h = Chem.AddHs(mol)
        AllChem.EmbedMolecule(mol_h, AllChem.ETKDGv3())
        mol_out = Chem.RemoveHs(mol_h)
        mol_out.SetProp("_Name", name)
        w.write(mol_out)
    w.close()

    # Probe = benzene
    probe = Chem.MolFromSmiles("c1ccccc1")
    mol_h = Chem.AddHs(probe)
    AllChem.EmbedMolecule(mol_h, AllChem.ETKDGv3())
    probe_out = Chem.RemoveHs(mol_h)
    probe_out.SetProp("_Name", "benzene_probe")
    w = Chem.SDWriter(str(infile))
    w.write(probe_out)
    w.close()

    result = subprocess.run(
        [sys.executable, str(ALIGN_SCRIPT),
         "-in", str(infile), "-out", str(outfile),
         "-ref", str(reffile), "-rmsdTag", "RMSD"],
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    mols = [m for m in Chem.SDMolSupplier(str(outfile), removeHs=False) if m]
    assert len(mols) == 1
    assert mols[0].HasProp("RMSD")
    assert float(mols[0].GetProp("RMSD")) < 0.5


# ── no-match behaviour ────────────────────────────────────────────────────────

def test_no_match_molecule_still_written(tmp_path):
    """A molecule with no substructure match is still written to output."""
    result, mols = _run_align(
        tmp_path,
        [("ethane", "CC")],          # probe: no benzene ring
        [("benzene", "c1ccccc1")],   # ref
        "-method", "sss",
    )
    assert result.returncode == 0, result.stderr
    assert len(mols) == 1


def test_no_match_no_rmsd_tag(tmp_path):
    """A molecule with no match does not get an RMSD tag."""
    result, mols = _run_align(
        tmp_path,
        [("ethane", "CC")],
        [("benzene", "c1ccccc1")],
        "-method", "sss",
        "-rmsdTag", "RMSD",
    )
    assert result.returncode == 0, result.stderr
    assert not mols[0].HasProp("RMSD")


# ── SD tag preservation ───────────────────────────────────────────────────────

def test_existing_sd_tags_preserved(tmp_path):
    """Pre-existing SD tags on input molecules pass through unchanged."""
    result, mols = _run_align(
        tmp_path,
        [("toluene", "Cc1ccccc1", {"IC50": "1.5", "Series": "A"})],
        [("benzene", "c1ccccc1")],
    )
    assert result.returncode == 0, result.stderr
    assert mols[0].GetProp("IC50") == "1.5"
    assert mols[0].GetProp("Series") == "A"


# ── mirror flag ───────────────────────────────────────────────────────────────

def test_mirror_flag_runs_successfully(tmp_path):
    """-mirror flag runs without error on an achiral molecule."""
    result, mols = _run_align(tmp_path, [("benzene", "c1ccccc1")],
                               [("benzene", "c1ccccc1")],
                               "-mirror", "-rmsdTag", "RMSD")
    assert result.returncode == 0, result.stderr
    assert len(mols) == 1
    assert float(mols[0].GetProp("RMSD")) < 0.1


def test_mirror_gives_low_rmsd_for_mirrored_probe(tmp_path):
    """-mirror achieves low RMSD when the probe is a mirror image of the ref."""
    infile  = tmp_path / "in.sdf"
    reffile = tmp_path / "ref.sdf"
    outfile = tmp_path / "out.sdf"

    ref = Chem.MolFromSmiles("c1ccccc1")
    mol_h = Chem.AddHs(ref)
    AllChem.EmbedMolecule(mol_h, AllChem.ETKDGv3())
    ref_mol = Chem.RemoveHs(mol_h)
    ref_mol.SetProp("_Name", "ref")
    w = Chem.SDWriter(str(reffile))
    w.write(ref_mol)
    w.close()

    # Mirror the ref to create probe
    probe = copy.deepcopy(ref_mol)
    conf = probe.GetConformer()
    for i in range(probe.GetNumAtoms()):
        pos = conf.GetAtomPosition(i)
        conf.SetAtomPosition(i, (-pos.x, pos.y, pos.z))
    probe.SetProp("_Name", "mirror_probe")
    w = Chem.SDWriter(str(infile))
    w.write(probe)
    w.close()

    result = subprocess.run(
        [sys.executable, str(ALIGN_SCRIPT),
         "-in", str(infile), "-out", str(outfile),
         "-ref", str(reffile), "-mirror", "-rmsdTag", "RMSD"],
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    mols = [m for m in Chem.SDMolSupplier(str(outfile), removeHs=False) if m]
    assert len(mols) == 1
    assert float(mols[0].GetProp("RMSD")) < 0.1
