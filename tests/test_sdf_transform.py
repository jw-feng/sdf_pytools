"""Pytest functional tests for sdf_transform.py."""

import subprocess
import sys
from pathlib import Path

import pytest
from rdkit import Chem

from conftest import SCRIPT

# ── helpers ───────────────────────────────────────────────────────────────────

def canonical(smi):
    return Chem.MolToSmiles(Chem.MolFromSmiles(smi))


def read_sdf(path):
    return [m for m in Chem.SDMolSupplier(str(path)) if m is not None]


# ── test data ─────────────────────────────────────────────────────────────────
# (test_id, input_smiles, flag, expected_smiles)

DEPROTECT_CASES = [
    # alcohol / phenol
    ("TMS-ether",        "CCO[Si](C)(C)C",                 "-deprotect_tms_ether",       "CCO"),
    ("TBS-ether",        "CCO[Si](C)(C)C(C)(C)C",          "-deprotect_tbs_ether",       "CCO"),
    ("MOM-ether",        "CCCOCOC",                        "-deprotect_mom_ether",       "CCCO"),
    ("Bn-ether",         "CCCOCc1ccccc1",                  "-deprotect_bn_ether",        "CCCO"),
    ("PMB-ether",        "CCCOCc1ccc(OC)cc1",              "-deprotect_pmb_ether",       "CCCO"),
    ("Ac-ester",         "CCCOC(=O)C",                     "-deprotect_ac_ester",        "CCCO"),
    ("THP-ether",        "CCCOC1CCCCO1",                   "-deprotect_thp_ether",       "CCCO"),
    # phenol — verifies [#6:1] matches aromatic C, not just aliphatic
    ("Phenol-Bn",        "c1ccc(OCc2ccccc2)cc1",           "-deprotect_bn_ether",        "Oc1ccccc1"),
    ("Phenol-TBS",       "O([Si](C)(C)C(C)(C)C)c1ccccc1", "-deprotect_tbs_ether",       "Oc1ccccc1"),
    ("Phenol-Ac",        "CC(=O)Oc1ccccc1",                "-deprotect_ac_ester",        "Oc1ccccc1"),
    # amine (aliphatic N)
    ("Boc-amine",        "CC(C)(C)OC(=O)NCCC",             "-deprotect_boc",             "CCCN"),
    ("Cbz-amine",        "CCNC(=O)OCc1ccccc1",             "-deprotect_cbz",             "CCN"),
    ("Fmoc-amine",       "CNC(=O)OCC1c2ccccc2-c2ccccc21",  "-deprotect_fmoc",            "CN"),
    ("Ts-amine",         "CCNS(=O)(=O)c1ccc(C)cc1",        "-deprotect_ts_amine",        "CCN"),
    ("Ac-amide",         "CCNC(=O)C",                      "-deprotect_ac_amide",        "CCN"),
    # aromatic N-H — verifies [n:1]>>[nH:1] variant handles kekulization
    ("Boc-pyrrole",      "CC(C)(C)OC(=O)n1cccc1",          "-deprotect_boc",             "c1cc[nH]c1"),
    ("Ts-pyrrole",       "O=S(=O)(n1cccc1)c1ccc(C)cc1",    "-deprotect_ts_amine",        "c1cc[nH]c1"),
    # carboxylic acid
    ("Methyl-ester",     "CC(=O)OC",                       "-deprotect_methyl_ester",    "CC(=O)O"),
    ("Ethyl-ester",      "CC(=O)OCC",                      "-deprotect_ethyl_ester",     "CC(=O)O"),
    ("tBu-ester",        "CC(=O)OC(C)(C)C",                "-deprotect_tbu_ester",       "CC(=O)O"),
    ("Bn-ester",         "CC(=O)OCc1ccccc1",               "-deprotect_bn_ester",        "CC(=O)O"),
    # aldehyde / ketone
    ("Aldehyde-acetal",  "CC1OCCO1",                       "-deprotect_aldehyde_acetal", "CC=O"),
    ("Ketone-ketal",     "C1CCC2(CC1)OCCO2",               "-deprotect_ketone_ketal",    "O=C1CCCCC1"),
    ("Acetonide-diol",   "CC1(C)OCCO1",                    "-deprotect_acetonide",       "OCCO"),
    ("TMS-enol",         "CC(=C)O[Si](C)(C)C",             "-deprotect_tms_enol",        "CC(C)=O"),
]


# ── parametrized deprotection tests ───────────────────────────────────────────

@pytest.mark.parametrize(
    "input_smi,flag,expected_smi",
    [(smi, flag, exp) for _, smi, flag, exp in DEPROTECT_CASES],
    ids=[case[0] for case in DEPROTECT_CASES],
)
def test_deprotect(transform, input_smi, flag, expected_smi):
    result, outfile = transform([("mol", input_smi)], flag)
    assert result.returncode == 0, result.stderr
    mols = read_sdf(outfile)
    assert len(mols) == 1
    assert Chem.MolToSmiles(mols[0]) == canonical(expected_smi)


# ── convergence / -deprotect_all ──────────────────────────────────────────────

def test_deprotect_all_removes_multiple_groups(transform):
    """A molecule with both Boc and Bn ether must be fully deprotected."""
    result, outfile = transform(
        [("multi", "CC(C)(C)OC(=O)NCCOCc1ccccc1")],
        "-deprotect_all",
    )
    assert result.returncode == 0, result.stderr
    mols = read_sdf(outfile)
    assert Chem.MolToSmiles(mols[0]) == canonical("NCCO")


def test_deprotect_all_iterates_to_convergence(transform):
    """Two identical protecting groups on the same molecule must both be removed."""
    result, outfile = transform(
        [("di-boc", "CC(C)(C)OC(=O)N(CCC)C(=O)OC(C)(C)C")],
        "-deprotect_all",
    )
    assert result.returncode == 0, result.stderr
    mols = read_sdf(outfile)
    assert Chem.MolToSmiles(mols[0]) == canonical("CCCN")


# ── passthrough / negative tests ──────────────────────────────────────────────

def test_unprotected_molecule_unchanged(transform):
    """A molecule with no protecting groups should pass through unchanged."""
    smi = "CCCN"
    result, outfile = transform([("propylamine", smi)], "-deprotect_all")
    assert result.returncode == 0, result.stderr
    mols = read_sdf(outfile)
    assert Chem.MolToSmiles(mols[0]) == canonical(smi)


def test_no_transformation_flag_exits_nonzero(transform):
    """Calling without any transformation flag must exit non-zero."""
    result, _ = transform([("dummy", "CCCN")])
    assert result.returncode != 0


# ── -rxn_smarts ───────────────────────────────────────────────────────────────

def test_rxn_smarts_applies_custom_reaction(transform):
    """-rxn_smarts accepts a user SMARTS and applies it to convergence."""
    result, outfile = transform(
        [("boc", "CC(C)(C)OC(=O)NCCC")],
        "-rxn_smarts", "[#7:1]C(=O)OC(C)(C)C>>[#7:1]",
    )
    assert result.returncode == 0, result.stderr
    mols = read_sdf(outfile)
    assert Chem.MolToSmiles(mols[0]) == canonical("CCCN")


def test_rxn_smarts_invalid_string_exits_nonzero(transform):
    """An unparseable -rxn_smarts string must cause a non-zero exit."""
    result, _ = transform([("mol", "CCCN")], "-rxn_smarts", "not_valid_smarts")
    assert result.returncode != 0


# ── SD properties ─────────────────────────────────────────────────────────────

def test_sd_properties_preserved(tmp_path):
    """All SD data tags on the input mol must survive the transformation."""
    infile = tmp_path / "in.sdf"
    outfile = tmp_path / "out.sdf"

    mol = Chem.MolFromSmiles("CC(C)(C)OC(=O)NCCC")
    mol.SetProp("_Name", "boc_mol")
    mol.SetProp("activity", "3.14")
    mol.SetProp("series", "A")
    writer = Chem.SDWriter(str(infile))
    writer.write(mol)
    writer.close()

    subprocess.run(
        [sys.executable, str(SCRIPT),
         "-in", str(infile), "-out", str(outfile), "-deprotect_boc"],
        check=True,
    )

    out_mol = next(iter(Chem.SDMolSupplier(str(outfile))))
    assert out_mol.GetProp("_Name") == "boc_mol"
    assert out_mol.GetProp("activity") == "3.14"
    assert out_mol.GetProp("series") == "A"


@pytest.mark.parametrize("smiles", ["CC(C)(C)OC(=O)NCCC", "CCO"],
                         ids=["transformed", "unchanged"])
def test_sd_property_text_unchanged(transform, smiles):
    """Number-like tag values must keep their exact text."""
    props = {"ID": "00123", "Batch": "1E5", "Score": "10.10",
             "Big": "12345678901234567", "Dot": "5."}
    result, outfile = transform([("m", smiles, props)], "-deprotect_boc")
    assert result.returncode == 0, result.stderr
    mol = read_sdf(outfile)[0]
    assert {k: mol.GetProp(k) for k in mol.GetPropNames()} == props


def test_mol_name_preserved(transform):
    """Molecule name (_Name) must carry through even when the structure changes."""
    result, outfile = transform([("my_compound", "CC(C)(C)OC(=O)NCCC")], "-deprotect_boc")
    assert result.returncode == 0, result.stderr
    mols = read_sdf(outfile)
    assert mols[0].GetProp("_Name") == "my_compound"


# ── hydrogen handling ─────────────────────────────────────────────────────────

def test_make_h_explicit_does_not_block_reaction(transform):
    """-makeHExplicit: deprotection should still succeed."""
    result, outfile = transform(
        [("boc", "CC(C)(C)OC(=O)NCCC")],
        "-deprotect_boc", "-makeHExplicit",
    )
    assert result.returncode == 0, result.stderr
    mols = Chem.SDMolSupplier(str(outfile), removeHs=True)
    m = next((m for m in mols if m is not None), None)
    assert m is not None
    assert Chem.MolToSmiles(m) == canonical("CCCN")


def test_make_h_explicit_gives_hydrogens_coordinates(transform):
    """Added hydrogens must be placed next to their heavy atom, not at the origin."""
    result, outfile = transform([("ethanol", "CCO")], "-makeHExplicit", "-deprotect_boc")
    mols = list(Chem.SDMolSupplier(str(outfile), removeHs=False))
    assert result.returncode == 0, result.stderr
    mol = mols[0]
    conf = mol.GetConformer()
    h_atoms = [a for a in mol.GetAtoms() if a.GetAtomicNum() == 1]
    assert len(h_atoms) == 6
    for atom in h_atoms:
        parent = atom.GetNeighbors()[0].GetIdx()
        dist = conf.GetAtomPosition(atom.GetIdx()).Distance(conf.GetAtomPosition(parent))
        assert 0.8 < dist < 1.3


def test_make_h_implicit_does_not_block_reaction(transform):
    """-makeHImplicit: deprotection should still succeed."""
    result, outfile = transform(
        [("boc", "CC(C)(C)OC(=O)NCCC")],
        "-deprotect_boc", "-makeHImplicit",
    )
    assert result.returncode == 0, result.stderr
    mols = read_sdf(outfile)
    assert Chem.MolToSmiles(mols[0]) == canonical("CCCN")


# ── batch / multi-molecule input ──────────────────────────────────────────────

def test_multiple_molecules_all_transformed(transform):
    """Each molecule in a multi-record SDF should be independently transformed."""
    result, outfile = transform(
        [
            ("boc1", "CC(C)(C)OC(=O)NCCC"),
            ("boc2", "CC(C)(C)OC(=O)NCC"),
        ],
        "-deprotect_boc",
    )
    assert result.returncode == 0, result.stderr
    mols = read_sdf(outfile)
    assert len(mols) == 2
    assert Chem.MolToSmiles(mols[0]) == canonical("CCCN")
    assert Chem.MolToSmiles(mols[1]) == canonical("CCN")


def test_mixed_batch_only_matching_transformed(transform):
    """In a mixed batch, only molecules with the target PG should change."""
    result, outfile = transform(
        [
            ("boc",       "CC(C)(C)OC(=O)NCCC"),  # has Boc → should change
            ("no_pg",     "CCCN"),                  # no PG → unchanged
        ],
        "-deprotect_boc",
    )
    assert result.returncode == 0, result.stderr
    mols = read_sdf(outfile)
    assert len(mols) == 2
    assert Chem.MolToSmiles(mols[0]) == canonical("CCCN")
    assert Chem.MolToSmiles(mols[1]) == canonical("CCCN")
