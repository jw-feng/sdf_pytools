import subprocess
import sys
from pathlib import Path

import pytest
from rdkit import Chem

SCRIPT        = Path(__file__).resolve().parent.parent / "src" / "sdf_transform.py"
SORTER_SCRIPT = Path(__file__).resolve().parent.parent / "src" / "sdf_sorter.py"
MERGER_SCRIPT = Path(__file__).resolve().parent.parent / "src" / "sdf_sdf_merger.py"
GREP_SCRIPT   = Path(__file__).resolve().parent.parent / "src" / "sdf_smarts_grep.py"
SDF2TAB_SCRIPT = Path(__file__).resolve().parent.parent / "src" / "sdf2tab.py"
TAB2SDF_SCRIPT = Path(__file__).resolve().parent.parent / "src" / "tab2sdf.py"
ALIGN_SCRIPT  = Path(__file__).resolve().parent.parent / "src" / "sdf_2d_align.py"
TAB_MERGER_SCRIPT = Path(__file__).resolve().parent.parent / "src" / "sdf_tab_merger.py"
TAG_TOOL_SCRIPT = Path(__file__).resolve().parent.parent / "src" / "sdf_tag_tool.py"


def _write_sdf(path, mols):
    """Write mols to an SDF file.

    Each entry is (name, smiles) or (name, smiles, {tag: value, ...}).
    """
    writer = Chem.SDWriter(str(path))
    for entry in mols:
        name, smi = entry[0], entry[1]
        props = entry[2] if len(entry) > 2 else {}
        mol = Chem.MolFromSmiles(smi)
        mol.SetProp("_Name", name)
        for k, v in props.items():
            mol.SetProp(k, str(v))
        writer.write(mol)
    writer.close()


@pytest.fixture
def transform(tmp_path):
    """Run sdf_transform.py on a list of (name, smiles[, props]) tuples.

    Returns (CompletedProcess, Path to output SDF).
    """
    def _run(input_mols, *args):
        infile = tmp_path / "in.sdf"
        outfile = tmp_path / "out.sdf"
        _write_sdf(infile, input_mols)
        result = subprocess.run(
            [sys.executable, str(SCRIPT),
             "-in", str(infile), "-out", str(outfile), *args],
            capture_output=True, text=True,
        )
        return result, outfile
    return _run


@pytest.fixture
def sort(tmp_path):
    """Run sdf_sorter.py on a list of (name, smiles[, props]) tuples.

    Returns (CompletedProcess, list of output Mol objects in output order).
    """
    def _run(input_mols, *args):
        infile = tmp_path / "in.sdf"
        outfile = tmp_path / "out.sdf"
        _write_sdf(infile, input_mols)
        result = subprocess.run(
            [sys.executable, str(SORTER_SCRIPT),
             "-in", str(infile), "-out", str(outfile), *args],
            capture_output=True, text=True,
        )
        out_mols = []
        if outfile.exists():
            out_mols = [m for m in Chem.SDMolSupplier(str(outfile), removeHs=False)
                        if m is not None]
        return result, out_mols
    return _run
