#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 JW Feng
#
# Ported from sdf2DAlign.java in chemalot, https://github.com/chemalot/chemalot
# Copyright 2008-2015 Genentech Inc., Apache License 2.0
# (see LICENSES/Apache-2.0.txt).
# Modified 2026: rewritten in Python with RDKit. See NOTICE.
"""Align 2D coordinates of SDF molecules to substructure templates.

Usage:
    sdf_2d_align.py -in FILE -out FILE -templates FILE_OR_SMARTS [-reset] [-debug]

Templates may be an SDF file (one or more mol blocks) or a SMARTS pattern string.
When a SMARTS is given, 2D coordinates are auto-generated from the pattern topology.
The first template that matches each molecule is used; remaining templates are skipped.
Molecules with no match are written with independently generated 2D coordinates.

Use '.sdf' as -in to read from stdin; '.sdf' as -out to write to stdout.
"""

import argparse
import math
import os
import sys

from rdkit import Chem
from rdkit.Chem import rdDepictor


def _rmsd_2d(mol, ref, atom_map):
    """2D RMSD between matched atom pairs given as (ref_idx, mol_idx) tuples."""
    conf = mol.GetConformer()
    ref_conf = ref.GetConformer()
    sq_sum = sum(
        (conf.GetAtomPosition(mi).x - ref_conf.GetAtomPosition(ri).x) ** 2 +
        (conf.GetAtomPosition(mi).y - ref_conf.GetAtomPosition(ri).y) ** 2
        for ri, mi in atom_map
    )
    return math.sqrt(sq_sum / len(atom_map))


def _load_templates_from_file(path):
    templates = []
    for mol in Chem.SDMolSupplier(path, removeHs=True):
        if mol is None:
            continue
        if not mol.GetNumConformers() or mol.GetConformer().Is3D():
            rdDepictor.Compute2DCoords(mol)
        name = mol.GetProp("_Name") if mol.HasProp("_Name") else ""
        smi = Chem.MolToSmiles(mol)
        print(f"Reading template molecule '{name}' with SMILES: {smi}", file=sys.stderr)
        templates.append((mol, name))
    return templates


def _load_templates_from_smarts(smarts):
    qmol = Chem.MolFromSmarts(smarts)
    if qmol is None:
        print(f"Error: invalid SMARTS: {smarts}", file=sys.stderr)
        sys.exit(1)
    rwmol = Chem.RWMol(qmol)
    rdDepictor.Compute2DCoords(rwmol)
    label = smarts if len(smarts) <= 60 else smarts[:57] + "..."
    print(f"Generated 2D template from SMARTS: {label}", file=sys.stderr)
    return [(rwmol.GetMol(), smarts)]


def load_templates(source):
    """Load templates from an SDF file path or a SMARTS string."""
    if os.path.isfile(source):
        return _load_templates_from_file(source)
    return _load_templates_from_smarts(source)


def _has_valid_2d(mol):
    """Return True if mol has a 2D conformer with at least one non-zero atom position."""
    if not mol.GetNumConformers():
        return False
    conf = mol.GetConformer()
    if conf.Is3D():
        return False
    return any(
        abs(conf.GetAtomPosition(i).x) > 1e-4 or abs(conf.GetAtomPosition(i).y) > 1e-4
        for i in range(mol.GetNumAtoms())
    )


def align_mol(mol, templates, reset_coords, debug):
    """Align mol's 2D depiction to the first matching template.

    Returns True if a template matched, False otherwise.
    When reset_coords is True, fresh 2D coordinates are generated before
    attempting alignment, mirroring the Java OEPrepareDepiction(clearCoords=True)
    behaviour. When False, existing valid 2D coords are preserved for unmatched
    molecules; matched molecules always get new coords from
    GenerateDepictionMatching2DStructure.
    """
    if reset_coords:
        rdDepictor.Compute2DCoords(mol)

    for tmpl, tmpl_name in templates:
        match = mol.GetSubstructMatch(tmpl)
        if not match:
            continue
        atom_map = [(i, match[i]) for i in range(len(match))]
        try:
            rdDepictor.GenerateDepictionMatching2DStructure(mol, tmpl, atom_map)
        except Exception as exc:
            if debug:
                name = mol.GetProp("_Name") if mol.HasProp("_Name") else ""
                print(f"Alignment error for '{name}': {exc}", file=sys.stderr)
            continue
        if debug:
            rmsd = _rmsd_2d(mol, tmpl, atom_map)
            smi = Chem.MolToSmiles(mol)
            print(f"{smi} matched '{tmpl_name}' with {rmsd:.6f}rmsd", file=sys.stderr)
        return True

    if not _has_valid_2d(mol):
        rdDepictor.Compute2DCoords(mol)
    if debug:
        name = mol.GetProp("_Name") if mol.HasProp("_Name") else ""
        smi = Chem.MolToSmiles(mol)
        print(f"No substructure match for {name}: {smi}", file=sys.stderr)
    return False


def main():
    parser = argparse.ArgumentParser(
        description=(
            "sdf_2d_align: Align 2D depiction coordinates to substructure templates.\n"
            "Templates may be an SDF file or a SMARTS pattern string.\n"
            "The first matching template is used; remaining templates are skipped.\n"
            "When a SMARTS is given, 2D coordinates are auto-generated."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("-in",        dest="infile",    required=True,
                        help="Input SDF file ('.sdf' for stdin)")
    parser.add_argument("-out",       dest="outfile",   required=True,
                        help="Output SDF file ('.sdf' for stdout)")
    parser.add_argument("-templates", dest="templates", required=True,
                        help="Template SDF file path or SMARTS pattern string")
    parser.add_argument("-reset",     action="store_true",
                        help="Clear existing 2D coords and regenerate before aligning")
    parser.add_argument("-debug",     action="store_true",
                        help="Print debug output to stderr")
    args = parser.parse_args()

    templates = load_templates(args.templates)
    if not templates:
        print("Error: no valid templates loaded.", file=sys.stderr)
        sys.exit(1)

    if args.infile == ".sdf":
        supplier = Chem.ForwardSDMolSupplier(sys.stdin.buffer, removeHs=False)
    else:
        supplier = Chem.ForwardSDMolSupplier(open(args.infile, "rb"), removeHs=False)

    writer = Chem.SDWriter(sys.stdout if args.outfile == ".sdf" else args.outfile)

    for mol in supplier:
        if mol is None:
            continue
        align_mol(mol, templates, args.reset, args.debug)
        writer.write(mol)

    writer.close()


if __name__ == "__main__":
    main()
