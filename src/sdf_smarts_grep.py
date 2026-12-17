#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 JW Feng
#
# Ported from SdfSmartsGrep.java in autocorrelator (GPL-3.0),
# https://github.com/chemalot/autocorrelator
# Modified 2026: rewritten in Python with RDKit. See NOTICE.
"""Filter an SDF file by a SMARTS substructure pattern.

Usage:
    sdf_smarts_grep.py -in FILE -out FILE [-v]
                       [-makeHExplicit | -makeHImplicit] [SMARTS]

Use '.sdf' as -in to read from stdin; '.sdf' as -out to write to stdout.

  -v              output molecules that do NOT match the SMARTS
  -makeHExplicit  add all explicit hydrogens before matching
  -makeHImplicit  remove all explicit hydrogens before matching
  SMARTS          substructure pattern (required unless only applying
                  a hydrogen transformation)
"""

import sys
import argparse

from rdkit import Chem
from rdkit.Chem import SDWriter


def main():
    parser = argparse.ArgumentParser(
        description="Filter SDF by SMARTS substructure match",
        add_help=True,
    )
    parser.add_argument("-in",  dest="infile",  required=True,
                        help="Input SDF file ('.sdf' for stdin)")
    parser.add_argument("-out", dest="outfile", required=True,
                        help="Output SDF file ('.sdf' for stdout)")
    parser.add_argument("-v",   dest="invert",  action="store_true",
                        help="Output molecules that do NOT match")
    h_group = parser.add_mutually_exclusive_group()
    h_group.add_argument("-makeHExplicit", dest="make_h_explicit",
                         action="store_true", help="Add all explicit hydrogens")
    h_group.add_argument("-makeHImplicit", dest="make_h_implicit",
                         action="store_true", help="Remove all explicit hydrogens")
    parser.add_argument("smarts", nargs="?", default=None,
                        help="SMARTS pattern to match")
    args = parser.parse_args()

    if args.smarts is None and not args.make_h_explicit and not args.make_h_implicit:
        parser.error("Exactly one SMARTS must be given")

    if args.smarts is None:
        print("No SMARTS given — only applying hydrogen transformation", file=sys.stderr)

    query = None
    if args.smarts is not None:
        query = Chem.MolFromSmarts(args.smarts)
        if query is None:
            print(f"Invalid SMARTS: {args.smarts}", file=sys.stderr)
            sys.exit(1)

    if args.infile == ".sdf":
        supplier = Chem.ForwardSDMolSupplier(sys.stdin.buffer, removeHs=False)
    else:
        supplier = Chem.ForwardSDMolSupplier(open(args.infile, "rb"), removeHs=False)

    writer = SDWriter(sys.stdout if args.outfile == ".sdf" else args.outfile)

    count = 0
    for mol in supplier:
        if mol is None:
            continue
        count += 1

        if args.make_h_explicit:
            mol = Chem.AddHs(mol, addCoords=True)
        elif args.make_h_implicit:
            mol = Chem.RemoveAllHs(mol)

        if query is not None:
            matched = mol.HasSubstructMatch(query)
            if args.invert != matched:
                writer.write(mol)
        else:
            writer.write(mol)

    writer.close()
    print(f"SdfSmartsGrep: completed reading {count} compounds", file=sys.stderr)


if __name__ == "__main__":
    main()
