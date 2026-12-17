#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 JW Feng
#
# Ported from Tab2Sdf.java in autocorrelator (GPL-3.0),
# https://github.com/chemalot/autocorrelator
# Modified 2026: rewritten in Python with RDKit. See NOTICE.
"""Convert a delimited file with a SMILES column to SDF format.

Usage:
    tab2sdf.py [-in FILE] [-out FILE] [-sep DELIM]

Use '.csv' as the -in value to read from stdin; '.sdf' as the -out value to
write to stdout. Omitting either flag also defaults to stdin/stdout.
The first row is treated as a header; column 0 must contain SMILES strings.
All columns are stored as SD data fields on each molecule.
"""

import sys
import csv
import argparse

from rdkit import Chem
from rdkit.Chem import SDWriter


def main():
    parser = argparse.ArgumentParser(description="Convert delimited SMILES file to SDF")
    parser.add_argument("-in",  dest="infile",  default=None, help="Input CSV file ('.csv' for stdin)")
    parser.add_argument("-out", dest="outfile", default=None, help="Output SDF file ('.sdf' for stdout)")
    parser.add_argument("-sep", dest="sep",     default="\t", help="Field separator (default: tab)")
    args = parser.parse_args()

    use_stdin  = args.infile  is None or args.infile  == ".csv"
    use_stdout = args.outfile is None or args.outfile == ".sdf"

    in_fh  = sys.stdin          if use_stdin  else open(args.infile)
    out_fh = sys.stdout         if use_stdout else open(args.outfile, "w")

    try:
        reader  = csv.reader(in_fh, delimiter=args.sep)
        headers = next(reader)
        print(f"Number of columns: {len(headers)}", file=sys.stderr)

        writer = SDWriter(out_fh)
        for row in reader:
            if not row:
                continue
            smiles = row[0].strip()
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                print(f"Warning: could not parse SMILES: {smiles!r}", file=sys.stderr)
                continue
            n_fields = min(len(headers), len(row))
            for j in range(n_fields):
                mol.SetProp(headers[j], row[j])
            writer.write(mol)
        writer.close()
    finally:
        if not use_stdin:
            in_fh.close()
        if not use_stdout:
            out_fh.close()


if __name__ == "__main__":
    main()
