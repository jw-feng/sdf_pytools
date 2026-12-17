#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 JW Feng
#
# Ported from SdfSorter.java in autocorrelator (GPL-3.0),
# https://github.com/chemalot/autocorrelator
# Modified 2026: rewritten in Python with RDKit. See NOTICE.
"""Sort an SDF file by one or more SD tags.

Usage:
    sdf_sorter.py -in FILE -out FILE -sortTag TAG [-sortTag TAG ...]
                  [-numeric] [-string] [-asc] [-desc]
                  [-maxOut N] [-limitRepeats TAG=COUNT]

Use '.sdf' as -in to read from stdin; '.sdf' as -out to write to stdout.

-numeric, -string, -asc, -desc each affect all -sortTag flags that follow them
(left to right). Multiple -sortTag flags create a multi-key sort (primary,
secondary, ...).

-numeric:       sort numerically; missing/empty values sort last.
-string:        sort alphabetically (default); missing values treated as ''.
-asc:           ascending order (default).
-desc:          descending order.
-limitRepeats:  TAG=N — after sorting, cap output at N consecutive records
                sharing the same value for TAG.
-maxOut N:      stop after writing N records.
"""

import sys
import functools

from rdkit import Chem
from rdkit.Chem import SDWriter


def _get_prop(mol, tag):
    if tag.lower() == "title":
        return mol.GetProp("_Name") if mol.HasProp("_Name") else ""
    return mol.GetProp(tag) if mol.HasProp(tag) else ""


def _make_cmp(sort_keys):
    """Build a cmp function from a list of (tag, is_numeric, is_reverse) tuples."""
    def cmp(mol1, mol2):
        for tag, is_numeric, is_reverse in sort_keys:
            s1 = _get_prop(mol1, tag)
            s2 = _get_prop(mol2, tag)
            if is_numeric:
                # empty/null always sorts last, regardless of direction
                if not s1 and not s2:
                    result = 0
                elif not s1:
                    result = 1
                elif not s2:
                    result = -1
                else:
                    f1, f2 = float(s1), float(s2)
                    result = (f1 > f2) - (f1 < f2)
                    if is_reverse:
                        result = -result
            else:
                result = (s1 > s2) - (s1 < s2)
                if is_reverse:
                    result = -result
            if result != 0:
                return result
        return 0
    return cmp


def main():
    argv = sys.argv[1:]

    sort_keys = []       # list of (tag, is_numeric, is_reverse)
    is_numeric = False
    is_reverse = False
    in_file = None
    out_file = None
    max_out = None
    limit_tag = None
    limit_count = 0

    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg == "-sortTag":
            i += 1
            if i >= len(argv):
                print("Missing tag name after -sortTag", file=sys.stderr)
                sys.exit(1)
            sort_keys.append((argv[i], is_numeric, is_reverse))
        elif arg == "-numeric":
            is_numeric = True
        elif arg == "-string":
            is_numeric = False
        elif arg == "-asc":
            is_reverse = False
        elif arg == "-desc":
            is_reverse = True
        elif arg == "-in":
            i += 1
            in_file = argv[i]
        elif arg == "-out":
            i += 1
            out_file = argv[i]
        elif arg == "-maxOut":
            i += 1
            max_out = int(argv[i])
        elif arg == "-limitRepeats":
            i += 1
            parts = argv[i].split("=")
            if len(parts) != 2 or not parts[1].isdigit():
                print(f"Bad limit expression: {argv[i]}", file=sys.stderr)
                sys.exit(1)
            limit_tag = parts[0]
            limit_count = int(parts[1])
        i += 1

    if not in_file or not out_file or not sort_keys:
        print("Required: -in, -out, -sortTag", file=sys.stderr)
        sys.exit(1)

    if in_file == ".sdf":
        supplier = Chem.ForwardSDMolSupplier(sys.stdin.buffer, removeHs=False)
    else:
        supplier = Chem.ForwardSDMolSupplier(open(in_file, "rb"), removeHs=False)

    mols = [mol for mol in supplier if mol is not None]
    mols.sort(key=functools.cmp_to_key(_make_cmp(sort_keys)))

    writer = SDWriter(sys.stdout if out_file == ".sdf" else out_file)

    written = 0
    repeat_val = None
    repeat_count = 0

    for mol in mols:
        if limit_tag is not None:
            val = _get_prop(mol, limit_tag)
            if val == repeat_val:
                repeat_count += 1
            else:
                repeat_count = 1
                repeat_val = val
            if repeat_count > limit_count:
                continue

        writer.write(mol)
        written += 1
        if max_out is not None and written >= max_out:
            break

    writer.close()


if __name__ == "__main__":
    main()
