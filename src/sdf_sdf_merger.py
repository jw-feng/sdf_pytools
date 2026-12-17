#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 JW Feng
#
# Ported from SdfSdfMerger.java in autocorrelator (GPL-3.0),
# https://github.com/chemalot/autocorrelator
# Modified 2026: rewritten in Python with RDKit. See NOTICE.
"""Merge SD data from a second SDF file into a master SDF file on a common tag.

Usage:
    sdf_sdf_merger.py -master FILE -second FILE -out FILE -masterTag TAG -secondTag TAG

Use '.sdf' as -master or -second to read from stdin; '.sdf' as -out to write to stdout.

Each molecule in -master is enriched with SD fields from the matching -second molecule
(matched on a common tag value). Existing tags in master are never overwritten.
Molecules from -second with no match in master are appended to the output.
"""

import sys
import argparse

from rdkit import Chem
from rdkit.Chem import SDWriter


def _open_supplier(path):
    if path == ".sdf":
        return Chem.ForwardSDMolSupplier(sys.stdin.buffer, removeHs=False)
    return Chem.ForwardSDMolSupplier(open(path, "rb"), removeHs=False)


def _get_tag(mol, tag):
    if tag.lower() == "title":
        return mol.GetProp("_Name") if mol.HasProp("_Name") else ""
    return mol.GetProp(tag) if mol.HasProp(tag) else ""


def _parse_second(second_file, second_tag):
    records = {}
    for mol in _open_supplier(second_file):
        if mol is None:
            continue
        id_val = _get_tag(mol, second_tag)
        if not id_val:
            continue
        if id_val in records:
            print(f"Warning: id is not unique, second record overwrites first: {id_val}", file=sys.stderr)
        records[id_val] = mol

    if not records:
        print(f"No (zero) records with ID={second_tag} found in {second_file}", file=sys.stderr)
    return records


def _merge(master_file, master_tag, second_records, out_file):
    writer = SDWriter(sys.stdout if out_file == ".sdf" else out_file)
    second_matched = set()

    for mol in _open_supplier(master_file):
        if mol is None:
            continue

        merge_value = _get_tag(mol, master_tag)
        if not merge_value:
            title = mol.GetProp("_Name") if mol.HasProp("_Name") else ""
            print(f"Warning: No value for mergeTag in sdfRecord ({title})", file=sys.stderr)
        else:
            second_mol = second_records.get(merge_value)
            if second_mol is None:
                print(f"Warning: No entry in second file for: {merge_value}", file=sys.stderr)
            else:
                for prop in second_mol.GetPropNames():
                    if not mol.HasProp(prop):
                        mol.SetProp(prop, second_mol.GetProp(prop))
                second_matched.add(merge_value)

        writer.write(mol)

    for key, mol in second_records.items():
        if key not in second_matched:
            writer.write(mol)

    writer.close()


def main():
    parser = argparse.ArgumentParser(
        description="Merge SD data from a second SDF into a master SDF on a common tag"
    )
    parser.add_argument("-master",    dest="master",     required=True,
                        help="Master SDF file ('.sdf' for stdin)")
    parser.add_argument("-second",    dest="second",     required=True,
                        help="Second SDF file ('.sdf' for stdin); read entirely into memory")
    parser.add_argument("-out",       dest="out",        required=True,
                        help="Output SDF file ('.sdf' for stdout)")
    parser.add_argument("-masterTag", dest="master_tag", required=True,
                        help="Tag in master to join on ('title' for molecule name)")
    parser.add_argument("-secondTag", dest="second_tag", required=True,
                        help="Tag in second to join on ('title' for molecule name)")
    args = parser.parse_args()

    second_records = _parse_second(args.second, args.second_tag)
    _merge(args.master, args.master_tag, second_records, args.out)


if __name__ == "__main__":
    main()
