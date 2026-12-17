#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 JW Feng
#
# Ported from Sdf2Tab.java in autocorrelator (GPL-3.0),
# https://github.com/chemalot/autocorrelator
# Modified 2026: rewritten in Python with RDKit. See NOTICE.
"""
Convert SDF to delimited text output (default: CSV).

Usage: sdf2tab.py -in <file> [-tags tag1|tag2|...] [-tagRE re] [-suppressHead]
                  [-parseAll] [-insertSmiles] [-insertTitle] [-skip N]
                  [-newLineReplacement STR] [-out outfile] [-sep SEP]

-parseAll        Parse all records to determine tags (default: first record only).
-tags            Pipe-separated tag names, or a newline-separated file.
                 Use SMILES to output isomeric SMILES, TITLE for the mol title.
-tagRE           Tags to include by regex (full match). Tags from -tags come first.
-insertSmiles    Insert SMILES as first column (not used with -tags).
-insertTitle     Insert molecule title as first column (not used with -tags).
-suppressHead    Omit the header row.
-skip N          Skip N records at the start of the input.
-newLineReplacement STR  Replace embedded newlines in values with STR.
-in              Input SDF file; use - for stdin.
-out             Output file (default: stdout).
-sep             Field separator (default: comma). Fields containing the separator
                 or quotes are automatically quoted per RFC 4180.
"""

import csv
import sys
import os
import re
import argparse
import itertools
from rdkit import Chem

NEWLINE_PAT = re.compile(r'[\r\n]+')


def read_tags_from(tag_str):
    """Read tags from a pipe-separated string or a newline-separated file."""
    if os.path.isfile(tag_str) and os.access(tag_str, os.R_OK):
        tags = []
        with open(tag_str) as f:
            for line in f:
                line = line.strip()
                if line:
                    tags.append(line)
        return tags
    return tag_str.split('|')


def get_mol_field(mol, tag, newline_repl=None):
    """Return the string value of a named field from a molecule."""
    if tag == 'SMILES':
        val = Chem.MolToSmiles(mol, isomericSmiles=True)
    elif tag == 'TITLE':
        val = mol.GetProp('_Name') if mol.HasProp('_Name') else ''
    else:
        val = mol.GetProp(tag) if mol.HasProp(tag) else ''

    if newline_repl is not None:
        val = NEWLINE_PAT.sub(newline_repl, val)
    return val


def collect_sd_tags(mol, tags, seen, pat=None):
    """Append SD tags from mol into tags/seen, optionally filtered by compiled regex pat."""
    for name in mol.GetPropNames():
        if not name.startswith('_'):
            if (pat is None or pat.fullmatch(name)) and name not in seen:
                tags.append(name)
                seen.add(name)


def open_supplier(path):
    """Return a forward-only molecule iterator (works for both files and stdin)."""
    if path == '-':
        return Chem.ForwardSDMolSupplier(sys.stdin.buffer)
    # ForwardSDMolSupplier keeps a single consistent iterator position,
    # unlike SDMolSupplier whose for-loop resets to the start each time.
    return Chem.ForwardSDMolSupplier(path)


def main():
    parser = argparse.ArgumentParser(
        description='Convert SDF to delimited text output (default: CSV).',
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument('-in', dest='input', required=True)
    parser.add_argument('-tags', dest='tags')
    parser.add_argument('-tagRE', dest='tag_re')
    parser.add_argument('-suppressHead', action='store_true')
    parser.add_argument('-insertSmiles', action='store_true')
    parser.add_argument('-insertTitle', action='store_true')
    parser.add_argument('-parseAll', action='store_true')
    parser.add_argument('-skip', type=int, default=0)
    parser.add_argument('-newLineReplacement', dest='newline_repl')
    parser.add_argument('-out', dest='output', default=None,
                        help='Output file (default: stdout)')
    parser.add_argument('-sep', dest='sep', default=',',
                        help='Field separator (default: comma)')

    args = parser.parse_args()

    tags = read_tags_from(args.tags) if args.tags else []
    insert_smi = args.insertSmiles
    insert_tit = args.insertTitle
    newline_repl = args.newline_repl

    mol_iter = itertools.islice(open_supplier(args.input), args.skip, None)

    if args.parseAll:
        seen = set(tags)
        if insert_smi and 'SMILES' not in seen:
            tags.append('SMILES'); seen.add('SMILES')
        if insert_tit and 'TITLE' not in seen:
            tags.append('TITLE'); seen.add('TITLE')

        pat = re.compile(args.tag_re) if args.tag_re else None
        mols = []
        for mol in mol_iter:
            if mol is None:
                continue
            mols.append(mol)
            collect_sd_tags(mol, tags, seen, pat)
        mol_iter = iter(mols)

    out = open(args.output, 'w', newline='') if args.output else sys.stdout
    try:
        writer = csv.writer(out, delimiter=args.sep)
        header_printed = False
        for mol in mol_iter:
            if mol is None:
                continue

            if not header_printed:
                if args.tag_re and not args.parseAll:
                    seen = set(tags)
                    if insert_smi and 'SMILES' not in seen:
                        tags.append('SMILES'); seen.add('SMILES')
                    if insert_tit and 'TITLE' not in seen:
                        tags.append('TITLE'); seen.add('TITLE')
                    collect_sd_tags(mol, tags, seen, re.compile(args.tag_re))
                elif not tags:
                    if insert_smi: tags.append('SMILES')
                    if insert_tit: tags.append('TITLE')
                    seen = set(tags)
                    collect_sd_tags(mol, tags, seen)

                if not args.suppressHead:
                    writer.writerow(tags)
                header_printed = True

            if tags:
                writer.writerow([get_mol_field(mol, t, newline_repl) for t in tags])
    finally:
        if args.output:
            out.close()


if __name__ == '__main__':
    main()
