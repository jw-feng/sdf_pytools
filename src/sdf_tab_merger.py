#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 JW Feng
#
# Ported from SdfTabMerger.java in autocorrelator (GPL-3.0),
# https://github.com/chemalot/autocorrelator
# Modified 2026: rewritten in Python with RDKit. See NOTICE.
"""Merge columns from a tab-delimited (or CSV) file into an SDF file on a common value.

Usage:
    sdf_tab_merger.py -sdf FILE -tab FILE -out FILE -mergeTag TAG -mergeCol NAME
                      [-mergeMode first|last|multiRecord|multiRecordKeepTemplate]
                      [-templateRecord TAG=VALUE] [-outAll] [-quiet] [-addEmptyValues]
                      [-sep DELIM]

Use '.sdf' as -sdf to read from stdin; '-' as -tab to read from stdin;
'.sdf' as -out to write to stdout.

The first line of the tab file is a header; its column names become new SD tags.
Columns with a blank header are skipped.

-mergeTag        Tag in the SDF used to identify records to merge ('title' for
                 the molecule name).
-mergeCol        Column header in the tab file used to identify rows to merge.
-mergeMode       If the tab file has multiple rows with the same mergeCol value,
                 output only the first or last (default) row, or one record per
                 row (multiRecord). multiRecordKeepTemplate also outputs the
                 unchanged template record (duplicates=original).
-templateRecord  TAG=VALUE: only records having VALUE in TAG are templates
                 (multiRecordKeepTemplate only; default: all records are templates).
-outAll          Output SDF records that have no value for mergeTag.
-quiet           Do not print warnings.
-addEmptyValues  Add tags with empty values for missing/empty tab cells.
-sep             Field separator of the -tab file (default: tab; '\\t' also means
                 tab). A non-tab separator such as ',' is parsed as CSV, so quoted
                 fields may contain the separator, quotes, or newlines. In both
                 modes spaces around each field are removed.

Molecules are read unsanitized so every record passes through unchanged
apart from its SD tags.
"""

import re
import csv
import sys
import argparse

from rdkit import Chem
from rdkit.Chem import SDWriter

MERGE_MODES = ("first", "last", "multiRecord", "multiRecordKeepTemplate")
TAB_SPLIT = re.compile(r" *\t *")


def _open_supplier(path):
    if path == ".sdf":
        return Chem.ForwardSDMolSupplier(sys.stdin.buffer, sanitize=False, removeHs=False)
    return Chem.ForwardSDMolSupplier(open(path, "rb"), sanitize=False, removeHs=False)


def _get_tag(mol, tag):
    if tag.lower() == "title":
        return mol.GetProp("_Name") if mol.HasProp("_Name") else ""
    return mol.GetProp(tag) if mol.HasProp(tag) else ""


def _read_rows(fh, sep):
    """Yield the header then each non-blank row of fh as a list of fields."""
    if sep == "\t":
        line = fh.readline()
        if not line:
            return
        # Strip only spaces and the line ending: a leading tab is a blank first
        # header, and dropping it would shift every column.
        yield TAB_SPLIT.split(line.strip(" \r\n"))
        for line in fh:
            line = line.rstrip("\r\n")
            if not line:
                continue
            values = TAB_SPLIT.split(line)
            values[0] = values[0].strip()    # remove leading " "
            yield values
    else:
        for row in csv.reader(fh, delimiter=sep):
            if row:
                yield [v.strip(" ") for v in row]


def _parse_tab(tab_file, merge_col, sep):
    """Return (headers, {mergeCol value: [row values, ...]}) preserving row order."""
    fh = sys.stdin if tab_file == "-" else open(tab_file, newline="")
    try:
        rows = _read_rows(fh, sep)
        headers = next(rows, None)
        if headers is None:
            print(f"Empty file: {tab_file}", file=sys.stderr)
            sys.exit(1)

        if merge_col not in headers:
            print(f"Could not find header called ({merge_col})", file=sys.stderr)
            sys.exit(1)
        merge_col_idx = headers.index(merge_col)

        entries = {}
        for values in rows:
            if len(values) <= merge_col_idx:
                print(f"Warning: row has no value for {merge_col}, skipped: {values!r}",
                      file=sys.stderr)
                continue
            entries.setdefault(values[merge_col_idx], []).append(values)
    finally:
        if tab_file != "-":
            fh.close()

    return headers, entries


def _is_template(mol, template_tag, template_value):
    return template_value is None or template_value == _get_tag(mol, template_tag)


def _merge(args, headers, entries, template_tag, template_value):
    # A column without a name can't become an SD tag.
    blank_cols = [i + 1 for i, h in enumerate(headers) if not h and h != args.merge_col]
    if blank_cols and not args.quiet:
        print(f"Warning: skipping column(s) with no header: {', '.join(map(str, blank_cols))}",
              file=sys.stderr)

    writer = SDWriter(sys.stdout if args.out == ".sdf" else args.out)
    writer.SetKekulize(False)  # unsanitized input: write bonds as read

    mode = args.merge_mode
    # Mirrors Java default; never matched since template_value is None when unset
    if template_tag is None:
        template_tag = "duplicates"

    for mol in _open_supplier(args.sdf):
        if mol is None:
            if not args.quiet:
                print("Warning: could not read SDF record, skipped", file=sys.stderr)
            continue
        title = mol.GetProp("_Name") if mol.HasProp("_Name") else ""

        if mode == "multiRecordKeepTemplate":
            if _is_template(mol, template_tag, template_value):
                # output unmodified template, then fall through to merge
                mol_copy = Chem.Mol(mol)
                mol_copy.SetProp("duplicates", "original")
                writer.write(mol_copy)
            else:
                # not a template: output without merging or tagging
                writer.write(mol)
                continue

        merge_value = _get_tag(mol, args.merge_tag)

        if not merge_value:
            if not args.quiet:
                print(f"No value for mergeTag in sdfRecord ({title})", file=sys.stderr)
            # Note: for multiRecordKeepTemplate this writes the template a second time (as in Java)
            if args.out_all:
                writer.write(mol)
            continue

        tab_list = entries.get(merge_value)
        if tab_list is None:
            if not args.quiet:
                print(f"No entry in tab file for: {merge_value}", file=sys.stderr)
            if mode == "multiRecord":
                mol.SetProp("duplicates", "first")
            # no output for multiRecordKeepTemplate if no tab match
            if mode != "multiRecordKeepTemplate":
                writer.write(mol)
            continue

        if mode == "first":
            out_list = tab_list[:1]
        elif mode == "last":
            out_list = tab_list[-1:]
        else:
            out_list = tab_list

        for out_idx, tab_values in enumerate(out_list):
            mol_copy = Chem.Mol(mol)
            for i, header in enumerate(headers):
                if not header or header == args.merge_col:
                    continue
                if len(tab_values) <= i or not tab_values[i]:
                    if args.add_empty_values:
                        mol_copy.SetProp(header, "")
                    continue
                mol_copy.SetProp(header, tab_values[i])

            if mode == "multiRecord":
                mol_copy.SetProp("duplicates", "first" if out_idx == 0 else "duplicate")
            elif mode == "multiRecordKeepTemplate":
                mol_copy.SetProp("duplicates", "duplicate")

            writer.write(mol_copy)

    writer.close()


def main():
    parser = argparse.ArgumentParser(
        description="Merge columns from a tab-delimited file into an SDF on a common value",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("-sdf",       dest="sdf",       required=True,
                        help="Input SDF file ('.sdf' for stdin)")
    parser.add_argument("-tab",       dest="tab",       required=True,
                        help="Input tab-delimited file ('-' for stdin)")
    parser.add_argument("-out",       dest="out",       required=True,
                        help="Output SDF file ('.sdf' for stdout)")
    parser.add_argument("-mergeTag",  dest="merge_tag", required=True,
                        help="Tag in SDF to join on ('title' for molecule name)")
    parser.add_argument("-mergeCol",  dest="merge_col", required=True,
                        help="Column header in tab file to join on")
    parser.add_argument("-mergeMode", dest="merge_mode", default="last",
                        help="first, last (default), multiRecord or multiRecordKeepTemplate")
    parser.add_argument("-templateRecord", dest="template_record", default=None,
                        help="TAG=VALUE identifying template records (multiRecordKeepTemplate only)")
    parser.add_argument("-outAll",    dest="out_all",   action="store_true",
                        help="Output SDF records with no value for mergeTag")
    parser.add_argument("-quiet",     dest="quiet",     action="store_true",
                        help="Do not print warnings")
    parser.add_argument("-addEmptyValues", dest="add_empty_values", action="store_true",
                        help="Add tags with empty values if not in the tab file")
    parser.add_argument("-sep",       dest="sep",       default="\t",
                        help="Field separator of the -tab file (default: tab); "
                             "non-tab separators are parsed as CSV")
    args = parser.parse_args()

    if not args.merge_mode:
        args.merge_mode = "last"
    elif args.merge_mode not in MERGE_MODES:
        print("Valid -mergeMode flags are first, last, multiRecord and multiRecordKeepTemplate",
              file=sys.stderr)
        sys.exit(1)

    template_tag = None
    template_value = None
    if args.template_record:
        parts = args.template_record.split("=")
        if len(parts) != 2 or not parts[0] or not parts[1]:
            print("-templateRecord invalid format", file=sys.stderr)
            sys.exit(1)
        template_tag, template_value = parts

    if template_tag is not None and args.merge_mode != "multiRecordKeepTemplate":
        print("-templateRecord only allowed for -mergeMode multiRecordKeepTemplate",
              file=sys.stderr)
        sys.exit(1)

    if args.sep == "\\t":
        args.sep = "\t"
    if len(args.sep) != 1:
        print(f"-sep must be a single character: {args.sep!r}", file=sys.stderr)
        sys.exit(1)

    if args.sdf == ".sdf" and args.tab == "-":
        print("-sdf and -tab cannot both read from stdin", file=sys.stderr)
        sys.exit(1)

    headers, entries = _parse_tab(args.tab, args.merge_col, args.sep)
    _merge(args, headers, entries, template_tag, template_value)


if __name__ == "__main__":
    main()
