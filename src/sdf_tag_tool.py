#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 JW Feng
#
# Ported from SdfTagTool.java in autocorrelator (GPL-3.0),
# https://github.com/chemalot/autocorrelator
# Modified 2026: rewritten in Python with RDKit. See NOTICE.
"""
sdf_tag_tool.py - Manipulate SDF tags using RDKit.
Python/RDKit equivalent of SdfTagTool.java (OpenEye OEChem).

Usage:
  sdf_tag_tool.py -in input.sdf -out output.sdf [options]
  Use '.sdf' as -in to read from stdin; '.sdf' as -out to write to stdout.

All |-separated arguments also accept a newline-separated .txt file instead.
Options are applied in the order shown in --help.
Output is V3000 only if every input record is V3000; otherwise V2000
(with a warning if V2000 and V3000 records are mixed).
"""

import io
import sys
import re
import argparse
from pathlib import Path

from rdkit import Chem
from rdkit.Chem.inchi import MolToInchi, InchiToInchiKey


# ── backslash-unescaping (mirrors Java SdfTagTool) ──────────────────────────
_QUOTING_BACK_S = re.compile(r'(?<!\\)((?:\\\\)*)\\([^\\])')
_DOUBLE_BACK_S  = re.compile(r'\\\\')

def _unquote_backslash(s):
    s = _QUOTING_BACK_S.sub(r'\1\2', s)
    s = _DOUBLE_BACK_S.sub('\\\\', s)
    return s


# ── argument parsing helpers ─────────────────────────────────────────────────
def _parse_separated(arg):
    """Split a '|'-separated arg, or read lines from a .txt file. Deduplicates."""
    arg = arg.strip()
    if '|' not in arg and arg.endswith('.txt') and Path(arg).exists():
        with open(arg) as f:
            return [ln.strip() for ln in f if ln.strip()]
    parts = re.split(r'\s*\|\s*', arg)
    return list(dict.fromkeys(parts))  # deduplicate, preserve order


def _name_value_pairs(arg):
    """Parse 'k1=v1|k2=v2' into {k1: v1, k2: v2}."""
    if not arg:
        return {}
    result = {}
    for pair in _parse_separated(arg):
        k, _, v = pair.partition('=')
        result[k.strip()] = v.strip()
    return result


def _tags_from_file(filename):
    """Return all tags (including TITLE) from the first record of filename."""
    if not filename:
        return {}
    suppl = Chem.SDMolSupplier(filename, removeHs=False)
    for mol in suppl:
        if mol is None:
            continue
        tags = {}
        name = mol.GetProp('_Name') if mol.HasProp('_Name') else ''
        if name:
            tags['TITLE'] = name
        for prop in mol.GetPropNames():
            if not prop.startswith('_'):
                tags[prop] = mol.GetProp(prop)
        return tags
    return {}


# ── per-molecule tag helpers ─────────────────────────────────────────────────
def _sd_props(mol):
    """Return [(tag, value)] for all non-private SD properties, in order."""
    return [(p, mol.GetProp(p)) for p in mol.GetPropNames() if not p.startswith('_')]


def _get(mol, tag):
    if tag == 'TITLE':
        return mol.GetProp('_Name') if mol.HasProp('_Name') else ''
    return mol.GetProp(tag) if mol.HasProp(tag) else ''


def _set(mol, tag, value):
    if tag == 'TITLE':
        mol.SetProp('_Name', str(value))
    else:
        mol.SetProp(tag, str(value))


def _del(mol, tag):
    if tag == 'TITLE':
        mol.SetProp('_Name', '')
    elif mol.HasProp(tag):
        mol.ClearProp(tag)


def _is_numeric(s):
    """True if s contains no alphabetic characters (mirrors Java implementation)."""
    return bool(s) and not any(c.isalpha() for c in s)


# ── -format ──────────────────────────────────────────────────────────────────
_FORMAT_FIELD_RE = re.compile(r'\{(([^}]+?)(:(r)(\d+))?)\}')

def _apply_format(template, mol, null_repl):
    def _replace(m):
        in_tag = m.group(2)
        val = _get(mol, in_tag)
        if not val:
            return null_repl
        if m.group(3):           # has :rN rounding spec
            digits = m.group(5)
            try:
                val = f'{float(val):.{digits}f}'
            except ValueError:
                print(f"Warning: cannot round non-numeric value of '{in_tag}' in "
                      f"molecule '{_get(mol, 'TITLE')}': {val!r}", file=sys.stderr)
                return null_repl
        return val
    return _FORMAT_FIELD_RE.sub(_replace, template)


# ── I/O ──────────────────────────────────────────────────────────────────────
def _ctab_versions(lines):
    """Return the set of CTAB versions ('V2000'/'V3000') across all records."""
    versions = set()
    line_no = 0
    for line in lines:
        if line.startswith(b'$$$$'):
            line_no = 0
            continue
        if line_no == 3:         # counts line
            versions.add('V3000' if b'V3000' in line else 'V2000')
        line_no += 1
    return versions


def _open_input(path):
    """Return (supplier, set of CTAB versions found in the input)."""
    if path == '.sdf':
        data = sys.stdin.buffer.read()
        return (Chem.ForwardSDMolSupplier(io.BytesIO(data), removeHs=False),
                _ctab_versions(io.BytesIO(data)))
    with open(path, 'rb') as f:
        versions = _ctab_versions(f)
    return Chem.SDMolSupplier(path, removeHs=False), versions


def _open_output(path, force_v3000=False):
    writer = Chem.SDWriter(sys.stdout if path == '.sdf' else path)
    writer.SetForceV3000(force_v3000)
    return writer


# ── main ─────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(
        prog='sdf_tag_tool',
        description='Manipulate SDF tags (RDKit equivalent of SdfTagTool.java).',
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument('-in',  dest='input',  required=True, metavar='FILE',
                    help='Input SDF file (use .sdf for stdin)')
    ap.add_argument('-out', dest='output', required=True, metavar='FILE',
                    help='Output SDF file (use .sdf for stdout)')

    ap.add_argument('-numberRepeats',   metavar='TAG',
                    help='Add <TAG>_Num counting consecutive repeated values of TAG. Sort by TAG first before using this option.')
    ap.add_argument('-remove',          metavar='tag1|tag2',
                    help='Remove named tags; TITLE removes the molecule name')
    ap.add_argument('-removeRE',        metavar='REGEX',
                    help='Remove tags whose name fully matches REGEX')
    ap.add_argument('-copy',            metavar='dest=src|...',
                    help='Copy tag value; TITLE valid as src or dest')
    ap.add_argument('-append',          metavar='dest=src|...',
                    help='Append src tag value to dest tag (space-separated)')
    ap.add_argument('-rename',          metavar='new=old|...',
                    help='Rename tags; TITLE valid as src or dest')
    ap.add_argument('-prefix',          metavar='STR',
                    help='Prepend STR to every tag name')
    ap.add_argument('-keep',            metavar='tag1|tag2',
                    help='Keep only listed tags (applied after -rename and -prefix)')
    ap.add_argument('-keepNumeric',     action='store_true',
                    help='With -keep, also retain tags whose value is purely numeric')
    ap.add_argument('-transform',       metavar='TAG/regex/repl/',
                    help='Regex substitution on TAG\'s value')
    ap.add_argument('-addSmi',          action='store_true',
                    help='Add SMI tag with isomeric SMILES')
    ap.add_argument('-markAsRepeatTag', metavar='TAG',
                    help='Add "Repeat <TAG>=N" (N=1,2,...) to records whose TAG value appears more than once; requires full pre-scan')
    ap.add_argument('-rmRepeatTag',     metavar='tag=N',
                    help='Skip records once the value of tag has appeared more than N times')
    ap.add_argument('-addCounter',      action='store_true',
                    help='Add a sequential counter tag (see -counterTag, -counterStart)')
    ap.add_argument('-counterTag',      default='counter',  metavar='NAME',
                    help='Name of the counter tag added by -addCounter (default: counter)')
    ap.add_argument('-counterStart',    default=1, type=int, metavar='N',
                    help='Starting value for -addCounter (default: 1)')
    ap.add_argument('-add',             metavar='tag=val|...',
                    help='Set constant tag values; TITLE sets the molecule name')
    ap.add_argument('-addAll',          metavar='FILE',
                    help='Copy all tags from the first record of FILE as constants')
    ap.add_argument('-InChiKey',        action='store_true',
                    help='Compute and add an InChIKey tag')
    ap.add_argument('-title',           metavar='TAG|counter',
                    help='Set molecule title from a tag value or the record counter')
    ap.add_argument('-format',          dest='format_str', metavar='out={t1}/{t2}',
                    help='Combine tags into a new tag using a template; {tag:r3} rounds to 3 decimal places')
    ap.add_argument('-formatNullReplacement', default='_', metavar='STR',
                    help='Replacement string in -format for missing values, or non-numeric values with :rN (default: _)')
    ap.add_argument('-reorder',         metavar='tag1|tag2',
                    help='Reorder tags: listed tags appear first, remaining tags follow in original order')

    args = ap.parse_args()

    # ── pre-parse arguments ──────────────────────────────────────────────────
    remove_tags  = set(_parse_separated(args.remove))  if args.remove  else set()
    remove_re    = re.compile(args.removeRE)            if args.removeRE else None
    keep_tags    = set(_parse_separated(args.keep))     if args.keep    else set()
    reorder_tags = _parse_separated(args.reorder)       if args.reorder else []
    rename_map   = _name_value_pairs(args.rename)
    copy_map     = _name_value_pairs(args.copy)
    append_map   = _name_value_pairs(args.append)
    const_map    = _tags_from_file(args.addAll)
    if args.add:
        const_map.update(_name_value_pairs(args.add))

    # -transform: TAG/regex/replacement/
    trans_tag = trans_pat = trans_repl = None
    if args.transform:
        parts = re.split(r'(?<!\\)/', args.transform)
        if len(parts) != 4 or not parts[0] or not parts[1]:
            sys.exit(f'Invalid transform: {args.transform}')
        trans_tag  = _unquote_backslash(parts[0])
        trans_pat  = re.compile(_unquote_backslash(parts[1]))
        trans_repl = _unquote_backslash(parts[2])

    # -rmRepeatTag tag=N
    rm_repeat_tag = None
    rm_repeat_max = 0
    rm_repeat_map: dict[str, int] = {}
    if args.rmRepeatTag:
        if not re.match(r'^.+=\d+$', args.rmRepeatTag):
            sys.exit(f'invalid rmRepeatTag: {args.rmRepeatTag}')
        idx = args.rmRepeatTag.rindex('=')
        rm_repeat_tag = args.rmRepeatTag[:idx]
        rm_repeat_max = int(args.rmRepeatTag[idx + 1:])

    # -format outTag=TEMPLATE
    format_out_tag = format_template = None
    if args.format_str:
        if not re.match(r'[^=]+=.*\{[^}]+\}.*', args.format_str):
            sys.exit(f'invalid format string: {args.format_str}')
        eq = args.format_str.index('=')
        format_out_tag  = args.format_str[:eq]
        format_template = args.format_str[eq + 1:]

    mark_as_repeat_tag = args.markAsRepeatTag
    repeat_tag_field   = f'Repeat {mark_as_repeat_tag}' if mark_as_repeat_tag else None

    mark_as_repeat_map: dict[str, int] = {}
    count              = args.counterStart - 1
    last_repeat_val    = ''
    repeat_val_counter = 0

    # ── I/O ─────────────────────────────────────────────────────────────────
    suppl, versions = _open_input(args.input)
    if len(versions) > 1:
        print('Warning: input mixes V2000 and V3000 records; writing V2000',
              file=sys.stderr)
    writer = _open_output(args.output, force_v3000=(versions == {'V3000'}))

    # pre-scan for -markAsRepeatTag: buffer mols to count total occurrences per
    # value so unique records can be skipped (can't know on first pass otherwise)
    mark_as_repeat_totals: dict[str, int] = {}
    if mark_as_repeat_tag:
        buffered = []
        for m in suppl:
            if m is None:
                print('Warning: skipping unparseable molecule', file=sys.stderr)
            else:
                buffered.append(m)
        for m in buffered:
            v = _get(m, mark_as_repeat_tag)
            mark_as_repeat_totals[v] = mark_as_repeat_totals.get(v, 0) + 1
        mol_iter = iter(buffered)
    else:
        mol_iter = suppl

    # ── per-molecule processing ──────────────────────────────────────────────
    for mol in mol_iter:
        if mol is None:
            print('Warning: skipping unparseable molecule', file=sys.stderr)
            continue
        count += 1

        # -numberRepeats
        if args.numberRepeats:
            new_val = _get(mol, args.numberRepeats)
            repeat_val_counter = repeat_val_counter + 1 if last_repeat_val == new_val else 1
            mol.SetProp(args.numberRepeats + '_Num', str(repeat_val_counter))
            last_repeat_val = new_val

        # -remove
        for tag in remove_tags:
            _del(mol, tag)

        # -removeRE
        if remove_re:
            for prop in [p for p in mol.GetPropNames() if not p.startswith('_')]:
                if remove_re.fullmatch(prop):
                    mol.ClearProp(prop)

        # -copy
        for to_tag, from_tag in copy_map.items():
            val = _get(mol, from_tag)
            if val:
                _set(mol, to_tag, val)

        # -append  (appends src value to dest tag)
        for to_tag, from_tag in append_map.items():
            tail = _get(mol, from_tag)
            if tail:
                existing = _get(mol, to_tag)
                _set(mol, to_tag, (existing + ' ' + tail) if existing else tail)

        # -rename
        for to_tag, from_tag in rename_map.items():
            if from_tag == to_tag:
                continue
            if from_tag != 'TITLE' and not mol.HasProp(from_tag):
                continue
            val = _get(mol, from_tag)
            _set(mol, to_tag, val)
            _del(mol, from_tag)

        # -prefix
        if args.prefix:
            props = _sd_props(mol)
            for tag, _ in props:
                mol.ClearProp(tag)
            for tag, val in props:
                mol.SetProp(args.prefix + tag, val)

        # -keep / -keepNumeric
        if keep_tags:
            for prop in [p for p in mol.GetPropNames() if not p.startswith('_')]:
                if prop not in keep_tags:
                    if not args.keepNumeric or not _is_numeric(mol.GetProp(prop)):
                        mol.ClearProp(prop)

        # -transform
        if trans_tag:
            val = _get(mol, trans_tag)
            _set(mol, trans_tag, trans_pat.sub(trans_repl, val))

        # -addSmi
        if args.addSmi:
            mol.SetProp('SMI', Chem.MolToSmiles(mol, isomericSmiles=True))

        # -markAsRepeatTag
        if mark_as_repeat_tag:
            val = _get(mol, mark_as_repeat_tag)
            if mark_as_repeat_totals.get(val, 1) > 1:
                n = mark_as_repeat_map.get(val, 0) + 1
                mark_as_repeat_map[val] = n
                mol.SetProp(repeat_tag_field, str(n))

        # -rmRepeatTag
        if rm_repeat_tag:
            val = _get(mol, rm_repeat_tag)
            if val:
                r_count = rm_repeat_map.get(val, 0)
                if r_count >= rm_repeat_max:
                    continue
                rm_repeat_map[val] = r_count + 1

        # -addCounter
        if args.addCounter:
            mol.SetProp(args.counterTag, str(count))

        # -add / -addAll constants
        for tag, val in const_map.items():
            _set(mol, tag, val)

        # -InChiKey
        if args.InChiKey:
            inchi = MolToInchi(mol)
            if inchi:
                mol.SetProp('InChiKey', InchiToInchiKey(inchi))

        # -title
        if args.title == 'counter':
            mol.SetProp('_Name', str(count))
        elif args.title:
            mol.SetProp('_Name', _get(mol, args.title))

        # -format
        if format_out_tag:
            _set(mol, format_out_tag,
                 _apply_format(format_template, mol, args.formatNullReplacement))

        # -reorder (specified tags first, then remaining in original order)
        if reorder_tags:
            props = dict(_sd_props(mol))
            for tag in list(props):
                mol.ClearProp(tag)
            for tag in reorder_tags:
                mol.SetProp(tag, props.pop(tag, ''))
            for tag, val in props.items():
                mol.SetProp(tag, val)

        writer.write(mol)

    writer.close()


if __name__ == '__main__':
    main()
