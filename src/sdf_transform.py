#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 JW Feng
#
# Based on SdfTransformer.java in autocorrelator (GPL-3.0),
# https://github.com/chemalot/autocorrelator
# Modified 2026: rewritten in Python with RDKit. See NOTICE.
"""Apply reaction SMARTS transformations to molecules in an SDF file.

Known issue: each built-in deprotection is a single reaction SMARTS that leaves
most neighbouring atoms unconstrained, so it also fires on other groups built
from the same fragment, and on rings containing it. See the README for examples.
"""

import sys
import argparse
from collections import OrderedDict

from rdkit import Chem
from rdkit.Chem import AllChem


# Each entry: (description, [smarts, ...])
# Amine entries carry two SMARTS: one for aliphatic N ([N:1]) and one for
# aromatic N-H ([n:1]>>[nH:1]). The aromatic variant must place [nH:1] in
# the product so RDKit can kekulize the ring correctly after deprotection.
DEPROTECTIONS = OrderedDict([
    # Alcohol / Phenol — [#6:1] covers aliphatic C and aromatic C (phenols)
    ("tms_ether",       ("TMS ether (alcohol/phenol)",       ["[#6:1][O:2][Si](C)(C)C>>[#6:1][O:2]"])),
    ("tbs_ether",       ("TBS ether (alcohol/phenol)",       ["[#6:1][O:2][Si]([CH3])([CH3])C(C)(C)C>>[#6:1][O:2]"])),
    ("mom_ether",       ("MOM ether (alcohol/phenol)",       ["[#6:1][O:2][CH2]OC>>[#6:1][O:2]"])),
    ("bn_ether",        ("Bn ether (alcohol/phenol)",        ["[#6:1][O:2]Cc1ccccc1>>[#6:1][O:2]"])),
    ("pmb_ether",       ("PMB ether (alcohol/phenol)",       ["[#6:1][O:2]Cc1ccc(OC)cc1>>[#6:1][O:2]"])),
    ("ac_ester",        ("Acetate ester (alcohol/phenol)",   ["[#6:1][O:2]C(=O)[CH3]>>[#6:1][O:2]"])),
    ("thp_ether",       ("THP ether (alcohol/phenol)",       ["[#6:1][O:2]C1CCCCO1>>[#6:1][O:2]"])),
    # Amine — two SMARTS per entry: aliphatic N and aromatic N-H
    ("boc",             ("Boc (amine/N-H)",                  ["[N:1]C(=O)OC(C)(C)C>>[N:1]",
                                                              "[n:1]C(=O)OC(C)(C)C>>[nH:1]"])),
    ("cbz",             ("Cbz (amine/N-H)",                  ["[N:1]C(=O)OCc1ccccc1>>[N:1]",
                                                              "[n:1]C(=O)OCc1ccccc1>>[nH:1]"])),
    ("fmoc",            ("Fmoc (amine/N-H)",                 ["[N:1]C(=O)OCC1c2ccccc2-c2ccccc21>>[N:1]",
                                                              "[n:1]C(=O)OCC1c2ccccc2-c2ccccc21>>[nH:1]"])),
    ("ts_amine",        ("Ts (amine/N-H)",                   ["[N:1]S(=O)(=O)c1ccc(C)cc1>>[N:1]",
                                                              "[n:1]S(=O)(=O)c1ccc(C)cc1>>[nH:1]"])),
    ("ac_amide",        ("Acetamide (amine/N-H)",            ["[N:1]C(=O)[CH3]>>[N:1]",
                                                              "[n:1]C(=O)[CH3]>>[nH:1]"])),
    # Carboxylic acid
    ("methyl_ester",    ("Methyl ester (carboxylic acid)",   ["[C:1](=O)[O:2][CH3]>>[C:1](=O)[O:2]"])),
    ("ethyl_ester",     ("Ethyl ester (carboxylic acid)",    ["[C:1](=O)[O:2][CH2][CH3]>>[C:1](=O)[O:2]"])),
    ("tbu_ester",       ("tBu ester (carboxylic acid)",      ["[C:1](=O)[O:2]C(C)(C)C>>[C:1](=O)[O:2]"])),
    ("bn_ester",        ("Bn ester (carboxylic acid)",       ["[C:1](=O)[O:2]Cc1ccccc1>>[C:1](=O)[O:2]"])),
    # Aldehyde / Ketone
    ("aldehyde_acetal", ("1,3-Dioxolane acetal (aldehyde)",  ["[C;H1:1]([C:2])1OCCO1>>[C;H1:1]([C:2])=O"])),
    ("ketone_ketal",    ("1,3-Dioxolane ketal (ketone)",     ["[C;H0:1]([C:2])([C:3])1OCCO1>>[C;H0:1]([C:2])(=O)[C:3]"])),
    ("acetonide",       ("Acetonide (1,2-diol)",             ["[C:1]1[C:2]OC(C)(C)O1>>[C:1]([O])[C:2][O]"])),
    ("tms_enol",        ("TMS enol ether (ketone α)",        ["[C:1]=[C:2][O][Si](C)(C)C>>[C:1][C:2]=O"])),
])


def compile_rxns(smarts_list):
    rxns = []
    for sma in smarts_list:
        rxn = AllChem.ReactionFromSmarts(sma)
        if rxn is None:
            sys.exit(f"Error: invalid reaction SMARTS: {sma!r}")
        rxns.append((sma, rxn))
    return rxns


def apply_rxns_to_convergence(mol, rxns):
    """Iteratively apply reactions until no reaction fires.

    Each iteration applies the first matching reaction then restarts from
    the top of the reaction list. This prevents a later, broader SMARTS from
    firing on an intermediate produced by an earlier one in the same sweep.
    """
    changed = True
    while changed:
        changed = False
        for _sma, rxn in rxns:
            products = rxn.RunReactants((mol,))
            if not products:
                continue
            candidate = products[0][0]
            try:
                Chem.SanitizeMol(candidate)
                mol = candidate
                changed = True
                break  # restart from first reaction with updated mol
            except Exception:
                continue
    return mol


def copy_props(src, dst):
    """Copy molecule name and SD data tags from src to dst."""
    name = src.GetProp("_Name") if src.HasProp("_Name") else ""
    dst.SetProp("_Name", name)
    # GetProp returns the original text; GetPropsAsDict would convert numeric
    # strings and change them ("00123" -> "123").
    for k in src.GetPropNames():
        dst.SetProp(k, src.GetProp(k))


def main():
    parser = argparse.ArgumentParser(
        description="Transform molecules in an SDF file using reaction SMARTS.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Available -deprotect_<name> values:\n" + "\n".join(
            f"  {name:20s}  {desc}" for name, (desc, _) in DEPROTECTIONS.items()
        ) + (
            "\n\nWARNING: these patterns match more than their name says. Each is one\n"
            "reaction SMARTS with most neighbouring atoms unconstrained, so it also\n"
            "fires on other groups built from the same fragment (tms_ether strips TBS\n"
            "and TIPS; bn_ether strips benzyl esters; the ester flags cleave the\n"
            "matching carbamates) and on rings containing it, which can leave a\n"
            "fragment of the molecule. Check the output. See the README for examples."
        ),
    )

    parser.add_argument("-in",  dest="infile",  required=True, metavar="FILE", help="Input SDF file")
    parser.add_argument("-out", dest="outfile", required=True, metavar="FILE", help="Output SDF file")

    t = parser.add_argument_group("transformations (at least one required)")
    t.add_argument("-deprotect_all", action="store_true",
                   help="Apply all deprotection reactions to convergence")
    t.add_argument("-rxn_smarts", metavar="SMARTS",
                   help="Apply a custom reaction SMARTS to convergence")
    for name, (desc, _) in DEPROTECTIONS.items():
        t.add_argument(f"-deprotect_{name}", action="store_true", help=f"{desc}")

    h = parser.add_mutually_exclusive_group()
    h.add_argument("-makeHExplicit", action="store_true",
                   help="Add explicit hydrogens to each input mol before reaction")
    h.add_argument("-makeHImplicit", action="store_true",
                   help="Remove explicit hydrogens from each input mol before reaction")

    args = parser.parse_args()

    # Collect SMARTS to apply
    smarts_list = []
    if args.deprotect_all:
        for _, (_, smas) in DEPROTECTIONS.items():
            smarts_list.extend(smas)
    else:
        for name, (_, smas) in DEPROTECTIONS.items():
            if getattr(args, f"deprotect_{name}", False):
                smarts_list.extend(smas)
    if args.rxn_smarts:
        smarts_list.append(args.rxn_smarts)

    if not smarts_list:
        parser.error("no transformation specified; use -deprotect_all, -rxn_smarts, or -deprotect_<name>")

    rxns = compile_rxns(smarts_list)

    supplier = Chem.SDMolSupplier(args.infile)
    writer = Chem.SDWriter(args.outfile)

    n_total = n_transformed = n_failed = 0

    for mol in supplier:
        n_total += 1
        if mol is None:
            print(f"Warning: could not parse record {n_total}, skipping", file=sys.stderr)
            n_failed += 1
            continue

        if args.makeHExplicit:
            mol = Chem.AddHs(mol, addCoords=True)
        elif args.makeHImplicit:
            mol = Chem.RemoveHs(mol)

        orig_smi = Chem.MolToSmiles(mol)
        result = apply_rxns_to_convergence(mol, rxns)
        copy_props(mol, result)

        if Chem.MolToSmiles(result) != orig_smi:
            n_transformed += 1

        writer.write(result)

    writer.close()
    print(f"Processed {n_total} molecules: {n_transformed} transformed, {n_failed} failed.",
          file=sys.stderr)


if __name__ == "__main__":
    main()
