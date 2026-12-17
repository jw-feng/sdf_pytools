#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 JW Feng
#
# Ported from SDFAlign.java in chemalot, https://github.com/chemalot/chemalot
# Copyright 2008-2015 Genentech Inc., Apache License 2.0
# (see LICENSES/Apache-2.0.txt).
# Modified 2026: rewritten in Python with RDKit. See NOTICE.
"""Align 3D molecules in an SDF file to one or more reference molecules.

Usage:
    sdf_3d_align.py -in FILE -out FILE [-ref FILE] [-method mcs|sss|clique|fss]
                 [-rmsdTag TAG] [-atomDeviationTag TAG] [-mirror]
                 [-atomMatch none|hcount|noAromatic] [-bondMatch none|default]
                 [-keepCoreHydrogens] [-outputMol aligned|original]
                 [-doNotOptimize] [-atomMapTags TAG1|TAG2] [-atomTypeTag TAG]
                 [-quiet]

Methods:
    mcs    Maximum Common Substructure (default)
    sss    Substructure Search
    clique Ring-constrained MCS (approximates clique-based alignment)
    fss    Full Shape Similarity: all-atom Kabsch alignment (ref and probe must
           have the same number of heavy atoms)

Use '.sdf' as -in to read from stdin; '.sdf' as -out to write to stdout.
"""

import argparse
import copy
import math
import sys
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdFMCS


# ── data containers ────────────────────────────────────────────────────────────

@dataclass
class _RefMol:
    mol: object
    atom_data: Dict[str, Dict[int, str]] = field(default_factory=dict)
    n_heavy: int = 0


@dataclass
class _AlignResult:
    rmsd: float = math.inf
    n_match: int = -1
    n_heavy_ref: int = -1
    atom_dists: Optional[List[float]] = None
    atom_info: Optional[Dict[str, List[Optional[str]]]] = None


# ── geometry helpers ───────────────────────────────────────────────────────────

def _kabsch(P: np.ndarray, Q: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
    """Kabsch algorithm. Returns (rmsd, R, t) minimizing ||P @ R.T + t - Q||."""
    P_mean = P.mean(axis=0)
    Q_mean = Q.mean(axis=0)
    P_c = P - P_mean
    Q_c = Q - Q_mean
    H = P_c.T @ Q_c
    U, _, Vt = np.linalg.svd(H)
    d = np.linalg.det(Vt.T @ U.T)
    D = np.diag([1.0, 1.0, d])
    R = Vt.T @ D @ U.T
    t = Q_mean - P_mean @ R.T
    P_new = P @ R.T + t
    rmsd = float(np.sqrt(((P_new - Q) ** 2).sum(axis=1).mean()))
    return rmsd, R, t


def _rmsd_no_opt(P: np.ndarray, Q: np.ndarray) -> float:
    """RMSD of current positions without any superimposition."""
    return float(np.sqrt(((P - Q) ** 2).sum(axis=1).mean()))


def _apply_transform(mol, R: np.ndarray, t: np.ndarray) -> None:
    """Apply rotation R and translation t to every atom in mol's conformer."""
    conf = mol.GetConformer()
    for i in range(mol.GetNumAtoms()):
        pos = conf.GetAtomPosition(i)
        p = np.array([pos.x, pos.y, pos.z])
        new_p = p @ R.T + t
        conf.SetAtomPosition(i, new_p.tolist())


def _mirror_mol(mol):
    """Return a deep copy of mol with x-coordinates negated."""
    m = copy.deepcopy(mol)
    conf = m.GetConformer()
    for i in range(m.GetNumAtoms()):
        pos = conf.GetAtomPosition(i)
        conf.SetAtomPosition(i, (-pos.x, pos.y, pos.z))
    return m


def _is_chiral(mol) -> bool:
    """Return True if mol has a chiral center (ignoring trivalent N, like Java)."""
    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    for atom in mol.GetAtoms():
        if atom.GetChiralTag() == Chem.rdchem.ChiralType.CHI_UNSPECIFIED:
            continue
        # Ignore stereo on non-quaternary N (amines etc.)
        if atom.GetAtomicNum() == 7 and atom.GetTotalDegree() < 4:
            continue
        return True
    return False


def _heavy_atom_count(mol) -> int:
    return sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() != 1)


def _heavy_coords(mol) -> np.ndarray:
    """Return (N, 3) array of heavy-atom coordinates in atom-index order."""
    conf = mol.GetConformer()
    coords = []
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() != 1:
            p = conf.GetAtomPosition(atom.GetIdx())
            coords.append([p.x, p.y, p.z])
    return np.array(coords, dtype=float)


def _format_rmsd(v: float) -> str:
    return f"{v:.3g}"


# ── reference loading ──────────────────────────────────────────────────────────

def _check_atom_type_tag(ref_mol, atom_type_tag: Optional[str]) -> None:
    if not atom_type_tag or not ref_mol.HasProp(atom_type_tag):
        return
    types_csv = ref_mol.GetProp(atom_type_tag)
    if not types_csv.strip():
        return
    types = [t.strip().lower() for t in types_csv.split(",")]
    n_mol = ref_mol.GetNumAtoms()
    if n_mol < len(types):
        print(
            f"Error: mol '{ref_mol.GetProp('_Name')}' has fewer atoms ({n_mol}) "
            f"than listed in atomTypeTag ({len(types)})",
            file=sys.stderr,
        )
        sys.exit(1)
    if n_mol > len(types):
        print(
            f"Warning: mol '{ref_mol.GetProp('_Name')}' has more atoms ({n_mol}) "
            f"than listed in atomTypeTag ({len(types)})",
            file=sys.stderr,
        )
    for atom in ref_mol.GetAtoms():
        idx = atom.GetIdx()
        if idx >= len(types) or not types[idx]:
            continue
        sym = Chem.GetPeriodicTable().GetElementSymbol(atom.GetAtomicNum()).lower()
        if sym != types[idx]:
            print(
                f"Warning: mol '{ref_mol.GetProp('_Name')}' atom type mismatch at "
                f"idx {idx}: '{sym}' != '{types[idx]}'",
                file=sys.stderr,
            )
            return


def _attach_atom_data(ref_mol, atom_info_tags: List[str], atom_type_tag: Optional[str]) -> Dict[str, Dict[int, str]]:
    """Parse per-atom CSV values from SD tags. Returns {tag: {atom_idx: value}}."""
    _check_atom_type_tag(ref_mol, atom_type_tag)
    atom_data: Dict[str, Dict[int, str]] = {}
    for tag in atom_info_tags:
        if not ref_mol.HasProp(tag):
            continue
        csv_val = ref_mol.GetProp(tag)
        if not csv_val.strip():
            continue
        vals = [v.strip() for v in csv_val.split(",")]
        n = ref_mol.GetNumAtoms()
        if len(vals) != n:
            name = ref_mol.GetProp("_Name") if ref_mol.HasProp("_Name") else ""
            print(
                f"Warning: mol '{name}' tag={tag}: {len(vals)} values != {n} atoms",
                file=sys.stderr,
            )
        atom_data[tag] = {i: vals[i] for i in range(min(len(vals), n))}
    return atom_data


def _load_refs(
    ref_file: Optional[str],
    keep_h: bool,
    atom_info_tags: List[str],
    atom_type_tag: Optional[str],
) -> List[_RefMol]:
    if ref_file is None:
        return []
    supplier = Chem.SDMolSupplier(ref_file, removeHs=False)
    refs: List[_RefMol] = []
    for mol in supplier:
        if mol is None:
            continue
        if not keep_h:
            mol = Chem.RemoveHs(mol)
        atom_data = _attach_atom_data(mol, atom_info_tags, atom_type_tag)
        refs.append(_RefMol(mol=mol, atom_data=atom_data, n_heavy=_heavy_atom_count(mol)))
    if not refs:
        print(f"Error: reference file '{ref_file}' had no valid entries", file=sys.stderr)
        sys.exit(1)
    return refs


# ── atom-map helpers ───────────────────────────────────────────────────────────

def _filter_heavy_map(probe, ref, atom_map: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """Keep only pairs where both probe and ref atoms are heavy."""
    return [
        (pi, ri) for pi, ri in atom_map
        if probe.GetAtomWithIdx(pi).GetAtomicNum() != 1
        and ref.GetAtomWithIdx(ri).GetAtomicNum() != 1
    ]


def _coords_for_map(mol_conf, ref_conf, heavy_map: List[Tuple[int, int]]) -> Tuple[np.ndarray, np.ndarray]:
    P = np.array([[*mol_conf.GetAtomPosition(pi)] for pi, _ in heavy_map], dtype=float)
    Q = np.array([[*ref_conf.GetAtomPosition(ri)] for _, ri in heavy_map], dtype=float)
    return P, Q


# ── base aligner ───────────────────────────────────────────────────────────────

class _BaseAligner:
    ALIGN_SIZE_TAG = "AlignSize"
    ALIGN_PCT_TAG  = "AlignPct"

    def __init__(
        self,
        refs: List[_RefMol],
        output_mol: str,
        rmsd_tag: Optional[str],
        atom_dev_tag: Optional[str],
        atom_info_tags: List[str],
        do_optimize: bool,
        do_mirror: bool,
        quiet: bool,
    ):
        self._refs = refs
        self._output_mol = output_mol
        self._rmsd_tag = rmsd_tag
        self._atom_dev_tag = atom_dev_tag
        self._atom_info_tags = atom_info_tags
        self._do_optimize = do_optimize
        self._do_mirror = do_mirror
        self._quiet = quiet

    def _get_atom_maps(self, probe) -> List[List[List[Tuple[int, int]]]]:
        """Return one list of atom-map lists per reference molecule.

        Each atom map is [(probe_idx, ref_idx), ...] for ALL atoms (Hs included).
        Heavy-atom filtering happens later.
        """
        raise NotImplementedError

    def _do_align(self, probe, min_rmsd: float, warn_no_match: bool) -> _AlignResult:
        all_maps = self._get_atom_maps(probe)
        conf_p = probe.GetConformer()

        best_rmsd = min_rmsd
        best_R: Optional[np.ndarray] = None
        best_t: Optional[np.ndarray] = None
        best_atom_map: Optional[List[Tuple[int, int]]] = None
        best_ref_idx = -1
        n_match_best = -1
        n_heavy_ref_best = -1
        found_match = False

        for ref_idx, ref_mol_obj in enumerate(self._refs):
            ref = ref_mol_obj.mol
            conf_r = ref.GetConformer()
            ref_maps = all_maps[ref_idx]

            for atom_map in ref_maps:
                heavy_map = _filter_heavy_map(probe, ref, atom_map)
                if not heavy_map:
                    continue
                found_match = True

                P, Q = _coords_for_map(conf_p, conf_r, heavy_map)

                if self._do_optimize:
                    rmsd, R, t = _kabsch(P, Q)
                else:
                    rmsd = _rmsd_no_opt(P, Q)
                    R = t = None

                if rmsd < best_rmsd:
                    best_rmsd = rmsd
                    best_R = R
                    best_t = t
                    best_atom_map = heavy_map
                    best_ref_idx = ref_idx
                    n_match_best = len(heavy_map)
                    n_heavy_ref_best = ref_mol_obj.n_heavy

        # Apply best transform
        if best_R is not None and self._do_optimize:
            _apply_transform(probe, best_R, best_t)
        elif not found_match and warn_no_match and not self._quiet:
            print("sdfAlign: No match", file=sys.stderr)

        # Compute per-atom distances and info from (now-transformed) probe coords
        atom_dists = None
        atom_info = None
        if best_atom_map is not None:
            ref_obj = self._refs[best_ref_idx]
            ref = ref_obj.mol
            conf_p2 = probe.GetConformer()
            conf_r2 = ref.GetConformer()

            if self._atom_dev_tag:
                atom_dists = [-1.0] * probe.GetNumAtoms()
                for pi, ri in best_atom_map:
                    pp = conf_p2.GetAtomPosition(pi)
                    rp = conf_r2.GetAtomPosition(ri)
                    atom_dists[pi] = math.sqrt(
                        (pp.x - rp.x) ** 2 + (pp.y - rp.y) ** 2 + (pp.z - rp.z) ** 2
                    )

            if self._atom_info_tags:
                atom_info = {}
                for tag in self._atom_info_tags:
                    per_atom: List[Optional[str]] = [None] * probe.GetNumAtoms()
                    tag_data = ref_obj.atom_data.get(tag, {})
                    for pi, ri in best_atom_map:
                        val = tag_data.get(ri)
                        if val is not None:
                            per_atom[pi] = val
                    atom_info[tag] = per_atom

        return _AlignResult(
            rmsd=best_rmsd,
            n_match=n_match_best,
            n_heavy_ref=n_heavy_ref_best,
            atom_dists=atom_dists,
            atom_info=atom_info,
        )

    def align(self, probe) -> None:
        original = copy.deepcopy(probe)

        best = self._do_align(probe, math.inf, True)

        if self._do_mirror and not _is_chiral(probe):
            mirror = _mirror_mol(original)
            mirror_result = self._do_align(mirror, best.rmsd, False)
            if mirror_result.rmsd < best.rmsd:
                # Copy mirror's coordinates into probe
                conf_m = mirror.GetConformer()
                conf_p = probe.GetConformer()
                for i in range(probe.GetNumAtoms()):
                    conf_p.SetAtomPosition(i, conf_m.GetAtomPosition(i))
                best = mirror_result

        if self._output_mol == "original":
            conf_o = original.GetConformer()
            conf_p = probe.GetConformer()
            for i in range(probe.GetNumAtoms()):
                conf_p.SetAtomPosition(i, conf_o.GetAtomPosition(i))

        self._write_tags(probe, best)

    def _write_tags(self, probe, result: _AlignResult) -> None:
        if result.rmsd < math.inf and self._rmsd_tag:
            probe.SetProp(self._rmsd_tag, _format_rmsd(result.rmsd))
            probe.SetProp(self.ALIGN_SIZE_TAG, str(result.n_match))
            probe.SetProp(
                self.ALIGN_PCT_TAG,
                f"{100.0 * result.n_match / result.n_heavy_ref:.1f}",
            )

        if result.atom_dists is not None:
            parts = ["" if d < 0 else _format_rmsd(d) for d in result.atom_dists]
            probe.SetProp(self._atom_dev_tag, ",".join(parts))

        if result.atom_info is not None:
            for tag, vals in result.atom_info.items():
                parts = [v if v is not None else "" for v in vals]
                if any(parts):
                    probe.SetProp(tag, ",".join(parts))


# ── MCS aligner ────────────────────────────────────────────────────────────────

class _MCSAligner(_BaseAligner):
    def __init__(
        self,
        refs: List[_RefMol],
        *,
        atom_compare=rdFMCS.AtomCompare.CompareElements,
        bond_compare=rdFMCS.BondCompare.CompareOrder,
        ring_matches_ring_only: bool = False,
        complete_rings_only: bool = False,
        **kw,
    ):
        super().__init__(refs, **kw)
        self._atom_compare = atom_compare
        self._bond_compare = bond_compare
        self._ring_matches_ring_only = ring_matches_ring_only
        self._complete_rings_only = complete_rings_only

    def _get_atom_maps(self, probe) -> List[List[List[Tuple[int, int]]]]:
        result_maps = []
        for ref_obj in self._refs:
            ref = ref_obj.mol
            try:
                mcs_result = rdFMCS.FindMCS(
                    [ref, probe],
                    atomCompare=self._atom_compare,
                    bondCompare=self._bond_compare,
                    maximizeBonds=True,
                    ringMatchesRingOnly=self._ring_matches_ring_only,
                    completeRingsOnly=self._complete_rings_only,
                    timeout=30,
                )
            except Exception:
                result_maps.append([])
                continue

            if mcs_result.numAtoms == 0:
                result_maps.append([])
                continue

            mcs_mol = Chem.MolFromSmarts(mcs_result.smartsString)
            if mcs_mol is None:
                result_maps.append([])
                continue

            ref_hits = ref.GetSubstructMatches(mcs_mol, uniquify=True)
            probe_hits = probe.GetSubstructMatches(mcs_mol, uniquify=True)

            if not ref_hits or not probe_hits:
                result_maps.append([])
                continue

            # Use first ref hit (ref is fixed); all probe hits give different alignments
            r_hit = ref_hits[0]
            maps = [
                [(p_hit[i], r_hit[i]) for i in range(len(p_hit))]
                for p_hit in probe_hits
            ]
            result_maps.append(maps)

        return result_maps


# ── SSS aligner ────────────────────────────────────────────────────────────────

class _SSSAligner(_BaseAligner):
    def _get_atom_maps(self, probe) -> List[List[List[Tuple[int, int]]]]:
        result_maps = []
        for ref_obj in self._refs:
            ref = ref_obj.mol
            hits = probe.GetSubstructMatches(ref, uniquify=True)
            if not hits:
                result_maps.append([])
                continue
            # hit[i] = probe atom idx for ref atom i
            maps = [[(hit[i], i) for i in range(ref.GetNumAtoms())] for hit in hits]
            result_maps.append(maps)
        return result_maps


# ── Clique aligner (ring-constrained MCS) ─────────────────────────────────────

class _CliqueAligner(_MCSAligner):
    def __init__(self, refs: List[_RefMol], *, min_atoms: int = 3, **kw):
        super().__init__(
            refs,
            ring_matches_ring_only=True,
            complete_rings_only=True,
            **kw,
        )
        self._min_atoms = min_atoms

    def _get_atom_maps(self, probe) -> List[List[List[Tuple[int, int]]]]:
        all_maps = super()._get_atom_maps(probe)
        # Filter out maps smaller than min_atoms (mirrors OECliqueSearch.SetMinAtoms)
        return [
            [m for m in ref_maps if len(m) >= self._min_atoms]
            for ref_maps in all_maps
        ]


# ── FSS aligner (Kabsch, no atom mapping) ─────────────────────────────────────

class _FSSAligner:
    ALIGN_SIZE_TAG = "AlignSize"
    ALIGN_PCT_TAG  = "AlignPct"

    def __init__(
        self,
        refs: List[_RefMol],
        output_mol: str,
        rmsd_tag: Optional[str],
        do_optimize: bool,
        do_mirror: bool,
        quiet: bool,
    ):
        self._refs = refs
        self._output_mol = output_mol
        self._rmsd_tag = rmsd_tag
        self._do_optimize = do_optimize
        self._do_mirror = do_mirror
        self._quiet = quiet

    def _fss_best(self, probe, min_rmsd: float) -> Tuple[float, Optional[np.ndarray], Optional[np.ndarray]]:
        best_rmsd = min_rmsd
        best_R = best_t = None
        n_probe = _heavy_atom_count(probe)

        for ref_obj in self._refs:
            if ref_obj.n_heavy != n_probe:
                continue
            P = _heavy_coords(probe)
            Q = _heavy_coords(ref_obj.mol)
            if self._do_optimize:
                rmsd, R, t = _kabsch(P, Q)
            else:
                rmsd = _rmsd_no_opt(P, Q)
                R = t = None
            if rmsd < best_rmsd:
                best_rmsd = rmsd
                best_R = R
                best_t = t

        return best_rmsd, best_R, best_t

    def align(self, probe) -> None:
        original = copy.deepcopy(probe)

        best_rmsd, best_R, best_t = self._fss_best(probe, math.inf)

        if best_R is not None and self._do_optimize:
            _apply_transform(probe, best_R, best_t)

        if self._do_mirror and not _is_chiral(probe):
            mirror = _mirror_mol(original)
            mirror_rmsd, mirror_R, mirror_t = self._fss_best(mirror, best_rmsd)
            if mirror_rmsd < best_rmsd:
                if mirror_R is not None and self._do_optimize:
                    _apply_transform(mirror, mirror_R, mirror_t)
                conf_m = mirror.GetConformer()
                conf_p = probe.GetConformer()
                for i in range(probe.GetNumAtoms()):
                    conf_p.SetAtomPosition(i, conf_m.GetAtomPosition(i))
                best_rmsd = mirror_rmsd

        if self._output_mol == "original":
            conf_o = original.GetConformer()
            conf_p = probe.GetConformer()
            for i in range(probe.GetNumAtoms()):
                conf_p.SetAtomPosition(i, conf_o.GetAtomPosition(i))

        if best_rmsd < math.inf and self._rmsd_tag:
            probe.SetProp(self._rmsd_tag, _format_rmsd(best_rmsd))
            n_heavy = _heavy_atom_count(probe)
            probe.SetProp(self.ALIGN_SIZE_TAG, str(n_heavy))
            probe.SetProp(self.ALIGN_PCT_TAG, "100.0")
        elif best_rmsd == math.inf and not self._quiet:
            print("sdfAlign: No match (FSS requires same heavy-atom count)", file=sys.stderr)


# ── I/O helpers ────────────────────────────────────────────────────────────────

def _open_input(path: str):
    if path == ".sdf":
        return Chem.ForwardSDMolSupplier(sys.stdin.buffer, removeHs=False)
    return Chem.ForwardSDMolSupplier(open(path, "rb"), removeHs=False)


def _open_output(path: str):
    if path == ".sdf":
        return Chem.SDWriter(sys.stdout)
    return Chem.SDWriter(path)


# ── CLI ────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "sdfAlign: Align 3D molecules in an SDF to a reference using MCS, SSS, clique, or FSS.\n"
            "The method that gives the lowest RMSD across all reference molecules is used."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("-in",  dest="infile",  required=True,
                        help="Input SDF file ('.sdf' for stdin)")
    parser.add_argument("-out", dest="outfile", required=True,
                        help="Output SDF file ('.sdf' for stdout)")
    parser.add_argument("-ref", dest="reffile", default=None,
                        help="Reference molecule SDF (default: first molecule in -in)")
    parser.add_argument("-method", dest="method", default="mcs",
                        help="fss|sss|MCS|clique (default: mcs)")
    parser.add_argument("-mirror", action="store_true",
                        help="Try mirror image for achiral molecules; keep best RMSD")
    parser.add_argument("-rmsdTag", dest="rmsd_tag", default=None,
                        help="SD tag name for RMSD output")
    parser.add_argument("-atomDeviationTag", dest="atom_dev_tag", default=None,
                        help="SD tag for comma-separated per-atom distances")
    parser.add_argument("-atomMatch", dest="atom_match", default="",
                        help="none|hcount|noAromatic atom matching options")
    parser.add_argument("-bondMatch", dest="bond_match", default="",
                        help="none|default bond matching options")
    parser.add_argument("-keepCoreHydrogens", action="store_true",
                        help="Keep H atoms in the reference matching core")
    parser.add_argument("-outputMol", dest="output_mol", default="aligned",
                        help="aligned|original (default: aligned)")
    parser.add_argument("-doNotOptimize", action="store_true",
                        help="Compute RMSD without moving/optimizing the overlay")
    parser.add_argument("-atomMapTags", dest="atom_map_tags", default=None,
                        help="'|'-separated SD tags with per-atom CSV values to remap")
    parser.add_argument("-atomTypeTag", dest="atom_type_tag", default=None,
                        help="SD tag with comma-separated atom types for validation")
    parser.add_argument("-quiet", action="store_true",
                        help="Suppress warning messages")
    args = parser.parse_args()

    method = args.method.lower()
    if method not in ("fss", "sss", "mcs", "clique"):
        print(f"Error: unknown method '{args.method}'; choose fss|sss|MCS|clique", file=sys.stderr)
        sys.exit(1)

    output_mol = args.output_mol.lower()
    if output_mol not in ("aligned", "original"):
        print(f"Error: -outputMol must be 'aligned' or 'original'", file=sys.stderr)
        sys.exit(1)

    if args.atom_dev_tag and method == "fss":
        print("Error: -atomDeviationTag is not supported for method=fss", file=sys.stderr)
        sys.exit(1)

    atom_info_tags: List[str] = []
    if args.atom_map_tags:
        if method == "fss":
            print("Error: -atomMapTags is not supported for method=fss", file=sys.stderr)
            sys.exit(1)
        if args.reffile is None:
            print("Error: -atomMapTags only works with -ref", file=sys.stderr)
            sys.exit(1)
        atom_info_tags = [t for t in args.atom_map_tags.split("|") if t]

    # Parse atomMatch / bondMatch options (mirrors Java's '|' + str + '|' pattern)
    am = "|" + args.atom_match.lower() + "|"
    bm = "|" + args.bond_match.lower() + "|"

    atom_compare = rdFMCS.AtomCompare.CompareElements
    bond_compare = rdFMCS.BondCompare.CompareOrder

    if am.startswith("|none"):
        atom_compare = rdFMCS.AtomCompare.CompareAny
    if "|hcount|" in am:
        if not args.quiet:
            print(
                "Warning: -atomMatch hcount is approximated as element-only matching",
                file=sys.stderr,
            )
    if "|noaromatic|" in am:
        bond_compare = rdFMCS.BondCompare.CompareAny

    if bm.startswith("|none"):
        bond_compare = rdFMCS.BondCompare.CompareAny

    do_optimize = not args.doNotOptimize

    refs = _load_refs(args.reffile, args.keepCoreHydrogens, atom_info_tags, args.atom_type_tag)

    supplier = _open_input(args.infile)
    writer = _open_output(args.outfile)

    common_kw = dict(
        output_mol=output_mol,
        rmsd_tag=args.rmsd_tag,
        atom_dev_tag=args.atom_dev_tag,
        atom_info_tags=atom_info_tags,
        do_optimize=do_optimize,
        do_mirror=args.mirror,
        quiet=args.quiet,
    )

    aligner = None
    first_mol = None

    for mol in supplier:
        if mol is None:
            continue

        # Build aligner lazily; if no -ref, use first molecule as reference
        if aligner is None:
            if not refs:
                ref_mol = Chem.RemoveHs(mol) if not args.keepCoreHydrogens else copy.deepcopy(mol)
                ref_obj = _RefMol(mol=ref_mol, n_heavy=_heavy_atom_count(ref_mol))
                refs = [ref_obj]
                first_mol = mol  # write first mol as-is after alignment of the rest

            mcs_kw = dict(atom_compare=atom_compare, bond_compare=bond_compare)

            if method == "mcs":
                aligner = _MCSAligner(refs, **mcs_kw, **common_kw)
            elif method == "sss":
                aligner = _SSSAligner(refs, **common_kw)
            elif method == "clique":
                aligner = _CliqueAligner(refs, **mcs_kw, **common_kw)
            else:  # fss
                aligner = _FSSAligner(
                    refs,
                    output_mol=output_mol,
                    rmsd_tag=args.rmsd_tag,
                    do_optimize=do_optimize,
                    do_mirror=args.mirror,
                    quiet=args.quiet,
                )

            if first_mol is not None:
                # First mol is used as ref; align and write it (self-alignment → RMSD=0)
                aligner.align(mol)
                writer.write(mol)
                continue

        aligner.align(mol)
        writer.write(mol)

    writer.close()


if __name__ == "__main__":
    main()
