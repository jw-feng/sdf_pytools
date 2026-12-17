# sdf_pytools

Command-line tools for working with SDF files, built on [RDKit](https://www.rdkit.org/).
Each tool does one job: convert, filter, sort, merge, edit tags, transform, or
align. Most of them can be chained together with Unix pipes.

| Command | What it does |
|---|---|
| `tab2sdf` | Convert a delimited file with a SMILES column to SDF |
| `sdf2tab` | Convert SDF tags to CSV or another delimited format |
| `sdf_tag_tool` | Add, remove, rename, copy, reorder, and reformat SD tags |
| `sdf_sorter` | Sort records by one or more tags |
| `sdf_smarts_grep` | Keep or drop molecules that match a SMARTS pattern |
| `sdf_tab_merger` | Add columns from a delimited file to an SDF, matched on a shared value |
| `sdf_sdf_merger` | Add tags from a second SDF, matched on a shared value |
| `sdf_transform` | Apply reaction SMARTS, including built-in deprotections |
| `sdf_2d_align` | Align 2D depictions to a template |
| `sdf_3d_align` | Align 3D structures to one or more references |

Run any command with `-h` for its options. `sdf_sorter` has no `-h`; its options
are [listed below](#sorting).

## Installation

You need [conda](https://docs.conda.io/en/latest/miniconda.html).

```bash
git clone https://github.com/jw-feng/sdf_pytools.git
cd sdf_pytools
./install.sh --create-env     # new "sdf_pytools" env with Python, RDKit, NumPy, and pytest
conda activate sdf_pytools
```

To use an environment you already have:

```bash
./install.sh --env myenv --core
```

The commands are installed in editable mode, so keep the repository folder where
it is. `./install.sh` on its own shows what is installed, and
`./install.sh --help` lists every option.

## Quick start

Create a small tab-delimited file. The first column must contain the SMILES:

```bash
printf 'SMILES\tID\tScore\n' > mols.tsv
printf 'CCO\tM1\t2.5\nc1ccccc1O\tM2\t10.1\nCc1ccccc1\tM3\t7.25\n' >> mols.tsv
```

Convert it to SDF, keep the aromatic molecules, sort by score, and write a CSV:

```bash
tab2sdf -in mols.tsv -out .sdf \
  | sdf_smarts_grep -in .sdf -out .sdf 'c1ccccc1' \
  | sdf_sorter -in .sdf -out .sdf -numeric -desc -sortTag Score \
  | sdf2tab -in - -tags 'ID|Score|SMILES'
```

```
ID,Score,SMILES
M2,10.1,Oc1ccccc1
M3,7.25,Cc1ccccc1
```

### Pipes

Use `.sdf` as the file name to read from stdin or write to stdout. There are
three exceptions:

- `sdf2tab` reads stdin with `-in -`, and writes to stdout unless you give `-out`.
- `sdf_tab_merger` reads its table from stdin with `-tab -`.
- `sdf_transform` only reads and writes files.

## Examples

These continue from the quick start, using an SDF file made from the same table:

```bash
tab2sdf -in mols.tsv -out mols.sdf
```

### Editing tags

In `-rename` and `-copy`, the new name comes first (`new=old`). `TITLE` refers to
the molecule name.

```bash
sdf_tag_tool -in mols.sdf -out tagged.sdf \
  -rename 'Value=Score' -title ID -add 'Source=demo' -format 'Label={ID} ({Value:r1})'
```

### Sorting

`-numeric`, `-string`, `-asc`, and `-desc` apply to every `-sortTag` **after**
them, so put them first. The default is alphabetical and ascending. Records
without a value sort last in numeric sorts.

```bash
sdf_sorter -in mols.sdf -out top2.sdf -numeric -desc -sortTag Score -maxOut 2
```

`-limitRepeats TAG=N` keeps at most N records in a row with the same value of `TAG`.

### Filtering

```bash
sdf_smarts_grep -in mols.sdf -out alcohols.sdf '[OX2H]'
sdf_smarts_grep -in mols.sdf -out others.sdf -v '[OX2H]'
```

### Merging data

Add the columns of a CSV file to the matching molecules:

```bash
printf 'Name,Batch\nM1,B7\nM3,B9\n' > batches.csv
sdf_tab_merger -sdf mols.sdf -tab batches.csv -sep , -out merged.sdf \
  -mergeTag ID -mergeCol Name
```

If several rows match a molecule, the last one is used. Change this with `-mergeMode`.

Add the tags of a second SDF file. Tags already in the master file are kept, and
molecules found only in the second file are added at the end:

```bash
sdf_sdf_merger -master mols.sdf -second tagged.sdf -out combined.sdf \
  -masterTag ID -secondTag ID
```

### Transforming structures

Remove protecting groups, or apply your own reaction SMARTS. `sdf_transform -h`
lists the built-in deprotections.

```bash
sdf_transform -in mols.sdf -out deprotected.sdf -deprotect_boc -deprotect_tbs_ether
sdf_transform -in mols.sdf -out methoxy.sdf -rxn_smarts '[c:1][OH:2]>>[c:1][O:2]C'
```

Reactions are repeated until nothing changes, so avoid a reaction whose product
can react again without end.

**The built-in deprotections match more than their name says.** Each one is a
single reaction SMARTS that leaves most neighbouring atoms unconstrained, so it
also fires on other groups that contain the same fragment. Check the output
before trusting it, and prefer `-rxn_smarts` with a pattern you have verified.
Examples, all from the current version:

| Flag | Input | Gives | Should be |
|---|---|---|---|
| `-deprotect_tms_ether` | `CCO[Si](C)(C)C(C)(C)C` (TBS ether) | `CCO` | unchanged |
| `-deprotect_bn_ether` | `CC(=O)OCc1ccccc1` (Bn ester) | `CC(=O)O` | unchanged |
| `-deprotect_tbu_ester` | `CCNC(=O)OC(C)(C)C` (Boc carbamate) | `CCNC(=O)O` | unchanged |
| `-deprotect_ac_amide` | `CC(=O)NC(C)C(=O)O` (N-acetyl alanine) | `CC(N)C(=O)O` | unchanged |
| `-deprotect_bn_ether` | `O=C1OCc2ccccc12` (phthalide) | `O=CO` | unchanged |
| `-deprotect_mom_ether` | `C1OCC2CCCCC2O1` (cyclic acetal) | `CCCCCCO` | unchanged |

The first four cleave a different group that shares the fragment: `tms_ether`
also strips TBS and TIPS, `bn_ether` also strips PMB ethers and benzyl esters,
the ester flags also cleave the matching carbamates, and `ac_amide` cleaves any
acetamide, including a peptide-like one. The last two match a ring and open it,
which can leave a fragment of the original molecule.

Substituents are not checked either, so `-deprotect_bn_ether` turns the
1-phenylethyl ether `CCOC(C)c1ccccc1` into `CCO`.

### Aligning

`-templates` takes an SDF file or a SMARTS pattern:

```bash
sdf_2d_align -in mols.sdf -out depicted.sdf -templates 'c1ccccc1'
```

`sdf_3d_align` needs 3D coordinates. It matches on the maximum common
substructure by default; use `-method` to choose `sss`, `clique`, or `fss`
instead. Without `-ref`, the first molecule in the input is the reference.

```
sdf_3d_align -in poses.sdf -ref reference.sdf -out aligned.sdf -rmsdTag RMSD
```

## Good to know

- Most tools skip records that RDKit can't parse, and some do so without a
  warning. Compare record counts if every record matters.
- If a record contains the same tag twice, RDKit keeps only the last value.
- `sdf_sorter` and `sdf_sdf_merger` (for `-second`) hold molecules in memory.

## Tests

```bash
python -m pytest tests
```

## License and credits

sdf_pytools is licensed under the [GNU General Public License v3.0](LICENSE).

The tools are Python/RDKit versions of programs from two open-source projects
that use the OpenEye toolkits:

- [autocorrelator](https://github.com/chemalot/autocorrelator) (GPL-3.0)
- [chemalot](https://github.com/chemalot/chemalot), Copyright 2008-2015 Genentech Inc.
  ([Apache-2.0](LICENSES/Apache-2.0.txt))

[NOTICE](NOTICE) lists the original program for each tool. This project is not
affiliated with or endorsed by the authors of either one.
