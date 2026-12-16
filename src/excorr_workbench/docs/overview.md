# ExCorr 2.0 and the ExCorr Workbench

ExCorr 2.0 is a database of corrosion inhibitors and other corrosion modulators taken from the literature. One row is
one inhibition efficiency (IE, in percent; the workbench shows it as inhibition power IP = -log10(1 - IE/100), with
IE in brackets) of one compound on one metal in one medium under one set of conditions,
measured by one method, together with its source: the DOI of the paper and the `locator`, the place in the paper
(table, row and column, or the sentence) where the value stands.

The build of 2 December 2026 (file hash beginning `f51ccae9a5cf`) has 62,858 rows. 58,723 of them are valid values,
and 57,040 are in the default filter (one compound dissolved in the test medium, on a bare metal; see the page
`data`). These come from 2,593 papers and cover 4,451 distinct structures (4,221 compounds). Iron and steel make up
74 % of the default filter, hydrochloric acid 57 %.

## Where the values come from

ExCorr 1, CORDATA and the collection of Gong, Zhang and Ma (2026) were used to find papers. The values were then read
again from the papers by language models under written protocols, where the paper was available, and a literature
search added further sources. Where a collection and the paper differ, ExCorr 2.0 holds the reading of the paper. The
values were read by language models; a check by hand of a random sample of 20 papers found no wrong value, which
excludes frequent errors but not rare ones (page `limits`).

## The workbench

The ExCorr Workbench is a local application for this table. It runs on your own computer, opens in the browser,
and needs no account. Installed with the Windows installer, it opens in a window of its own (Microsoft Edge without
address bar and tabs): closing all its windows, or the link *quit* at the bottom of a page, stops it; links to papers
open in your default browser; and `"window": false` in the settings file `%APPDATA%\ExCorrWorkbench\config.json`
brings back the default browser. The data file is not part of the program: it is downloaded once from the ExCorr 2.0 release
(the only time the workbench needs the internet), or you choose a copy you already have.

What this version does:

| part | what it does |
|---|---|
| data view | all rows (the column DF marks the default filter), filters (compound name or SMILES, DOI, year, IP, source block, base metal, alloy family, medium, method), every column of a row with its source |
| agent link | Claude Desktop reads the data, searches structures, compares compounds inside papers and reads these pages (page `agent`) |
| chemical space map | one point per structure, coloured by IP (accelerators turn red; colour limits IP -1 and 2, that is IE -900 % and 99 %, by default, each can be changed or switched off), zoom, select, click for its values and sources |
| predictions | page Predict: compounds and conditions in, a prediction with its 90 % interval and the uncertainty metrics out (distance to the measured compounds and conditions, near compounds with their values, model spread, the cross-validated error at that distance, a domain verdict); in the web app, not as an agent tool |
| model comparison | cross-validation of models on a selection, from the command line (see the README) |
| your data | page Your data: your own measurements from a CSV, Excel or parquet table, columns assigned to those of ExCorr 2.0, checked for duplicates, stored on this computer apart from ExCorr 2.0, and used by the models of the page Predict with a weight you choose (section below) |

Not in this version: pages per compound, paper, material or medium; training models of your own choice in the web app (the page Predict fits its fixed models, with your samples if you want, section below); planning of experiments in batches (active learning).

## Your own data

The page *Your data* adds measurements of your own. You load a table (CSV with comma, semicolon or tab, Excel
.xlsx, or parquet; up to 50 MB and 20,000 rows), and the page shows it with its own column names. Above them you
assign the columns of ExCorr 2.0 (structure, value, material, medium, conditions, source); the page proposes an
assignment from the column names and the values, marks what it is unsure of, and lists before anything is added:
the rows that cannot be added (no readable structure, no value), the columns that are discarded because they are
not assigned, values that could not be read, and duplicates. Nothing is added until you click the button.

What is stored, and where: the samples are kept on this computer only, in the folder `own` of the workbench's data
folder (Windows: `%LOCALAPPDATA%\ExCorrWorkbench\data\own`): `samples.parquet` (one row per sample: the columns
as given, the same values read the way the prediction reads a query, IE and IP, and the import it came from) and
`batches.json` (one entry per import). Nothing is sent anywhere. The samples are kept apart from ExCorr 2.0: the
release file is never written, and the samples are not mixed into its rows or its statistics.

The models of the page Predict use your samples (unless you switch off "use my samples" there). Their **training
set** is then ExCorr 2.0 followed by your samples that have a readable structure and a value (a sample without a
base metal or medium counts, with those inputs missing); the value is read as IP exactly as in the paper (IE capped
at 99.99 % from above only, accelerators kept). Each of your samples counts as a number of rows of ExCorr 2.0, its
**weight**: 3 by default ("slightly up-weighted"), adjustable from 1 to 50 on the page Predict. Your samples also
count as measured compounds in the uncertainty metrics: a near compound that is yours is marked "your sample" with
the label of its import instead of a DOI. The **expected error** (the calibration) stays the one of ExCorr 2.0 alone:
it comes from a cross-validation on ExCorr 2.0 and is not recomputed with your samples.

When you add or remove an import, or change the switch or the weight, the models are fitted again in the background
(about a minute on a fast PC for the three default models; the page Predict shows the progress). Until they are
ready, the earlier models answer, and every result names the training set it was made with (also in the saved
table: training_set, training_own_samples, training_own_factor). The models fitted with your samples are stored in
the cache folder (`models`, files named after the data build, `-own-` and a short code of the training set); the
files of the two most recently used training sets per model are kept, older ones removed; the models of ExCorr 2.0
alone are never removed by this. Without samples of yours (or with the switch off) the models are exactly those of
ExCorr 2.0. Your samples never enter ExCorr 2.0: its file is only read, and the combined rows exist only in memory.

Duplicates: two rows count as the same experiment when they agree in the compound (the first block of the
InChIKey), the base metal, the medium family and its molarity, the inhibitor concentration, the temperature, the
duration and the method; numbers are compared after rounding to 3 significant figures, and a value missing on both
sides counts as equal. With the same IE (within 0.5 percentage points) a row is a duplicate and is skipped unless
you untick "skip duplicates"; with another IE it is a repeat under the same conditions, a new measurement, and is
added. Rows are compared inside the file, with your stored samples and with every row of ExCorr 2.0. Adding the same
file twice adds nothing the second time.

The authors of ExCorr 2.0 would be glad to receive data for a later release: *Export for sending...* writes all
your samples as one table, which you can send to them (see the paper or the repository). The workbench sends nothing
by itself.

## What it is good for

The main value is the **evidence**: what was measured, where, under which conditions, and how compounds compare
inside one paper. Predictions for new compounds are weak with the data that exist (page `limits`), so the workbench
shows them with an interval, with how far the molecule is from the measured ones, and with the nearest
measured analogues.

## Further pages

- `data`: what a row is, which rows to use, the important columns and flags, the conventions.
- `limits`: what the data and the models cannot tell.
- `workflows`: how to answer the typical questions, step by step.
- `agent`: how to ask Claude Desktop, the tools it has, and how to set it up.
