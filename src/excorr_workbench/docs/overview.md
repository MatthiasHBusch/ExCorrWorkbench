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

Not in this version: pages per compound, paper, material or medium; training models in the web app; planning of experiments in batches (active learning).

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
