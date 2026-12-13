"""Frozen copies of the experiment code of the ExCorr 2.0 paper (experiments/ of the ExCorr 2.0 release, build
f51ccae9a5cf). Each module names its source file and the functions it copies.

Rule: these modules must stay identical in behaviour to the paper code, so that the workbench and the paper cannot
drift apart silently. Change them only to follow a change of the paper code, and then run the identity tests
(tests/test_modeling_paper.py with EXCORR2_DATA and EXCORR2_PAPER_EXP set; they import the paper code read-only and
compare). Changes against the source are limited to imports (relative instead of top-level) and to what writes files
or reads the folders of the experiments; each such change is marked "WORKBENCH:" in the code.

Data file: fs_steel_papers.csv, a byte copy of the release's experiments/results/fs_steel_papers.csv (the 10 steel
test papers, read by split.test_papers); source, build and hash in fs_steel_papers.SOURCE.txt.

Known limit: identical code is not identical results across RDKit versions. RDKit 2026.9 perceives aromaticity in a
few macrocycles differently from the paper's environment (2026.3), which changes logP, TPSA and the aromatic-ring
count of about 10 structures; LightGBM refits then differ slightly from the paper's predictions.

harmonize.py is not paper code but the build code of the dataset (experiments/v2_harmonize.py of the release): the
parsers of a printed concentration and medium, so that user input is read as the release's rows were.
"""
