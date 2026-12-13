# What the data and the models cannot tell

Read this before you draw a conclusion from a value, a ranking or a prediction.

## The values were read by language models

Language models read the values from the papers under written protocols, and agents checked them table by table. A
check by hand of all rows of 20 randomly drawn papers (603 rows, 598 of them valid values) found **no valid value
that differs from its paper**; what it found were sources that can be read in more than one way, mostly a test
temperature that the paper does not state for the test itself. A sample of this size excludes frequent errors, not
rare ones (at most 14 % of the papers hold an error, at 95 % confidence), and it does not measure how complete the
values of a paper are. Earlier checks give an
idea of the kind of errors: in the rows of ExCorr 1 that were read again and kept, the recheck changed the efficiency
in 2.6 % of the rows, the structure in 5.8 % and the concentration in 10 %. Some known errors stay in the data; the
release's `DATASET_GUIDE.md` lists them (section 8, "What to keep in mind", item "Known limitations").

What follows for you:

- Every value in the workbench and in the agent's answers comes with its DOI and `locator`. Before a value decides
  something (a choice of compound, a statement in a paper), look it up in the paper.
- Flags mark values to treat with care: `paper_inconsistent` (the paper contradicts itself), `value_from_figure`,
  `inferred_fields`, `ie_computed`, `repeats_values_of`.
- Papers we had no access to are missing, which may favour some publishers. Supplementary files of the Gong
  collection were not read.

## Values of different papers are not directly comparable

- About **half of the variance** of the efficiencies lies **between papers**: the blank, the specimen and its
  preparation, the laboratory and the way the efficiency was computed differ from paper to paper.
- **84 %** of the compounds of the default filter were measured in **one paper only**. A compound with a high median
  efficiency may simply come from a paper whose values are high for every compound.
- Several methods of one paper give several efficiencies for one compound; they are not independent measurements.
- The data lean on iron and steel (74 % of the default filter) and on hydrochloric acid (57 %). For magnesium
  (about 2,200 values), zinc, nickel and the other metals there are far fewer values and papers.

So: **compare inside papers.** Inside a cell (one paper, identical conditions; page `data`) the order of the
compounds is the most reliable comparison. The agent tool `compare_in_cells` works this way. A ranking across papers (medians over all values) only locates a compound; it does not rank it.

## Models predict weakly for new compounds

In the paper, the compact model (LightGBM on 13 numbers and 33 functional groups of the structure, the conditions
and the material) was tested on ten steel papers it had not seen, with compounds it had not seen. Inside the cells of
these papers it explains little of the differences between compounds: **R2 inside cells 0.16 [0.00, 0.28]** (95 %
interval), and it puts **57 % of the pairs** of compounds of a cell in the right order (50 % is chance). A model of
the conditions alone gives 0.

What follows:

- A single predicted efficiency for a new molecule promises more than the data hold. Every prediction of the page
  Predict therefore comes with a 90 % interval, how far the molecule and the conditions are from the training data,
  the nearest measured analogues with their sources, the spread of the models, and the error such predictions had
  in the cross-validation by paper. That error hardly grows with the distance (median about 0.25 IP), but the skill
  to order compounds inside a paper falls to about zero below a Tanimoto similarity of 0.4 to the measured compounds.
- Predictions are most useful to sort many candidates roughly and to choose what to test, not to replace a test.
- Models are better inside a well-measured system (a metal, a medium, many compounds of one paper) than for a new
  paper or a new kind of compound.

## Rule-based columns

`compound_key`, `alloy_family`, `medium_family`, `medium_conc_M` and the converted concentrations are readings by
rule. They serve grouping and modelling; the printed strings (`IUPAC`, `Alloy`, `AggressiveComponent`, `conc_value`
with `conc_unit`) decide. `compound_key` does not tell apart the oxidation state of a metal (cerium(III) and
cerium(IV) nitrate) or stereoisomers.
