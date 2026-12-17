# Typical questions, step by step

Six questions the workbench is built for (U1 to U6), and how to answer them with this version, in the browser or
through the agent. Tool names are those of the agent (page `agent`); you can also just ask
the agent in your own words.

## U1 What is known about compound X (or a class) on alloy Z in medium M?

1. Find the structure. Agent: `search_compounds` with a name ("benzotriazole"), a SMILES or an InChIKey. For a class
   of compounds use a substructure: `search_compounds` with kind `substructure` and a SMILES or SMARTS of the core,
   for example `c1ccc2[nH]nnc2c1` for benzotriazoles or `[#7]1~[#7]~[#7]~[#6]~[#6]~1` for any 1,2,3-triazole ring.
2. Look at the evidence. Agent: `get_compound` with the InChIKey and, if you like, `base_metal`, `alloy_family`,
   `medium_family` or `method`. You get the values summarised by metal, alloy family, medium and method, and the rows
   with DOI and locator.
3. In the browser: the data view, with the compound name or SMILES in the text filter and the facets for metal,
   alloy family and medium. Click a row for every column and its source.

Also: the map (page Map) shows where the compound lies among similar structures; click it for its values.

## U2 What worked best on AZ31 in NaCl?

1. Agent: `compare_in_cells` with filters `{"facets": {"alloy_family": ["Mg AZ31"], "medium_family": ["NaCl"]}}`.
   You get the cells (one paper, identical conditions) and the ranking of the compounds inside each, with DOI.
   Compounds that come out on top in several papers are the strongest evidence.
2. For an overview of all values: `query_measurements` with the same filters, sorted by IP. Treat this list as
   a list of candidates, not as a ranking: values of different papers are not directly comparable (page `limits`).
3. Check the leading values in the papers (DOI and locator), and their flags.

## U3 How would my new molecule do on Mg in 0.05 M NaCl at 25 C and 1 mM?

The evidence (agent or web app):

1. Is it measured? `search_compounds` with its SMILES (exact). If not:
2. Its nearest measured analogues: `search_compounds` with kind `similarity`, the SMILES and a threshold of about
   0.4. Then `get_compound` for the closest ones with `base_metal` Mg and `medium_family` NaCl, and
   `compare_in_cells` to see how they ranked inside their papers.

And the prediction (web app, page Predict): enter the SMILES and the conditions (the material: an alloy from the
list, a metal, or an alloy of your own saved with its composition in wt%; the method usually changes a prediction
little and can be left empty; the line under each row shows what the models will get). You get the prediction with its 90 %
interval from each chosen model, how far the molecule and the conditions are from the measured data, the measured
values of near compounds with their sources, how much the models disagree, the error that predictions this far from
their training data had in the cross-validation, and a verdict (inside, borderline, outside) with its rules. "Inside"
means supported by data, not accurate: expect a rough estimate, not a measurement (page `limits`). While the web app runs, the agent can ask the ready models too (tool `predict`, page `agent`).
With samples of your own (page Your data) the models are fitted on ExCorr 2.0 and your samples, each counting 3 times
a row of ExCorr 2.0 by default; the box of the models says which training set is ready, and the switch "use my
samples" and the weight are there too. The expected error stays the one of ExCorr 2.0 alone (page `overview`).

## U4 Train a model only on Mg data

See what such a model would learn from. `query_measurements` with `{"facets": {"BaseMaterial": ["Mg"]}}` gives
the number of values, papers and structures and the main alloys, media and methods; `compare_in_cells` with the same
filters shows how many comparisons inside papers exist.

To train and compare models on Mg only, with cross-validation by paper and the scores inside cells: the command line
(`python -m excorr_workbench.modeling.compare --where BaseMaterial=Mg`, see the README). The web app does not train
models on a selection in this version.

## U5 I have 300 candidates and budget for 16 tests

For a few candidates, ask the agent whether they or close analogues were measured on your system
(`search_compounds` with kind `similarity`, then `get_compound`). Measured analogues tell you more than any model.

For many candidates, the page Predict takes a CSV of SMILES with the test system and gives each a prediction with
its uncertainty and its nearest measured analogues; read them as a ranking with wide error bars, not as a choice.

The page Active learning proposes batches of experiments: make a campaign with the test system as its target
conditions and the candidates as its pool, choose exploration (largest uncertainty first), exploitation (best
predicted value first) or a balance of the two, and propose a batch; enter the measured values as they come in, and
they are used for the next batch. Each pick is treated as if it had been measured at its predicted value (a
placeholder, never stored as data), which lowers the uncertainty of its neighbours and so spreads exploration; for
exploitation, a candidate too similar to a pick of the batch (Tanimoto above a limit, 0.7 by default) is skipped, and
in every strategy a candidate with the same parent structure as a result of the campaign, a pick or an open proposal
(a salt form, the acid of a salt or a stereoisomer) is skipped, so a batch can come out shorter than asked; the
message says how many each rule skipped.
Measured values are accepted from IE -10,000 % to 100 %. The section Evaluation compares each measured proposal with
the prediction stored when it was proposed, which comes from the model fitted on measured data only (no
placeholder), per batch and over all batches, as a table and as plots; the errors are set beside the SD expected for
a new measurement (model uncertainty plus measurement scatter). It shows how far the predictions were off here, not
how good they will be for the next batch. Before relying on the uncertainty, run the
uncertainty check of that page on a subset of ExCorr 2.0 close to your system: it shows whether the predicted
uncertainty ordered the actual errors there.

## U6 What should I do next?

Ask the agent. In Claude Desktop, the prompt "next_step" of the ExCorr Workbench (or simply the question) lets the
agent read the state of the workbench (`get_workspace_state`: which data, whether the web app runs, what exists) and
these pages, and suggest one to three next steps. If no data file is set, the first step is to set it (page `agent`).
