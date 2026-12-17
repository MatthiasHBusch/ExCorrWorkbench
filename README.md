# ExCorr Workbench

A local application for ExCorr 2.0, the database of corrosion modulators (inhibition efficiencies of compounds on
metals, with medium, conditions, method and source). It runs on the user's computer and opens in the browser: find
what is known about a compound, a class or a material, compare values inside one paper, map the chemical space,
predict for new structures and conditions with the uncertainty of each prediction, and keep measurements of
one's own beside the data. An agent (Claude Desktop,
[CTXAgent](https://github.com/MatthiasHBusch/CTXAgent) or another MCP client) can use it through MCP.

**Status: in development.** The data are not part of this repository; they are the ExCorr 2.0 release
([github.com/MatthiasHBusch/ExCorr2.0](https://github.com/MatthiasHBusch/ExCorr2.0)), which the workbench downloads.

## Data view and map

- Values are shown as inhibition power IP = -log10(1 - IE/100) (1 = 90 %, 2 = 99 %, 0 = no effect,
  negative = accelerator; IE capped at 99.99 %), the scale the paper models on, with the efficiency IE in percent
  in brackets beside it where that helps. The agent tools give both. No value filter by default:
  all modulators, inhibitors and accelerators; the cap is the only treatment of the values.
- Data view: all rows of the release, filters (default filter, compound name or SMILES, DOI, sample_id, year,
  IP, source block, base metal, alloy family, medium family, method, check verdict) with counts per facet,
  sorting, paging, structure drawings, and every column of a row with its source (DOI, locator).
- Map (chemical space): one point per structure (InChIKey) of the chosen rows, placed by a layout that is fixed per
  data build (UMAP of Morgan fingerprints, or PCA of 14 RDKit descriptors), so it does not move when the filters
  change. Zoom, pan, box and lasso selection, hover with the name, colour by a property (IP median, max, min,
  on one colour scale from IP -1 to 2, that is IE -900 % to 99 %, by default, with accelerators turning red; each of the two
  limits can be changed or switched off, and the scale then follows the values shown; number of values or papers; main base metal; and, only when switched on, the
  share of values at or above a threshold you choose), size by the number of values,
  PNG export. A click on a point shows the structure, its summary, counts by base metal, medium and method, and its
  values with DOI and locator. The rows are chosen by the map's own small filter panel or by taking over the filters
  of the data view; a selection opens in the data view as the filter `structures` together with the map's filters, so
  that it shows the rows the map summarised. The layout is computed once per data build in the background (about a
  minute for the release) over the structures of the valid rows and stored in the cache folder; later starts read
  it. The other structures (only outside the valid rows) are placed into it by their most
  similar structures and drawn as open circles. New molecules are placed the same way through the API (`/api/map/place`;
  the pages of this version do not use it).
- The data file is found without asking: the installation downloads the release into the data folder
  (`excorr-workbench --download`; Windows `%LOCALAPPDATA%\ExCorrWorkbench\data`), and a first start without data
  starts the same download and shows its progress. Source: the newest GitHub release of
  `MatthiasHBusch/ExCorr2.0` that holds `excorr_v2_0.parquet` (checked against GitHub's SHA-256); `release.py` can also
  read a Zenodo record, but none is set in this version; `EXCORR2_URL` or `--url` for another copy. When no release can be reached,
  the download says so and the file is chosen in the dialog. Another file is chosen with the operating system's file
  dialog (button *Choose the file...*, link *change* in the footer of every page); every file the workbench reads
  or writes is chosen this way (`EXR.chooseFile`, `/api/files/dialog`), a typed path stays possible.
- Precomputed results: when the release also holds `excorr_v2_0_workbench.zip` (the map layout and placements, the
  LightGBM models in LightGBM's own text format, the calibration; no pickles), the download fetches it after the data
  and unpacks it into the cache folder, checked file by file (SHA-256) and against the data build; the first start
  then computes nothing of that. Without it, or for another build, the app computes them as before (`bundle.py`).
  The maintainer builds it with `excorr-workbench --data ... --build-bundle excorr_v2_0_workbench.zip` (about five
  minutes the first time) and attaches it to the same release; `--install-bundle ZIP` unpacks one by hand.
- A second start (the command `excorr-workbench` again) opens the running workbench instead of a second server.
- The server answers only on 127.0.0.1 and only requests for this machine; requests that change something carry the
  header `X-ExCorr`.

## Agent link (MCP)

- MCP server for Claude Desktop (stdio): `excorr-workbench-mcp --data ...` or
  `python -m excorr_workbench.mcp_server --data ...`. Tools `dataset_overview`, `search_compounds` (name, SMILES,
  InChIKey, substructure, similarity), `get_compound`, `query_measurements` (the filters of the data view),
  `compare_in_cells` (ranking inside one paper under identical conditions, as the paper's scorer defines a cell),
  `get_workspace_state`, `list_docs`, `read_docs`; the doc pages and the state as resources; a prompt `next_step`.
  Every value comes with DOI and locator; every answer is capped at 50,000 characters and says what was cut.
- The agent beside the user (`agent.py`, `routes_agent.py`, `agent_tools.py`, `web/agent.js`): while the web app
  runs, further tools act in it: `pages` (what the user sees), `open_page`, `set_view`, `show_note` (steer the open
  page; the page shows a line with an undo link), `own_*` (the user's samples: rows inline or a table file),
  `models_status`, `predict`, `prepare_models`, `set_training`, `campaign_*`, `job_*`, `uncertainty_check` and
  `guide` (the steps of a campaign; prompt `campaign_walkthrough`). What an agent may do is one level for the whole
  app, set only by the user in the header of every page ("Agent: steer"): off, look, steer, edit, run (default
  steer). The server refuses an agent request above the level (every route has its level in `agent.ROUTES`; mail,
  file dialogs, exports and the level itself never), the page checks each command again, and every agent call is
  listed in the page (activity list). What a page does because of an agent command (or after the agent opened it,
  until the user's own input) is sent as the agent's. Who changed samples and campaigns is written with the change
  (`by`, a campaign's history, the corrections of a result). A file the agent names is read only when the user
  allows it in the page (or chose it in an open dialog of the workbench). This is a rule for agents that use the workbench's MCP server, not a security boundary: a program on the computer that calls
  the local API directly acts as the user. Details in `docs/agent.md`.
- Documentation for chemists and the agent in `src/excorr_workbench/docs/` (overview, data, limits, workflows,
  agent); connecting an agent (Claude Desktop, [CTXAgent](https://github.com/MatthiasHBusch/CTXAgent)) is in
  `docs/agent.md`. The menu *Agent* in the header of the pages shows the command that starts the MCP server and
  copies it to the clipboard.
- Claude Desktop bundle: `python mcpb/build.py` builds `dist/excorr-workbench-<version>.mcpb` (see `mcpb/README.md`).

## Predictions

- Page *Predict*: compounds and conditions in a table (typed, or loaded from a CSV or a SMILES list through the file
  dialog), a choice of models, and for every row the prediction in IP (IE in brackets) with its interval plus the uncertainty
  metrics: chemical distance to the measured compounds, distance in the conditions, the measured values of near
  compounds with their sources, the models' spreads and disagreement, the cross-validated error at that distance, and
  a domain verdict (inside / borderline / outside) with its rules. Results are saved as CSV through the dialog.
- Input help on the page: one field *material* with a list of your own alloys, the metals of the training rows (no
  alloy given) and their alloy strings, each with its base metal, filtered on name and metal while typing; free text
  is an alloy as printed (base metal and composition looked up; an element symbol alone, such as Fe, is the metal
  with nothing known about its alloy). *New alloy…* saves an alloy of your own: a name, a
  base metal and the composition in wt% of the model's 25 elements (the base metal is the balance), optionally
  started from what the lookup gives for an alloy name; it is stored in `materials.json` in the settings folder
  (`/api/predict/materials`: GET, POST, DELETE) and can be picked like the others. Medium, unit and method suggest
  the values of the training rows; a small form builds the medium (family, strength, unit). The method usually changes
  a prediction little and can be left empty (the numbers: `tools/method_effect.py`). Under each row a "read as" line shows what the models will get
  (base metal, composition with its basis, medium, numbers) and the messages, before predicting.
- The models of the loaded build are prepared once in the background (training rows, reference, each model fitted on
  every row, the calibration by a 5-fold cross-validation of the compact model, about 4 minutes on the first start
  without the precomputed results) and stored in the cache folder; later starts read them in seconds. API: `/api/predict/status`, `/prepare`, `/training` (own samples, below),
  `/api/predict`, `/table`, `/export`, `/options` (suggestion lists), `/check` (what is read from each row, no model
  needed) (`prediction.py`, `routes_predict.py`).

## Your own data

- Page *Your data*: a table of own measurements (CSV with comma, semicolon or tab, UTF-8 or Windows-1252, UTF-16
  with or without a byte order mark; .tsv, .txt; Excel .xlsx/.xlsm with a choice of sheet, the first visible one by
  default; parquet; at most 50 MB, 20,000 rows, 500 columns) is read through the file dialog and shown with its
  original column names. The row with the column names is found (the first row with two filled cells and a row
  below it, so a title above the table is skipped) and can be set on the page ("column names in row n"). The columns of ExCorr 2.0 (structure and value required;
  name, CAS, material, medium, concentration, temperature, time, pH, method, DOI, year, locator, other conditions)
  are chips that are dragged onto the columns (or clicked, or moved with the keyboard). The page proposes an
  assignment: green when the header names the column (English and German names, units in brackets such as
  "Temperatur [°C]", "c (ppm)", "T (K)", "time (min)"), yellow for a guess by a similar header or by the values
  (SMILES, media, DOIs, years, methods, metals) or for a header whose unit is not understood, red for columns that
  are not added. The unit decides before the words: "Inhibitor (mM)" is the concentration, "Conc. HCl (M)" the
  medium strength. Temperatures in K, °K or °F and times in min, s, d or weeks (with the usual spellings: "min.",
  "mins", "minutes", "sec", "days", "w") are converted to °C and hours, and the check lists every conversion. Two or
  more value columns of one method each ("IE EIS (%)", "IE WL (%)") are not assigned: one row holds one value, so
  the file is imported once per method. "92,5" is read as 92.5; "1,000" is ambiguous and read as the other values of
  its column read, and the check says so with the rows.
- A check after every change, before anything is stored: rows that cannot be added and why, discarded columns,
  values the harmonisation could not use (the messages of `predict.build_queries`, counted), hints (fractions instead
  of percent, Kelvin), and duplicates inside the file, against the stored samples and against ExCorr 2.0 (same
  compound by the first InChIKey block, base metal, medium family and molarity, concentration, temperature, duration
  and method, numbers to 3 significant figures; same IE within 0.5 points: duplicate, skipped by default; another IE:
  repeat, added). The samples are added only by the button. Known limit: a structure without an InChIKey (some
  metal complexes written with dative bonds) is compared by its canonical SMILES and may not be found as a
  duplicate of its row in ExCorr 2.0.
- The store: `samples.parquet` and `batches.json` in the folder `own` of the data folder, never next to the release
  file and never mixed into it. A sample holds the columns as given, the harmonised query-frame columns of
  `predict.build_queries`, IE and IP, and its batch. A store file that another program holds is read again a few
  times and then reported (HTTP 503, nothing changed), never taken for empty; only a file that reads but does not
  parse is kept as a `*.damaged-*` copy, and the page lists such copies. Batches are listed, shown and removed; all
  samples are exported to exactly the chosen file, .csv or .xlsx, in ExCorr 2.0 column names.
- Sending to the authors (`mailer.py`): *Send to the authors…* (all samples) or *send…* (one import) shows what
  would be attached (the samples with a readable structure and a finite value; values above 100 %, which the
  models do not train on, go along as stored and are counted; in ExCorr 2.0 column names, with the label and file name of the import, the row numbers and the messages; never
  the folder of the original file; labels, file names and messages can be left out) and the text of the mail, which can be edited. The attachment is written
  as `.xlsx` into `own/outbox` (the 20 newest kept, each can be deleted). The button opens a mail to
  `matthias.busch@tuhh.de` (`own.CONTACT_EMAIL`) in the user's own mail program: Simple MAPI on Windows (in a child
  process), `xdg-email` elsewhere, else a `mailto:` link without the file plus the folder shown in the file manager
  (the page then says to drag the file into the mail). The workbench sends nothing itself; the user sends the mail
  or closes it. `EXCORR_WORKBENCH_NO_MAIL=1` switches opening off (previews).
  API: `/api/own/state`, `/read`, `/check`, `/add`, `/batches` (GET; DELETE `/batches/{id}`), `/rows`, `/export`,
  `/send/prepare`, `/send/open`, `/outbox` (GET; DELETE `/outbox/{name}`)
  (`own.py`, `routes_own.py`).
- Data view and map (`ownview.py`): the stored samples are shown among the rows of ExCorr 2.0, marked as yours,
  with the switch "show my samples" (on by default, the same for both pages, shown only when the store holds
  samples). Data view: a badge "yours" and a tinted row, the facet *Source block* entry "your samples", filters,
  facets, sorting and paging over all rows; the counts of ExCorr 2.0 stay as they are and the samples are counted
  beside them ("+ 6 of your samples"); the detail of a row gives the import's label, file, row of the file, date
  added and messages. A sample a model cannot learn from (no readable structure, or IE above 100 %) is outside the
  default filter. Map: the samples count in the summaries of their structure like any row; a point with samples of
  yours has a ring in the ink colour (the fill still shows the property), and a structure only your samples hold is
  placed by its most similar structures (as `/api/map/place` does) and marked with a diamond; hover and detail say how
  many rows are yours. ExCorr 2.0 itself is unchanged: its counts, its file, `app.state.dataset` (which predictions,
  training, the duplicate check, search and the MCP server read) and the files of the map hold the release alone; the
  view is built in memory (about 0.4 s for the release with a few samples, 0.7 s with 2,000) when the store files
  change, and positions of structures only in your samples are computed in memory. A store that cannot be read gives
  the release alone and a notice. API: the key `own: true` of `/api/query`, `/api/map/points` and
  `/api/map/structure` (without it every answer is the release's, unchanged), `/api/row/own:<id>`, `/api/view/own`.
- Training sets (`training.py`): the models of the page Predict are fitted on ExCorr 2.0 followed by the usable own
  samples (readable structure and a finite IE of at most 100, others counted in `own_skipped`; a missing base metal
  or medium becomes the category `(none)`, the code a query without one gets), as the settings say:
  `use_own` (default on) and `own_factor`, the weight of one own sample relative to one row of ExCorr 2.0 (default 3,
  1 to 50; kept in `config.json` under `training`). A training set is described by a small spec
  (`{"use_own", "own_factor"}`; `training.build(release_rows, spec)` gives its frame, row weights and id). Its id is
  the release build id when no own row is used, so nothing differs from a workbench without own samples (same
  frame, model files, predictions and calibration); otherwise `<build>-own-<hash>` over the own rows' inputs, values,
  bootstrap groups (`paper_group` `own:<batch>`) and weights in a fixed order (labels and the order of imports do not
  count). Models of such a set are fitted with the weights and stored as pickles under the id in the cache folder
  (`models/<build>-own-<hash>__<model>__v….pkl.gz`; no portable file); the files of the two most recently used own
  sets per model and build are kept (`predict.prune_own`), the files of the release build never removed. The calibration
  (expected error by distance) stays the one of ExCorr 2.0 alone. The uncertainty reference is built on the combined
  rows: an own sample counts as a measured compound, shown as "your sample" with its import's label instead of a
  DOI; in the domain verdict each import counts as one paper, and the verdict, the query messages and the input
  lists say how many rows are the user's. After a change of the store or the settings the service refits in the
  background; the new set replaces the ready one only when its reference and every model the ready one has are
  fitted (state and invariants: comment at the top of `prediction.Service`); a failed fit or reference, or a store
  that cannot be read, keeps the ready set and is reported in `training.error` (retry: POST `/api/predict/training`
  with an empty body). Each result (and the saved table) names its training set. API: `/api/predict/status` (part
  `training`: `use_own`, `own_factor`, `own_in_store` (null while the store cannot be read), `own_rows_used`,
  `own_skipped`, `ready_id`, `preparing_id`, `stale`, `error`, `failed_id`, `refit_seconds`), POST
  `/api/predict/training` `{use_own?, own_factor?}` (strict JSON types, else 422). Known limit: the GP tunes its
  hyperparameters on a subsample that takes up-weighted rows first (up to half of at most 3,000 rows). Own samples
  never enter ExCorr 2.0: the release table is only read.

## Active learning

- Page *Active learning* (`campaigns.py`, `routes_campaigns.py`, `web/al.*`): a campaign has a name, a goal (find
  inhibitors, high IP, the default; or accelerators, low IP), target conditions (the fields of a row of Predict
  without the structure, read as there, with the same "read as" line), a pool of candidates and settings. Several
  campaigns can exist; each lives in its own folder `<data folder>/campaigns/<id>/` (`campaign.json`, `pool.parquet`,
  `map.parquet`), written atomically after every change (the page shows "saved <time>"; the state before the last
  change is kept as `campaign.prev.json`). A file that does not parse is kept as a `*.damaged-<time>` copy and
  reported, never replaced; the page offers to restore the state before the last change. Deleting needs two clicks
  and moves the folder to `campaigns/.trash/`.
- Pool (at most 20,000 structures): a table (CSV, Excel, parquet through the reader of *Your data*; structure, and
  optionally name and CAS; unreadable structures are listed and left out), all compounds of the training rows of
  ExCorr 2.0, or the compounds of a filtered subset (base metal, medium family, source block, year, IP range,
  name/SMILES; or the filters of the data view). Each candidate shows whether ExCorr 2.0 or your samples hold a
  measurement of it under the target conditions (the duplicate rule of *Your data* without the value), with the
  measured IP; such candidates are left out unless the switch says otherwise.
- Ranking: the Gaussian process (mean and latent SD; default) or the paper's compact model (mean and SD over its
  bootstrap members), trained on the training set of Predict (ExCorr 2.0 and, if switched on, your samples) plus the
  campaign's measured results, each counting 1 to 50 (default 3) times a row of ExCorr 2.0. Strategies: exploration
  (largest SD first), exploitation (best predicted IP first), balanced (predicted IP + k x SD, k 0 to 3, sign by the
  goal). A batch (1 to 50, default 5) is built one pick at a time: each pick enters the training of the ranking model
  with its predicted value as a placeholder (the GP is fitted again with its hyperparameters kept, and the candidates
  it can reach are predicted again; with the compact model the member SD is scaled by the fall of the GP's latent SD),
  and open proposals of earlier rounds count as placeholders too. A placeholder lowers the uncertainty of its
  neighbours, which spreads exploration and balanced batches; it does not change predicted values, so exploitation
  skips a candidate whose Tanimoto to a pick of the batch is above a limit (a setting, default 0.7; 1 switches it
  off). In every strategy a candidate with the same parent structure (first InChIKey block of the largest fragment:
  salt forms, acids and stereoisomers of one parent structure count as one) as a result of the campaign, a pick or an
  open proposal is skipped; a batch can therefore come out shorter than asked, and the message and the round record
  say how many each rule skipped. While a ranking runs, the goal, target conditions, pool, ranking settings, *restore*
  and the measured-already flags cannot be changed (a value sent again unchanged is accepted); a ranking whose
  campaign changed anyway stores nothing, and a pick whose parent structure got a result or an open proposal
  meanwhile is dropped (said in the message). The prediction stored with
  a proposal comes from the ranking model fitted on measured data only (no placeholder of its batch or of open
  proposals); the values the ranking used after the placeholders are stored beside it (`rank_IP`, `rank_sd`, the
  score at the pick). Placeholders are never data: they are never stored
  in your samples, never exported as measurements and never part of the training set of Predict. The ranking runs as
  a background job with progress and can be cancelled; measured on ExCorr 2.0 (16 logical CPUs) a batch of 5 from a
  pool of 1,000 took about 50 s with the GP (a GP fit, 17 s for the pool, 4 s per pick).
- Results: the measured value of a proposal (IE in % or IP; finite, IE from -10,000 % to 100 %, i.e. IP from about
  -2.0 to 4.0, the lowest IE of the training rows of ExCorr 2.0 being -4,834 %; a typed "1,000" is refused as
  ambiguous, a table follows the comma rule of *Your data*), of any other structure, or from a table; "not measured"
  takes a proposal out of the placeholders; results can be corrected or removed. The history shows per round the
  proposals with predicted and measured values and the best value so far, a chart of measured against predicted IP
  (coloured by round) with its table, and a map of the campaign (ExCorr 2.0 in grey, tested, the current batch, the
  rest of the pool; each layer can be switched off; positions from the layout of the page Map, structures not in it
  placed once and kept in `map.parquet`). *Add the measured results to my data* copies them into your samples as one
  import (label = campaign name, origin `campaign:<id>`) through the duplicate check of *Your data*; they are then
  counted through your samples, not twice, as long as your samples hold them (after the import is removed there,
  they count in the campaign again and can be added again). *Export* writes the measured results as .csv or .xlsx;
  its columns `entered_by` and `changed_by` say "agent" when an agent entered the value or changed it at any time
  (empty for you).
- Evaluation: every measured proposal is compared with the prediction stored when it was proposed (mean, the
  model's SD without the measurement scatter and, for newer proposals, the 90 % interval for a new measurement), per
  round and over all rounds (bias, mean absolute error, RMSE, the share inside the interval, the rank correlation
  from four values on, the best value so far), with a plot of predicted and measured values by batch and one of the
  error beside the expected SD of a measurement (model uncertainty plus measurement scatter; stored, or (hi - lo) /
  (2 x 1.645) of the stored interval; proposals without either are left out of that plot and counted). Proposals
  stored before predictions came from measured data only are marked "prediction stored with placeholders" (picks
  after the first of a batch, or with open proposals). Results for structures that were not proposed have no
  prediction and are left out. *Export the evaluation* writes the measured proposals (.csv: one file; `entered_by`
  and `changed_by` as in *Export*) and, as .xlsx, also the per-round table as a second sheet.
- Uncertainty check: the rows of a filtered subset of ExCorr 2.0 (at most 5,000) are held out by paper in 5 folds
  (fewer with fewer papers; at least two papers), each predicted by the ranking model fitted on all other training
  rows; shown are rows, papers, coverage of the 90 % interval, the mean absolute error by fifth of the uncertainty and
  the rank correlation of uncertainty and absolute error with a 95 % bootstrap interval over papers (none below 10
  papers), and how many held-out rows had their structure in training from other papers. Stored with its
  settings in `campaigns/checks/`.
- API (`/api/campaigns`, the header X-ExCorr on every changing request): GET/POST `""` (list, create), GET/POST
  `/{id}` (read, change name/goal/target/settings), POST `/{id}/delete` `{confirm: id}`, `/{id}/restore`,
  `/{id}/target/read`, `/{id}/table` (read a chosen file), `/{id}/pool` `{source: table|excorr|subset, filters?,
  token?, mapping?}`, GET `/{id}/pool`, POST `/{id}/measured`, `/{id}/rank` (a job), `/{id}/results`,
  `/{id}/results/table`, `/{id}/results/{rid}` (correct), DELETE `/{id}/results/{rid}`,
  POST `/{id}/proposals/{pid}/not-measured` `{undo?}`, `/{id}/transfer/check`, `/{id}/transfer`, `/{id}/export`,
  GET `/{id}/map?layout=umap|pca`; GET/POST `/checks`, POST `/checks/estimate`, GET `/checks/{id}`; GET
  `/jobs/{id}`, POST `/jobs/{id}/cancel`.

## Model core (library)

- Training rows and target exactly as the paper builds them (`modeling.rows.load`: default filter, drop flags,
  repeats, paper groups with linked papers merged; target IP), with the build id of the data attached.
- Models behind one interface (`fit`, `predict` -> mean and a 90 % interval, `info` with build id, feature
  version and the interval used): the paper's compact LightGBM, LightGBM on Morgan fingerprints, LightGBM on
  conditions only (baseline), random forest, k nearest neighbours by Tanimoto (the measured analogues), Gaussian
  process with a Tanimoto kernel. A model fitted for use always trains on every row; no value is filtered (IE is only
  capped at 99.99 %, accelerators are kept).
- The LightGBM interval is by default predictive: where a new measurement from a new paper falls (quantiles of
  out-of-bag residuals over paper groups, per base metal). `interval="model"` gives the spread of the model instead.
- The paper's transfer model (pool + target rows, target rows weighted up; default the paper's rule, adjustable as
  the target's share of the weight or a factor per row, plus a factor for own results) as a mode of any model.
- Cross-validation by paper group with the paper's scores (R2, MAE, R2 inside cells, pairs in the right order) and the
  coverage of the intervals (also on the accelerators alone). Comparison table from the command line:

  ```
  python -m excorr_workbench.modeling.compare --data C:\path\to\excorr_v2_0.parquet [--where BaseMaterial=Mg]
      [--models compact,lgbm_fp,rf,knn,gp] [--folds 5] [--transfer] [--ci]
  ```

  Options for testing only (all off by default):

  | option | what it does |
  |---|---|
  | `--scheme lopo` | leave one paper group out instead of 5 folds (many fits; refused above `--max-folds`, 300) |
  | `--reps R` | R repetitions with seeds seed..seed+R-1, scores averaged |
  | `--per-paper` | also the mean over papers (every paper counts once); `--paper-table FILE` writes every paper's scores |
  | `--holdout steel-test` | leave the paper groups of the paper's 10 steel test papers out of the evaluation |
  | `--holdout-dois FILE` | leave the paper groups of the papers listed in FILE (one DOI per line) out |
  | `--paired` | with `--where`: every model as selection only and in transfer mode on the same folds; without: all models on the same folds; paired differences with the paper's paired bootstrap |
  | `--protocol paper` | the paper's own CV over papers (steel test papers out, nine families scored, 20 repetitions); prints the paper's numbers beside |
  | `--interval model` | LightGBM interval as the model's spread instead of the predictive interval |

- Predictions for use (`modeling.predict`): `build_queries` turns what a user enters into query rows. It reads:
  - SMILES;
  - material (one text: an own alloy's name, a metal, or an alloy as printed; `resolve_material`), or metal and/or
    alloy as printed (these win over `material`);
  - the composition in wt% as element and value pairs (`material_composition`, also `composition`; a decimal comma
    between digits is read as a point); without one, the composition comes from the alloy string;
  - medium as printed, or family plus molarity;
  - concentration with unit (mM, M, ppm, mg/L, g/L, wt%), temperature, time, pH and method.

  Values are read with the build's own parsers and come back with messages per row: unreadable SMILES, unknown
  unit, a metal or medium the data do not hold. `get(name, d)` fits a model on every row of a build once and stores
  it (gzip pickle in the cache folder, `models/`); later calls load it.

  Fit time on all 56,767 rows on the development machine, and stored file size (gzip):

  | model | fit | file |
  |---|---|---|
  | compact | 38 s | 14 MB |
  | cond | 33 s | 14 MB |
  | lgbm_fp | 93 s | 14 MB |
  | rf | 25 s | 139 MB |
  | knn | 2 s | 1 MB |
  | gp | 6 s | 1 MB |
- Uncertainty of a prediction for a new compound under given conditions (`modeling.uncertainty.assess`): one record
  per query with every metric's value, unit, meaning and comparison with the training data. Sections:
  - chemical distance: nearest and top-5 Tanimoto with percentile, structure / InChIKey known, compact-space distance;
  - distance in conditions: support of metal, medium, method; range checks; distance to the nearest row on the same
    metal and medium; joint similarity;
  - spread of the near compounds and their analogues with DOIs, beside the typical repeat spread;
  - the models' intervals, ensemble, tree and GP spreads, and their disagreement;
  - the cross-validated error at this distance from the training structures;
  - an inside / borderline / outside verdict with its rules spelled out.

  From the command line:
  `python -m excorr_workbench.modeling.uncertainty --data ... --query "smiles=...;metal=Mg;medium=NaCl;conc_mM=5"`.
- The paper's code is vendored as frozen copies (`modeling/paper/`, from `experiments/` of the release);
  `tests/test_modeling_paper.py` imports the release's own experiment code read-only and checks that rows, inputs,
  folds, the compact model's fit, the cell scores, the transfer weights, the families and the steel test set are
  identical on the release. It needs `EXCORR2_DATA` (the release table) and `EXCORR2_PAPER_EXP` (the folder
  `experiments/` of a clone of the release), else it is skipped. A further check, that the paper protocol reproduces
  the paper's `t_cells.csv` from the paper's own predictions, also needs those predictions. They are not distributed:
  running the release's `experiments/fm_run.py` (the paper's cross-validation over papers, split `study`) writes them
  to `experiments/cache/fm_pred/`. Without them the check is skipped.

## Install

### Windows installer (no Python needed)

For Windows 10 and 11, 64-bit. Download `ExCorrWorkbench-Setup-<version>.exe` (about 180 MB) from the
[releases page](https://github.com/MatthiasHBusch/ExCorrWorkbench/releases) and double-click it. It installs for your
user only, without administrator rights, into `%LOCALAPPDATA%\Programs\ExCorr Workbench` (about 0.8 GB on disk). It brings its own Python and every package, so nothing else is needed. It creates the start menu entry
*ExCorr Workbench*, and a desktop icon if you tick it. At the end it can start the workbench. It installs only into a
new or empty folder, or over an earlier installation of the workbench, which it replaces; it refuses any other folder
and folders that are links (junctions) to another place. Files you put next to the program stay, but everything inside
its folder `runtime` belongs to the program and is replaced or removed with it.

The installer is not signed. Your browser may flag the download as uncommon, and Windows SmartScreen warns for every
newly downloaded copy ("Windows protected your PC"): click *More info*, then *Run anyway*.

A click on *ExCorr Workbench* shows a small window while it starts, then the workbench opens in a window of its own
(Microsoft Edge without address bar and tabs, with a profile of its own in the cache folder; without Edge, the
default browser opens instead). The first start downloads the ExCorr 2.0 data (about 35 MB with the precomputed
results). Another click opens a further window of the running workbench. Closing all its windows stops the workbench,
and so does the link *quit* at the bottom of its pages (the window then closes). A tab of the same workbench in
another browser stops working at the same moment; a browser tab alone never stops it. Links to papers (DOIs) open
in your default browser. If the workbench cannot start, a message names the log file. To use the default browser
instead of the window, put `"window": false` into `%APPDATA%\ExCorrWorkbench\config.json` (the settings file; keep
what else is in it).

Claude Desktop (agent link): the installation has no command `excorr-workbench-mcp`; point Claude Desktop at
`<installation folder>\runtime\python.exe -I -m excorr_workbench.mcp_server` (`docs/agent.md`). The menu
*Agent* in the header of the pages shows this command with the folder filled in and copies it to the clipboard.
Other MCP clients take the same command, for example [CTXAgent](https://github.com/MatthiasHBusch/CTXAgent).

Where things are kept (not in the installation folder):

- data: `%LOCALAPPDATA%\ExCorrWorkbench\data`
- computed results, the log `workbench.log` and the window's Edge profile (`window`): `%LOCALAPPDATA%\ExCorrWorkbench\cache`
- settings: `%APPDATA%\ExCorrWorkbench`

The Edge profile `window` is a separate set of Edge settings for the workbench window only, next to (not inside) your
own Edge profiles. Edge may sign it in with the account you use for Windows, as it can do with any new profile; it
syncs nothing and offers no translations. It keeps, for example, the rows you entered on the page Predict. The workbench removes
Edge's caches from it after each session, so it stays at a few MB (about 6 MB in our tests); it can be deleted at any
time and is made anew.

Uninstall: Windows Settings, *Apps*, *Installed apps*, *ExCorr Workbench*, *Uninstall* (quit the workbench and
Claude Desktop first). It asks whether the data, the computed results and the settings should go too; by default they
are kept. It knows only these default folders, which a pip installation of the workbench by the same user shares;
folders moved with the `EXCORR_WORKBENCH_*` environment variables are not touched. The licences of the bundled
software are in `THIRD_PARTY_LICENSES.txt` in the installation folder, the version and source of the build in
`BUILD_INFO.txt`.

Building the installer (maintainers): `python installer/build_installer.py` on Windows with Inno Setup 6, from a
clean checkout; the docstring of `installer/build_installer.py` describes the steps, the lock files and how to update
the bundled versions.

### With pip

Python 3.11 or later (`requires-python` in `pyproject.toml`; tested with 3.11). In a new virtual environment:

```
python -m venv excorr-env
excorr-env\Scripts\python -m pip install git+https://github.com/MatthiasHBusch/ExCorrWorkbench
```

(this needs git), or from a clone: `git clone https://github.com/MatthiasHBusch/ExCorrWorkbench`, then
`pip install .` in it. pip
installs about 60 packages (RDKit, pandas, pyarrow, LightGBM, scikit-learn, UMAP, FastAPI and what they need) and the
commands `excorr-workbench` (the app) and `excorr-workbench-mcp` (the agent link). With pip, nothing creates a desktop
shortcut or a start menu entry; start the app with the command.

The data: `excorr-workbench --download` fetches the release table into the data folder from the newest public
release of [MatthiasHBusch/ExCorr2.0](https://github.com/MatthiasHBusch/ExCorr2.0). It works only once that
repository has a public release with the file; until then it says so, and you give the file yourself:
`excorr-workbench --data C:\path\to\excorr_v2_0.parquet` (remembered for the next start), or
`excorr-workbench --download --url <address of a copy>`.

The first start opens the browser at http://127.0.0.1:8750 (or the next free port); with `--window` it opens a window
of its own instead (Microsoft Edge in app mode, if present; closing that window does not stop a server started by the
command). Without a data file it starts the
download, and asks for the file when the release cannot be reached. The first visit of the map computes its layout
(about a minute), the first visit of the page Predict prepares the models (about four minutes); both are stored in
the cache folder and read in seconds later. With the precomputed results of the release (see above) the layout, the
LightGBM models and the calibration are read from them; the other two default models of the page Predict (measured
analogues and Gaussian process, about 8 s) are still fitted and the compact description of the structures is built
(about 10 s).

## Run (development)

Python 3.11 or later.

```
python -m venv .venv
.venv\Scripts\python -m pip install -e .[dev]        # or, without installing: python run_dev.py ...
.venv\Scripts\excorr-workbench --data C:\path\to\excorr_v2_0.parquet
```

`run_dev.py` starts the checkout without installing it (also in a git worktree): `python run_dev.py --data ... --port
8751 --no-browser`. The data file is the release table `excorr_v2_0.parquet` (structure column `isomeric_SMILES`). A
table that names the structure column `canonical_SMILES` is read as well.

Tests: `python -m pytest` (a synthetic table). With the environment variable `EXCORR2_DATA` set to the release
table, the counts of the release are checked too, and with `EXCORR2_PAPER_EXP` as well the identity with the paper's
code (see above).

## Versions

The dependencies are not pinned (only lower bounds in `pyproject.toml`): other versions are fine, and nothing needs
to be at the level of the paper.

For the record, what is known to work:

| | Python | RDKit | LightGBM | scikit-learn | pandas | numpy | scipy |
|---|---|---|---|---|---|---|---|
| paper (`experiments/requirements.txt` of the release) | 3.11 | 2026.3.6 | 4.7.0 | 1.8.0 | 3.0.6 | 2.4.6 | 1.17.1 |
| workbench, tested 2026-12-13 | 3.11.17 | 2026.9.3 | 4.7.0 | 1.9.1 | 3.1.2 | 2.4.6 | 1.17.1 |
| Windows installer 0.1.0.dev1, tested 2026-12-15 | 3.11.18 | 2026.9.3 | 4.7.0 | 1.9.1 | 3.1.2 | 2.4.6 | 1.17.1 |

The development environment (Python 3.11.17 from conda-forge) runs the repository's tests. The Windows installer
bundles Python 3.11.18 of python-build-standalone with the versions of `installer/requirements.lock`; the repository's
tests were also run on that bundled Python and its packages (with pytest added in a separate environment), and the
installed workbench was started and queried.

What another version changes:

- **Structure features.** RDKit 2026.9 perceives aromaticity differently from 2026.3 in about 10 macrocycles of
  the release. Their logP, TPSA and ring counts change.
- **Paper protocol.** Refitted with other versions, the models differ slightly from the paper's fits, so
  `--protocol paper` gives numbers close to, but not exactly, the paper's (printed beside them).
- **Identity tests.** `tests/test_modeling_paper.py` runs the paper's code and the workbench's copy under the same
  installed versions, so it holds with any version.
- **Stored models and the calibration.** They are keyed by the library versions and are refitted by themselves
  after an update.

## Layout

```
src/excorr_workbench/
  data.py         the release table and the queries of the data view
  chem.py         structure drawings; the size limit of a structure a user enters (200 heavy atoms, 2,000
                  characters), checked by every route that takes a SMILES
  server.py       puts the API modules (routes_*.py) and the pages (web/) together; guards
  routes_data.py  API of the data view
  space.py        the map: per-structure table of a filter, the stored layout, placing new molecules
  routes_map.py   API of the map (/api/map/...)
  prediction.py   the page Predict: models of the loaded build prepared in the background, tables in, CSV out
  routes_predict.py  API of the page Predict (/api/predict/...)
  own.py          the page Your data: own samples read, assigned, checked for duplicates and stored apart
                  from the release (data folder, own/)
  routes_own.py   API of the page Your data (/api/own/...)
  mailer.py       a mail with one attachment opened in the user's own mail program (MAPI, xdg-email, mailto)
  training.py     training sets: ExCorr 2.0 with or without the own samples, their weight, the set's id
  ownview.py      the own samples in the data view and on the map: a view in memory, the release unchanged
  files.py        the operating system's file dialog (/api/files/dialog) and the paths it returned
  scale.py        the scales IP and IE (the cap at 99.99 %)
  deps.py         shared pieces of the API modules
  cli.py          command excorr-workbench
  launcher.py     start from the shortcuts of the Windows installer: a window while it starts, one server
                  however often it is clicked, a message with the log file when the start fails
  release.py      download of the release (GitHub, Zenodo, an address of one's own) and of its precomputed results
  bundle.py       the precomputed results of a build (map, models, calibration): built, checked, unpacked
  config.py       settings that outlive a session (data file)
  search.py       structure search: name, SMILES, InChIKey, substructure, similarity (cached per data file)
  evidence.py     compact rows with their source, summaries, cells (one paper, identical conditions) and rankings
  helpdocs.py     the documentation pages (docs/*.md) for the agent and the help panel
  mcp_server.py   MCP server for Claude Desktop (command excorr-workbench-mcp)
  agent_tools.py  the MCP tools that act in the running web app (over its local API, with the agent header)
  agent.py        the agent level, the level of every route (guard), the activity list, the pages' sessions
  routes_agent.py API of the agent (/api/agent/...): level, sessions, activity, commands, tables, predictions
  docs/           documentation for users and the agent (Markdown)
  web/            pages: index.html (data view), map.html (map), predict.html (page Predict), own.html (page
                  Your data), each with its own .js,
                  common.js (shared, navigation), agent.js and agent.css (the agent control on every page), app.css (basic styles), vendor/ (plotly.min.js, see
                  vendor/NOTICE.txt)
  modeling/       model core (no web code)
    rows.py       the paper's training rows and target, build id, selections (--where)
    features.py   feature frames: compact description, Morgan fingerprints, conditions, material; structure caches
    models.py     the model interface and the models (compact, lgbm_fp, cond, rf, knn, gp)
    transfer.py   the transfer mode: target weights (paper rule, share, factor, own results) and the Transfer wrapper
    evaluate.py   cross-validation by paper group (5 folds or leave one paper out, repetitions), scores, per-paper
                  scores, paired differences, the paper's protocol
    holdout.py    papers held out of an evaluation: the steel test set, a DOI list
    compare.py    command: comparison table of models
    predict.py    query rows from user input (with messages), models fitted on all rows, saved and reloaded per build
    uncertainty.py  uncertainty metrics of a prediction for a new compound (record per query; command)
    vendored.py   calls into the frozen paper code: its SystemExit becomes an ordinary error
    paper/        frozen copies of the paper's code (data, sar, alloy, rankm, score, models, fm_fewshot, fam, split),
                  of the build's parsers (harmonize: concentration, medium) and the paper's steel test list
                  (fs_steel_papers.csv, source in fs_steel_papers.SOURCE.txt); do not edit. Source, licence
                  (CC BY 4.0) and adaptations in paper/NOTICE.txt
mcpb/             Claude Desktop bundle: manifest, bundle pyproject, entry point, build.py
installer/        Windows installer: build_installer.py (builds dist/ExCorrWorkbench-Setup-<version>.exe),
                  excorr_workbench.iss (Inno Setup), constraints.txt and build-constraints.txt (the bundled
                  versions), requirements.lock and build-requirements.lock (every file with its SHA-256),
                  third_party_native.txt (licence texts of the native libraries the packages bundle)
tests/
```

Map layouts, structure features and fitted models are cached in the cache folder (Windows
`%LOCALAPPDATA%\ExCorrWorkbench\cache`), not beside the settings in `%APPDATA%`, which roams with the profile.

Each part of the application brings its own `routes_<part>.py`, its own page in `web/` and its entry in `EXR.NAV`
(`web/common.js`).

## Licence

The workbench is released under the MIT licence (`LICENSE`). Two parts keep the terms of their sources: the copies
of the paper's code and its steel test list in `src/excorr_workbench/modeling/paper/` come from the ExCorr 2.0
repository under CC BY 4.0 (`modeling/paper/NOTICE.txt`), and `web/vendor/plotly.min.js` is plotly.js under the MIT
licence of its authors (`web/vendor/NOTICE.txt`). The dataset is not part of this repository; it is released under CC BY 4.0.
