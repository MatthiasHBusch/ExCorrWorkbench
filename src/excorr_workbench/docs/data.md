# How to read the data

A summary of the dataset guide of ExCorr 2.0 (`DATASET_GUIDE.md` and `README.md` of the release), for the build
of 2 December 2026 (`f51ccae9a5cf`). Counts are those of that build.

## What a row is

One row is one inhibition efficiency (`IE`, in percent, as the paper reports it) of one compound on one metal in one
medium under one set of conditions (concentration, temperature, immersion time, pH), measured by one method. Every row
names its source: `DOI` (or `References` for the 621 rows of 59 sources without a DOI) and `locator`, the place in
the paper (table, row and column, or the sentence). `sample_id` identifies the row: ExCorr 1 ids as before
(`0019-00`), added values `0019-A001`, CORDATA `CD01234`, mined rows `M<paper>-<value>`, the literature search
`N<paper>-<value>`, films and coatings `K<paper>-<value>`.

The efficiency is a derived quantity. Papers compute it from different measured quantities (corrosion rate,
corrosion current, charge-transfer or polarisation resistance, hydrogen volume), against their own blank. Which one
a paper used is not recorded. Several methods of one paper often give several efficiencies for one compound at one
concentration: these are not independent measurements.

## IP and IE

The workbench shows values as **IP**, the inhibition power, with IE in brackets beside it where that helps (the
agent tools give both):

    IP = -log10(1 - IE/100)

IP 0 means no effect, 1 means IE 90 %, 2 means 99 %, 3 means 99.9 %; negative IP is an accelerator (IE below zero).
The paper trains and scores its models on IP, because a step from 90 % to 99 % removes as much of the remaining
corrosion as a step from 99 % to 99.9 %, while on the percent scale the first step looks ten times larger. Averages,
medians and colour scales on IP therefore do not crowd the good inhibitors together near 100 %. IE is capped at
99.99 % before the conversion (IP at most 4.0): 64 rows print 100 % or more (27 of them in the default filter), and
their IP would be infinite otherwise. IP is computed by the workbench when it loads the file; it is not a column of
the release.

No value filter is applied anywhere by default: every page, every agent tool and every model takes all modulators,
inhibitors and accelerators alike (1,372 values of the default filter are negative, 485 of them below -100 %). The
cap at 99.99 % is the only treatment of the values, a technical one. The range filter IP / IE of the data view is
there for a question that needs it; it starts empty.

## Where the rows come from: five blocks (`source_block`)

| block | rows | valid | default filter | where from |
|---|---|---|---|---|
| `excorr_v1` | 5,815 | 4,222 | 4,203 | the rows of ExCorr 1, read against their paper where it was available |
| `excorr_added` | 999 | 982 | 982 | values added in that reading: where a row of ExCorr 1 held the value of another method than it names, the paper's value for the named method |
| `cordata` | 3,190 | 2,906 | 2,651 | measurements of CORDATA that ExCorr 1 did not hold, read against their paper |
| `mined` | 51,964 | 49,723 | 48,319 | the papers of the Gong collection, extracted again from the papers and checked table by table; plus 1,035 values of films, coatings and vapour-phase tests (ids `K...`) |
| `mined_search` | 890 | 890 | 885 | 26 sources of a literature search, among them two screening datasets read by script (224 values on AZ31: 224 structures, 218 compounds by `compound_key`; 107 values on AA2024-T3: 107 structures, 104 compounds, with efficiencies computed from polarisation resistances) |

The blocks were treated differently. ExCorr 1 and CORDATA were checked row by row against the paper (confirmed,
corrected, duplicate, not found); there a value shown only in a figure could be read off the plot, and where the
paper prints no efficiency it could be computed from printed rates or currents (flag `ie_computed`). The papers of
the Gong collection were extracted again; there a value is taken only if the paper prints it as a number.

The workbench can show your own samples (page *Your data*) among these rows, in the data view and on the map, as a
sixth entry "your samples" of the facet *Source block* (`source_block` `own`, ids `own:...`, a badge "yours"). They
are not part of ExCorr 2.0: the numbers in the table above, the counts at the top of the data view and the release
file stay those of ExCorr 2.0, and the switch "show my samples" hides your samples again. A sample is in the default
filter when it has a readable structure and an IE of at most 100 %.

## Which rows to use

- **`value_ok`**: a valid value of any kind (usable verdict, no duplicate, an efficiency in percent, a structure that
  can be parsed, a paper that is not retracted, no polymer without a defined chain length, not taken out by the final
  corrections). 58,723 rows.
- **`default_filter`**: `value_ok`, and one compound dissolved in the test medium (`application = in_solution`) on a
  bare metal (`substrate_kind = bare_metal`), without a second additive. This is the classical inhibitor test and the
  scope every block shares. 57,040 rows. **The agent tools, the map and the models use it unless you ask otherwise;**
  the data view starts with all rows and marks it in the column DF. Summaries (medians on the map, in the search)
  take valid values only.

Valid values outside the default filter are a different kind of measurement:

| what | valid rows | how to select |
|---|---|---|
| a film or pretreatment formed beforehand, tested without the compound in solution | 827 | `application = pre_formed_film` |
| vapour-phase tests | 173 | `application = vapour_phase` |
| the compound in concrete, mortar or a paste | 98 | `application = in_matrix` |
| the compound as an additive in a coating | 62 | `application = in_coating` |
| in solution, but on a coated specimen, a specimen in concrete, a galvanic couple or a non-metal | 275 | `substrate_kind` other than `bare_metal` |
| in solution on bare metal, together with a second additive | 248 | flag `second_additive` |

For these the conditions are those of the test, the concentration columns are empty, and `application_dose` says how
much of the compound was applied and how.

Rows outside `value_ok` stay in the table so that nothing disappears silently: 563 rows whose paper was not
available (`untested`), duplicates, rows not found in their source, 1,417 mined rows without a structure, 684 rows of
ExCorr 1 that hold an ordinal score instead of an efficiency, retracted papers, and rows taken out by the final
corrections (flags `out_*`: a surface coverage, an efficiency from a quantity that does not follow corrosion, a blank
that differs in more than the compound).

The default filter says a value is usable for the classical question, not that it suits every purpose. Depending on
the question, filter further:

- **Repeated values** (flag `repeats_other_paper`, 273 rows of the default filter): the same values stand in an
  earlier paper (`repeats_values_of` names it). Leave them out where papers count as independent sources.
- **Computed efficiencies** (`ie_computed`, 159 rows): no source prints this efficiency.
- **Negative efficiencies** (`negative_ie`, 1,372 rows; 485 below -100 %, down to -4,834 %): the compound
  accelerated corrosion. They are kept as measured everywhere: the paper's models and the workbench use IP without
  clipping (negative IP = accelerator), and no page or tool filters them out by default.

## Important columns

| column | meaning |
|---|---|
| `IUPAC` | the compound name as the source gives it (not always a systematic name) |
| `SMILES` | the structure as recorded; salts with their counter-ions, hydrates where the paper dosed one |
| `isomeric_SMILES` | **the structure column of this build**: RDKit's canonical SMILES with the configuration that is known or assumed (see the stereo flags). A table that names this column `canonical_SMILES` is read as well |
| `inchikey` | InChIKey of `isomeric_SMILES`: one structure. Search and compound pages work per InChIKey |
| `compound_key` | the identity of a compound for counting and grouping: a salt written as one molecule or as ions is one compound; sodium, potassium and ammonium salts share the key of their anion; cerium nitrate and zinc nitrate are two compounds; stereoisomers are not told apart. Comparisons inside papers group by it |
| `inhibitor_class` | organic or inorganic |
| `BaseMaterial` | the base metal (Fe, Al, Cu, Mg, Zn, Ni, ...): the class of a material. Brass and bronze are Cu |
| `Alloy`, `alloy_family` | the alloy as printed; a coarse family derived by rule (mild steel, carbon steel, Mg AZ31, Al 2xxx, ...), for grouping only |
| `AggressiveComponent` | the medium as printed, with its concentration ("1 M HCl") |
| `medium_family`, `medium_conc_M` | derived by rule: the first known component and its molarity |
| `conc_value`, `conc_unit` | the concentration as printed (mined blocks) |
| `conc_mM`, `conc_ppm` | the concentration converted for every row through the molar mass of the whole formula; ppm = mg per litre |
| `Temperatue_Celsius` | test temperature (the old spelling of ExCorr 1 is kept) |
| `duration_h` | immersion time before or during the measurement |
| `pH` | only where the paper prints it for the test solution |
| `Method` | weight loss, potentiodynamic polarization, impedance, linear polarization resistance, H2 evolution, galvanostatic polarization, electrochemical frequency modulation, electrochemical noise, thermometric, cyclic polarization (20 rows in the default filter), other; atomic adsorption spectroscopy only in 2 valid rows outside the default filter, optical inspection only in rows that are not valid values (686); empty in 28 rows (23 in the default filter) |
| `IE` | the inhibition efficiency in percent, as reported |
| `IP` | the inhibition power -log10(1 - IE/100), IE capped at 99.99 %; added by the workbench (section IP and IE) |
| `verdict` | `confirmed`, `corrected`, `added_from_source`, `mined_checked` (usable); `untested`, `duplicate`, `not_in_source`, `excluded_recheck`, `suspicious` (not for use) |

## Marks of uncertainty

| column or flag | meaning |
|---|---|
| `paper_inconsistent` | the paper contradicts itself on this value; the text says how and which number was taken (7,663 rows of the default filter) |
| `value_from_figure` | the value stands in a figure, not a table. In the mined blocks a number printed in the figure; in the ExCorr 1 and CORDATA blocks it can be read off a plot |
| `inferred_fields`, `inferred_reason` | fields the paper does not print for this value but that follow from it (room temperature, a condition stated for another test of the paper) |
| `repeats_values_of` | the DOI of an earlier paper that prints the same values |
| `scope_flags` | further marks, separated by ";": `drug_product`, `charged_smiles` (an ion without counter-ion), `method_other`, `no_concentration`, `conc_unit_not_convertible`, `polymer_name`, `layer_on_steel`, `expression_of_concern`, `ie_computed`, `repeats_other_paper`, `negative_ie` |
| `stereo_assumed`, `stereo_mixture`, `stereo_presumed_mixture`, `stereo_not_stated`, `stereo_unclear` | how far the configuration in `isomeric_SMILES` is known: an element set by an assumption (E for imines, the natural form of an amino acid, ...); open elements that are a stated mixture, a presumed mixture, not stated in the paper, or unclear. The rows stay valid |

The agent tools show these marks in the column `flags` of every row.

## Conventions

- **Room temperature** without a number is stored as **23.3 C** and listed in `inferred_fields`; a number printed
  with it ("room temperature (22 C)") is that number. Whole kelvin become whole degrees Celsius.
- **pH** only where printed for the test solution; a pH printed for the blank alone is not entered.
- **Duration**: a range ("after 3 to 4 h") is no duration; it is empty and the range is in `other_condition`.
- **Blanks**: an efficiency counts only if its blank matches the test in every condition but the compound.
- **Coverages**: a surface coverage (theta) is not an efficiency, unless the paper itself presents that number as the
  inhibition efficiency.
- **Duplicates**: a measurement printed in two tables of one paper is kept once; a value a paper quotes from another
  paper is not taken.
- **Derived columns** (`compound_key`, `alloy_family`, `medium_*`, the converted concentrations) are rule-based
  readings for grouping and modelling; the printed strings beside them decide.

## Comparing values: cells

A **cell** is the set of rows one paper measured under identical conditions: the same alloy and alloy family, the
same medium and strength, the same method, temperature (to 1 C) and concentration as printed. Inside a cell the blank,
the specimens, the laboratory and the way the efficiency was computed are the same, so the order of the compounds in
a cell is the most reliable comparison the data offer. This is the definition of the paper's scorer; the agent tool
`compare_in_cells` uses it. Rows without a concentration are in no cell.
