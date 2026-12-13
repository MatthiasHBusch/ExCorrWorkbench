"""Frozen copy of experiments/fam.py of the ExCorr 2.0 release (build f51ccae9a5cf):
the analysis families of the alloys (FAMILIES, AGG = the nine families of the aggregates,
"other metals" left out) and family_of.

MUST STAY IDENTICAL IN BEHAVIOUR to the source (see modeling/paper/__init__.py); checked by tests/test_modeling_paper.py.

Left out: Scorer, check_counts, nb_interval and the other report helpers.
"""
import numpy as np
import pandas as pd


# (key, label, short label for figures, members (alloy_family) or base metal)
FAMILIES = [
    ("steel", "carbon / low-alloy steel, iron", "steel, iron"),
    ("stainless", "stainless steel", "stainless"),
    ("copper", "copper", "copper"),
    ("cu_alloys", "copper alloys", "Cu alloys"),
    ("al_unalloyed", "aluminium (unalloyed)", "Al unalloyed"),
    ("al_2x7x", "Al 2xxx / 7xxx", "Al 2xxx/7xxx"),
    ("al_other", "Al alloys (other)", "Al alloys, other"),
    ("mg", "magnesium and alloys", "Mg"),
    ("zinc", "zinc", "zinc"),
    ("other", "other metals", "other metals"),
]

KEYS = [k for k, _, _ in FAMILIES]

LABEL = {k: lab for k, lab, _ in FAMILIES}

SHORT = {k: s for k, _, s in FAMILIES}

AGG = KEYS[:-1]                      # the nine families of the aggregates

# Fe-base intermetallic (10 rows, 1 paper) goes to "steel": the expected counts (40,525 rows) include it; the
# Fe-base metallic glass goes to "other metals" (922 rows there, as in the table).
STEEL = {"mild steel", "carbon steel", "pipeline / OCTG steel", "steel (other)", "reinforcing steel", "iron", "cast iron",
         "Fe-base intermetallic"}

CU_ALLOYS = {"brass", "bronze", "copper-nickel"}

AL_UNALLOYED = {"aluminium", "Al 1xxx"}

AL_2X7X = {"Al 2xxx", "Al 7xxx"}

AL_OTHER = {"Al 3xxx", "Al 5xxx", "Al 6xxx", "Al alloy (other)"}

EXPECTED = {"steel": (40525, 1857), "stainless": (1355, 60), "copper": (4241, 265), "cu_alloys": (1023, 67),
            "al_unalloyed": (3097, 138), "al_2x7x": (655, 44), "al_other": (1698, 64), "mg": (2247, 58),
            "zinc": (1007, 55), "other": (922, 46)}


def family_of(d):
    """Analysis family key per row (np.ndarray of str). Stops on a base metal / alloy family it does not know."""
    bm = d.BaseMaterial.astype(str).to_numpy()
    af = d.alloy_family.astype(str).to_numpy()
    out = np.full(len(d), "other", dtype=object)
    rules = [("steel", (bm == "Fe") & np.isin(af, list(STEEL))),
             ("stainless", (bm == "Fe") & (af == "stainless steel")),
             ("copper", (bm == "Cu") & (af == "copper")),
             ("cu_alloys", (bm == "Cu") & np.isin(af, list(CU_ALLOYS))),
             ("al_unalloyed", (bm == "Al") & np.isin(af, list(AL_UNALLOYED))),
             ("al_2x7x", (bm == "Al") & np.isin(af, list(AL_2X7X))),
             ("al_other", (bm == "Al") & np.isin(af, list(AL_OTHER))),
             ("mg", bm == "Mg"),
             ("zinc", bm == "Zn")]
    for k, m in rules:
        assert not (m & (out != "other")).any(), f"row in two families ({k})"
        out[m] = k
    # rows of Fe / Cu / Al that no rule took: only the Fe-base metallic glass may stay in "other metals"
    left = (out == "other") & np.isin(bm, ["Cu", "Al", "Mg", "Zn"])
    left |= (out == "other") & (bm == "Fe") & (af != "Fe-base metallic glass")
    if left.any():
        raise SystemExit(f"fam.family_of: unassigned rows {pd.Series(bm[left] + ' / ' + af[left]).value_counts().to_dict()}")
    return out
