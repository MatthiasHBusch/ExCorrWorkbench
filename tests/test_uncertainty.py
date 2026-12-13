"""Uncertainty metrics of a prediction for a new compound (modeling/uncertainty.py): synthetic cases, and on the
release (EXCORR2_DATA) that the skill inside cells falls with the distance to the training structures while the size
of the cross-validated error does not rise."""
import json
import os
import pathlib

import numpy as np
import pytest

from excorr_workbench.modeling import evaluate, models, rows, uncertainty
from test_modeling import synthetic_release


@pytest.fixture(autouse=True)
def _cache(tmp_path, monkeypatch):
    monkeypatch.setenv("EXCORR_WORKBENCH_CONFIG", str(tmp_path / "config"))
    monkeypatch.setenv("EXCORR_WORKBENCH_CACHE", str(tmp_path / "cache"))


@pytest.fixture(scope="module")
def d():
    return rows.load(synthetic_release(), build="synthetic")


@pytest.fixture(scope="module")
def ref(d, tmp_path_factory):
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("EXCORR_WORKBENCH_CONFIG", str(tmp_path_factory.mktemp("cfg")))
        mp.setenv("EXCORR_WORKBENCH_CACHE", str(tmp_path_factory.mktemp("cache")))
        return uncertainty.Reference(d)


def by_name(rec, section):
    return {m["name"]: m for m in rec["sections"][section]}


BASE = {"metal": "Cu", "medium": "NaCl", "medium_conc_M": 0.6, "conc_mM": 1.0, "temperature_C": 30, "duration_h": 24,
        "method": "impedance"}


def test_query_rows_from_user_input():
    q = uncertainty.query_rows([{"smiles": "OC(=O)c1ccccc1O.[Na+]", "metal": "Mg", "conc_mM": 5},
                                {"smiles": "not a smiles"}])
    assert q.smiles_ok.tolist() == [True, False]
    assert q.loc[0, "log_conc_mM"] == pytest.approx(np.log10(5)) and np.isnan(q.loc[0, "log_duration_h"])
    assert q.loc[0, "BaseMaterial"] == "Mg" and q.loc[0, "inchikey_skeleton"] and q.loc[1, "isomeric_SMILES"] == ""


def test_parse_query():
    q = uncertainty.parse_query("smiles=O=C(O)c1ccccc1O; metal=Mg;medium=NaCl;conc_mM=5;method=H2 evolution")
    assert q == {"smiles": "O=C(O)c1ccccc1O", "metal": "Mg", "medium": "NaCl", "conc_mM": "5", "method": "H2 evolution"}
    assert uncertainty.parse_query("CCO;conc=200 ppm;alloy=AZ31")["conc"] == "200 ppm"
    assert uncertainty.parse_query("O=C(O)c1ccccc1O;metal=Fe") == {"smiles": "O=C(O)c1ccccc1O", "metal": "Fe"}


def test_exact_training_compound(d, ref):
    rec = uncertainty.assess({"smiles": "c1ccc2[nH]nnc2c1", **BASE}, reference=ref)[0]
    chem = by_name(rec, "chemistry")
    assert chem["nearest_similarity"]["value"] == 1 and chem["structure_in_training"]["value"] is True
    assert chem["skeleton_in_training"]["value"] is True and chem["compact_distance"]["value"] == 0
    cond = by_name(rec, "conditions")
    assert cond["rows_metal_medium"]["value"] == 60 and cond["concentration_in_range"]["value"] is True
    assert rec["domain"]["verdict"] == "inside" and rec["domain"]["rules"] == uncertainty.DOMAIN_RULES
    near = by_name(rec, "near_compounds")
    assert near["near_structures"]["value"] >= 1 and rec["analogues"][0]["similarity"] == 1
    assert rec["analogues"][0]["dois"] and rec["analogues"][0]["level"] in ("same metal and medium", "same metal",
                                                                            "any metal")
    json.dumps(rec)                                          # a record is JSON-ready
    for sec in rec["sections"].values():                     # every metric: value, unit, meaning
        assert all({"name", "value", "unit", "meaning", "context"} <= set(m) and m["meaning"] for m in sec)


def test_close_analogue_and_unrelated_structure(d, ref):
    close, far = uncertainty.assess([{"smiles": "CCc1ccc2[nH]nnc2c1", **BASE},       # ethyl- vs methyl-benzotriazole
                                     {"smiles": "C12C3C4C1C5C2C3C45", **BASE}], reference=ref)   # cubane
    c = by_name(close, "chemistry")
    assert 0.5 <= c["nearest_similarity"]["value"] < 1 and c["structure_in_training"]["value"] is False
    assert by_name(close, "near_compounds")["near_structures"]["value"] >= 1
    assert close["domain"]["chemistry"] == "inside"
    f = by_name(far, "chemistry")
    assert f["nearest_similarity"]["value"] < 0.3 and far["domain"]["verdict"] == "outside"
    n = by_name(far, "near_compounds")["near_structures"]
    assert n["value"] == 0 and "none" in n["meaning"] and far["analogues"] == []


def test_conditions_unseen_metal_medium_and_out_of_range(d, ref):
    ti, so4, hot, nomedium = uncertainty.assess(
        [{"smiles": "c1ccc2[nH]nnc2c1", **{**BASE, "metal": "Ti"}},
         {"smiles": "c1ccc2[nH]nnc2c1", **{**BASE, "medium": "H2SO4"}},
         {"smiles": "c1ccc2[nH]nnc2c1", **{**BASE, "conc_mM": 1000, "temperature_C": 90}},
         {"smiles": "c1ccc2[nH]nnc2c1", "metal": "Cu"}], reference=ref)
    assert ti["domain"]["conditions"] == "outside" and by_name(ti, "conditions")["rows_base_metal"]["value"] == 0
    assert so4["domain"]["conditions"] == "outside" and "H2SO4" in " ".join(so4["domain"]["reasons"])
    c = by_name(hot, "conditions")
    assert c["concentration_in_range"]["value"] is False and c["temperature_in_range"]["value"] is False
    assert hot["domain"]["conditions"] == "borderline" and c["condition_distance"]["value"] > 1
    assert c["joint_similarity"]["value"] < by_name(uncertainty.assess({"smiles": "c1ccc2[nH]nnc2c1", **BASE},
                                                                       reference=ref)[0],
                                                    "conditions")["joint_similarity"]["value"]
    assert nomedium["domain"]["conditions"] == "borderline"          # medium not given


def test_unreadable_smiles(ref):
    rec = uncertainty.assess({"smiles": "C1CC", **BASE}, reference=ref)[0]
    assert rec["error"] and rec["domain"]["verdict"] == "outside"


def test_models_and_calibration(d, ref):
    fitted = {"compact": models.make("compact", members=3, lgbm={"n_estimators": 40}).fit(d, d.y),
              "rf": models.make("rf", n_estimators=30).fit(d, d.y),
              "knn": models.make("knn").fit(d, d.y),
              "gp": models.make("gp", max_rows=200).fit(d, d.y)}
    s, res = evaluate.evaluate(models.make("knn"), d, k=3)
    cal = uncertainty.calibrate(d, res.mean, res.folds, lo=res.lo, hi=res.hi, model="knn")
    t = cal.table
    assert t.rows.sum() == len(d) and len(t) == len(uncertainty.SIM_EDGES) + 1 and "cover" in t
    assert {"r2c", "sse_c", "sst_c", "rows_in_cells"} <= set(t) and t.rows_in_cells.sum() > 0
    whole = uncertainty.pooled_r2c(t, 0.0, 1.0)
    assert np.isfinite(whole) and whole <= 1
    recs = uncertainty.assess([{"smiles": "c1ccc2[nH]nnc2c1", **BASE}, {"smiles": "C12C3C4C1C5C2C3C45", **BASE}],
                              reference=ref, models=fitted, calibration=cal)
    m = by_name(recs[0], "models")
    assert {"compact_prediction", "compact_member_sd", "rf_tree_sd", "gp_latent_sd", "model_disagreement_sd"} <= set(m)
    mu, lo, hi = m["compact_prediction"]["value"]
    assert lo <= mu <= hi
    assert by_name(recs[1], "models")["gp_latent_sd"]["value"] > m["gp_latent_sd"]["value"]   # far: less sure
    e0 = by_name(recs[0], "calibration")["expected_abs_error"]
    assert e0["value"][0] <= e0["value"][1] and "rows in the bin" in e0["context"]
    text = uncertainty.format_record(recs[0])
    assert "domain: INSIDE" in text and "[analogues]" in text
    # the interval level is named; what each model reads is said (knn ignores the conditions)
    assert m["compact_prediction"]["unit"] == "IP (prediction, 90% interval low, high)"
    assert "90% interval" in m["compact_prediction"]["meaning"] and "90% interval" in m["compact_prediction"]["context"]
    assert "ignored" in m["knn_prediction"]["meaning"] and "concentration, temperature, time" in m["knn_prediction"]["meaning"]
    assert "nearest by its kernel" in m["gp_latent_sd"]["meaning"]


def test_nearest_in_training_excludes_the_held_out_fold(d):
    folds = evaluate.make_folds(d, scheme="lopo")
    nn = uncertainty.nearest_in_training(d, folds)
    assert np.isfinite(nn).all() and (nn <= 1).all()
    # a structure measured in one paper only cannot find itself in its training folds
    key = d.isomeric_SMILES.astype(str)
    once = key.map(d.groupby(key).paper_group.nunique()) == 1
    assert (nn[once.to_numpy()] < 1).all()


def test_command(tmp_path, capsys):
    f = tmp_path / "release.parquet"
    synthetic_release().to_parquet(f)
    out = tmp_path / "records.json"
    assert uncertainty.main(["--data", str(f), "--models", "knn,gp", "--calibration-model", "knn", "--json", str(out),
                             "--query", "smiles=CCc1ccc2[nH]nnc2c1;metal=Cu;medium=3.5% NaCl;conc=1 mM;method=EIS",
                             "--query", "C12C3C4C1C5C2C3C45;metal=Ti"]) == 0
    text = capsys.readouterr().out
    assert "domain: INSIDE" in text or "domain: BORDERLINE" in text
    assert "domain: OUTSIDE" in text and "no rows on the base metal 'Ti'" in text
    recs = json.loads(out.read_text(encoding="utf-8"))["records"]
    assert len(recs) == 2 and recs[0]["query"]["Method"] == "impedance"


DATA = os.environ.get("EXCORR2_DATA")


@pytest.mark.skipif(not (DATA and pathlib.Path(DATA).is_file()), reason="needs EXCORR2_DATA (the release)")
def test_release_skill_falls_with_distance():
    """Compact model, 5-fold CV by paper, by the nearest similarity to the training structures. What falls with the
    distance is the skill at ordering compounds inside a cell (R2 inside cells about 0 below 0.4, clearly above it
    from 0.5); the size of the error does not rise (median |error| about the same in every bin). Both are facts of
    the release that the uncertainty record reports; if either changes, the wording there has to change too."""
    d = rows.load(DATA)
    s, res = evaluate.evaluate(models.make("compact", members=0), d, k=5)
    t = uncertainty.calibrate(d, res.mean, res.folds, model="compact").table
    assert (t.rows >= 100).all()                                   # every bin populated
    far, near = uncertainty.pooled_r2c(t, 0.0, 0.4), uncertainty.pooled_r2c(t, 0.5, 1.0)
    assert far < 0.02 and near > far + 0.05
    med = t.set_index("sim_lo").median_abs_error
    assert abs(med[0.0] - med[0.5]) < 0.1 and med[0.0] < med[1.0] + 0.05      # error size: no rise with distance


def test_range_rule_uses_quantiles_and_both_condition_distances(d, ref):
    pair = (d.BaseMaterial.astype(str) == "Cu") & (d.medium_family.astype(str) == "NaCl")
    top = float(d.loc[pair, "conc_mM"].max())
    assert any("1-99 % quantiles" in r for r in uncertainty.DOMAIN_RULES)
    at_max, mid = uncertainty.assess([{"smiles": "c1ccc2[nH]nnc2c1", **{**BASE, "conc_mM": top}},
                                      {"smiles": "c1ccc2[nH]nnc2c1", **{**BASE, "conc_mM": 1.0}}], reference=ref)
    c = by_name(at_max, "conditions")
    # 0.5 and 5 mM, half each: the 99 % quantile lies below the largest value only by interpolation, so the top
    # value is inside; a value above all is outside (and the context gives both the quantiles and the full range)
    assert c["concentration_in_range"]["value"] is True and "1-99 % quantiles" in c["concentration_in_range"]["context"]
    assert "all:" in c["concentration_in_range"]["context"]
    cm = by_name(mid, "conditions")
    assert {"condition_distance", "condition_distance_near"} <= set(cm)
    assert cm["condition_distance_near"]["value"] >= cm["condition_distance"]["value"]       # fewer rows: farther
    assert "near compounds" in cm["condition_distance_near"]["meaning"]
    far = uncertainty.assess({"smiles": "C12C3C4C1C5C2C3C45", **BASE}, reference=ref)[0]
    cf = by_name(far, "conditions")
    assert cf["condition_distance_near"]["value"] is None and cf["condition_distance"]["value"] is not None


def test_quantile_range_flags_the_tail():
    """With many rows the 1-99 % quantiles leave out the extreme values: a query at the largest one is outside."""
    import pandas as pd
    raw = synthetic_release()
    extra = raw[(raw.BaseMaterial == "Cu") & (raw.medium_family == "NaCl")].copy()
    extra = pd.concat([extra] * 4, ignore_index=True)
    extra["Temperatue_Celsius"] = 20.0 + np.arange(len(extra)) * 0.1
    extra["sample_id"] = [f"T{i:04d}" for i in range(len(extra))]
    dd = rows.load(pd.concat([raw, extra], ignore_index=True), build="synthetic-t")
    t = dd.loc[(dd.BaseMaterial.astype(str) == "Cu") & (dd.medium_family.astype(str) == "NaCl"), "Temperatue_Celsius"]
    r = uncertainty.Reference(dd)
    hi_rec, mid_rec = uncertainty.assess([{"smiles": "c1ccc2[nH]nnc2c1", **{**BASE, "temperature_C": float(t.max())}},
                                          {"smiles": "c1ccc2[nH]nnc2c1", **{**BASE, "temperature_C": float(t.median())}}],
                                         reference=r)
    assert by_name(hi_rec, "conditions")["temperature_in_range"]["value"] is False
    assert "temperature" in " ".join(hi_rec["domain"]["reasons"]) and hi_rec["domain"]["conditions"] == "borderline"
    assert by_name(mid_rec, "conditions")["temperature_in_range"]["value"] is True


def test_labels_say_what_the_numbers_are(d, ref):
    rec = uncertainty.assess({"smiles": "c1ccc2[nH]nnc2c1", **BASE}, reference=ref)[0]
    near = by_name(rec, "near_compounds")
    # fewer than 20 compounds with repeats on Cu in NaCl: the global repeat SD, and the label says so
    assert near["repeat_sd"]["value"] == pytest.approx(ref.repeat_sd, abs=1e-4)
    assert near["repeat_sd"]["context"].startswith("all metals and media")
    joint = by_name(rec, "conditions")["joint_similarity"]
    assert "left out" in joint["meaning"] and "training mean" in joint["meaning"]
    assert rec["domain"]["verdict"] == "inside" and rec["domain"]["meaning"] == uncertainty.INSIDE_MEANS
    assert uncertainty.INSIDE_MEANS in rec["domain"]["reasons"] and "not accurate" in uncertainty.DOMAIN_RULES[-1]


def test_near_sd_of_one_value(d, tmp_path):
    keep = ~((d[uncertainty.pdata.FLAT] == "NC(N)=S").to_numpy() & (np.arange(len(d)) != np.flatnonzero(
        (d[uncertainty.pdata.FLAT] == "NC(N)=S").to_numpy())[0]))
    dd = d[keep].reset_index(drop=True)
    dd.attrs.update(d.attrs)
    r = uncertainty.Reference(dd)
    sims = (r.keys == "NC(N)=S").astype(float)                 # thiourea alone is near
    from excorr_workbench.modeling import predict
    q = predict.build_queries([{"smiles": "NC(N)=S", **BASE}], dd)[0].iloc[0]
    out = {x["name"]: x for x in uncertainty._near(q, r, sims, 0.5)[0]}
    assert out["near_values"]["value"] == 1
    assert out["near_sd"]["value"] is None and out["near_sd"]["context"] == "one value: no spread to show"


def test_a_value_given_but_not_used_lowers_the_verdict(d, ref):
    """A temperature of 500 deg C is dropped with a message; the verdict was still 'inside' and its reasons did not
    say so. Now, as for a concentration that is not given, it is at least borderline and the reason names it."""
    ok, hot, blank, unit, word = uncertainty.assess(
        [{"smiles": "c1ccc2[nH]nnc2c1", **BASE},
         {"smiles": "c1ccc2[nH]nnc2c1", **{**BASE, "temperature_C": 500}},
         {"smiles": "c1ccc2[nH]nnc2c1", **{**BASE, "conc_mM": 0}},
         {"smiles": "c1ccc2[nH]nnc2c1", **{k: v for k, v in BASE.items() if k != "conc_mM"}, "conc": "1",
          "conc_unit": "furlongs"},
         {"smiles": "c1ccc2[nH]nnc2c1", **{**BASE, "duration_h": "a day"}}], reference=ref)
    assert ok["domain"]["verdict"] == "inside"
    why = " ".join(hot["domain"]["reasons"])
    assert hot["domain"]["verdict"] == "borderline" and hot["domain"]["conditions"] == "borderline"
    assert "not used" in why and "temperature 500 deg C" in why
    assert any("temperature 500" in m for m in hot["messages"]) and hot["query"]["Temperatue_Celsius"] is None
    for rec, part in ((blank, "concentration 0"), (unit, "furlongs"), (word, "duration_h not a number")):
        why = " ".join(rec["domain"]["reasons"])
        assert rec["domain"]["conditions"] == "borderline" and part in why, why
        assert "concentration not given" not in why                       # it was given, and the reason says why
    assert any("not used" in r for r in uncertainty.DOMAIN_RULES)


def test_ph_in_the_domain(d, ref):
    acid, buffered = uncertainty.assess([{"smiles": "c1ccc2[nH]nnc2c1", **{**BASE, "metal": "Fe", "medium": "1 M HCl",
                                                                         "medium_conc_M": None, "pH": 7}},
                                         {"smiles": "c1ccc2[nH]nnc2c1", **{**BASE, "pH": 7}}], reference=ref)
    why = " ".join(acid["domain"]["reasons"])
    assert acid["domain"]["conditions"] == "borderline" and "does not fit 1 M HCl" in why
    assert by_name(acid, "conditions")["pH_in_range"]["value"] is None             # no training row gives a pH
    assert buffered["domain"]["conditions"] == "borderline" and "pH" in " ".join(buffered["domain"]["reasons"])
