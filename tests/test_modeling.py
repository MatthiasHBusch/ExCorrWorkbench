"""Unit tests of the model core on a small synthetic table with the columns of the release (built here; the release
itself is checked in test_modeling_paper.py)."""
import numpy as np
import pandas as pd
import pytest
from rdkit import Chem
from rdkit.Chem import Descriptors

from excorr_workbench.modeling import compare, evaluate, features, holdout, models, rows, transfer
from excorr_workbench.modeling.paper import data as pdata
from excorr_workbench.modeling.paper import fm_fewshot

SMILES = ["c1ccc2[nH]nnc2c1", "S=c1[nH]c2ccccc2s1", "NC(N)=S", "c1c[nH]cn1", "c1ccc2[nH]cnc2c1", "Nc1ccccc1",
          "c1ccncc1", "OC(=O)c1ccccc1O", "O=C([O-])c1ccccc1O.[Na+]", "CCCCCCCCCCCCN", "OCC(O)CO", "Cc1ccc2[nH]nnc2c1",
          "SCc1ccccc1", "C(=Nc1ccccc1)c1ccccc1", "NNC(=O)c1ccncc1", "O=C(O)CCCCC(=O)O", "CCCCCCCC(=O)O", "Oc1ccccc1",
          "c1ccsc1", "Nc1nc(N)nc(N)n1", "OC(=O)C(O)C(O)C(=O)O", "CC(=O)O", "c1ccc2ncccc2c1", "O=[N+]([O-])c1ccccc1",
          "C1CCNCC1", "N#Cc1ccccc1"]
METALS = [("Cu", "copper", "Cu"), ("Fe", "mild steel", "mild steel"), ("Mg", "Mg AZ31", "AZ31")]


def synthetic_release(n_papers=30, seed=0) -> pd.DataFrame:
    """A release-like table: papers on Cu, Fe and Mg, each testing six compounds at two concentrations. The target
    depends on the structure (size, nitrogen, sulfur), the concentration and the paper, plus noise."""
    rng = np.random.default_rng(seed)
    info = {}
    for s in SMILES:
        m = Chem.MolFromSmiles(s)
        p = pdata.parent(s)
        n_n = sum(a.GetSymbol() == "N" for a in p.GetAtoms())
        n_s = sum(a.GetSymbol() == "S" for a in p.GetAtoms())
        info[s] = (Chem.MolToInchiKey(m).split("-")[0], Descriptors.MolWt(m), 0.04 * p.GetNumHeavyAtoms() + 0.25 * (n_n > 0) + 0.35 * (n_s > 0))
    recs = []
    for p in range(n_papers):
        metal, family, alloy = METALS[p % 3]
        medium = ("NaCl", "3.5 % NaCl", 0.6) if p % 2 else ("HCl", "1 M HCl", 1.0)
        method = ["weight loss", "impedance", "potentiodynamic polarization"][(p // 3) % 3]
        effect = rng.normal(0, 0.15)
        for s in rng.choice(SMILES, 6, replace=False):
            key, mw, base = info[s]
            for conc in (0.5, 5.0):
                ip = 0.2 + base + 0.3 * np.log10(conc) + effect + rng.normal(0, 0.08)
                recs.append({
                    "sample_id": f"S{p:03d}-{len(recs):04d}", "default_filter": True, "value_ok": True, "scope_flags": "",
                    "repeats_values_of": "", "isomeric_SMILES": s, "inchikey_skeleton": key, "compound_key": key,
                    "active_metal": "", "BaseMaterial": metal, "alloy_family": family, "Alloy": alloy,
                    "material_composition": "Al 3.1, Zn 0.9, Mn 0.3, Mg bal (wt%)" if p == 2 else "",
                    "material_designation": "", "substrate_as_reported": "", "medium_family": medium[0],
                    "AggressiveComponent": medium[1], "medium_conc_M": medium[2], "Method": method,
                    "Temperatue_Celsius": 25.0 + 5 * (p % 2), "duration_h": 24.0, "pH": np.nan,
                    "conc_value": f"{conc:g}", "conc_unit": "mM", "conc_mM": conc, "conc_ppm": conc * mw,
                    "conc_basis": "molar", "IE": float(100 * (1 - 10 ** (-ip))), "DOI": f"10.1/p{p:02d}",
                    "References": "", "source_block": "mined"})
    d = pd.DataFrame(recs)
    # rows the paper's load() leaves out: outside the default filter, retraction noted, repeats of an earlier paper
    extra = d.iloc[:3].copy()
    extra["sample_id"] = ["X1", "X2", "X3"]
    extra["default_filter"] = [False, True, True]
    extra["scope_flags"] = ["", "retraction_noted", ""]
    extra["repeats_values_of"] = ["", "", "10.1/p00"]
    extra["DOI"] = "10.1/p00-dup"
    return pd.concat([d, extra], ignore_index=True)


@pytest.fixture(autouse=True)
def _cache(tmp_path, monkeypatch):
    """Structure-feature caches go to a temporary folder."""
    monkeypatch.setenv("EXCORR_WORKBENCH_CONFIG", str(tmp_path / "config"))
    monkeypatch.setenv("EXCORR_WORKBENCH_CACHE", str(tmp_path / "cache"))


@pytest.fixture(scope="module")
def d():
    return rows.load(synthetic_release(), build="synthetic")


SMALL = {"compact": {"members": 3, "lgbm": {"n_estimators": 60}}, "lgbm_fp": {"members": 3, "lgbm": {"n_estimators": 60}},
         "cond": {"members": 3, "lgbm": {"n_estimators": 60}}, "rf": {"n_estimators": 40}, "knn": {}, "gp": {"max_rows": 200}}


def split(d):
    te = d.paper_group.isin(sorted(d.paper_group.unique())[::5]).to_numpy()
    return ~te, te


# ------------------------------------------------------------------------------------------------ rows
def test_load_rows_target_and_build(d):
    assert len(d) == 360                                   # the three extra rows are left out
    assert not d.sample_id.isin(["X1", "X2", "X3"]).any()
    np.testing.assert_allclose(d.y, pdata.ip_of(d.IE))
    assert d.attrs["build"] == "synthetic" and d.attrs["target"] == "ip_cap99.99_neg"
    assert d.paper_group.nunique() == 30
    assert pdata.ip_of(100.0) == pytest.approx(4.0) and pdata.ip_of(-50.0) < 0     # cap from above only


def test_where_parsing_and_masks(d):
    spec = rows.parse_where(["BaseMaterial=Mg,Cu", "Method=impedance"])
    assert spec == {"BaseMaterial": ["Mg", "Cu"], "Method": ["impedance"]}
    m = rows.mask(d, spec)
    assert m.sum() == ((d.BaseMaterial.astype(str).isin(["Mg", "Cu"])) & (d.Method.astype(str) == "impedance")).sum() > 0
    sel = rows.select(d, {"BaseMaterial": "Mg"})
    assert len(sel) == 120 and sel.attrs["build"] == "synthetic"
    with pytest.raises(ValueError):
        rows.parse_where(["BaseMaterial"])
    with pytest.raises(KeyError):
        rows.mask(d, {"nope": "x"})


# ------------------------------------------------------------------------------------------------ features
def test_features_fix_categories(d):
    f = features.Features("compact").fit(d)
    F = f.transform(d)
    assert F.shape[1] == 46 + 1 + 7 + 1 + 25 and list(F.columns[:2]) == ["heavy atoms", "logP (Crippen)"]
    # rows given with plain strings (not from load) get the same codes; an unseen category becomes missing
    raw = d.head(4).copy()
    for c in ("BaseMaterial", "medium_family", "Method", "active_metal"):
        raw[c] = raw[c].astype(str)
    raw.loc[3, "BaseMaterial"] = "Unobtainium"
    G = f.transform(raw)
    assert (G.BaseMaterial.cat.codes[:3].to_numpy() == F.BaseMaterial.cat.codes[:3].to_numpy()).all()
    assert pd.isna(G.BaseMaterial.iloc[3])
    assert list(G.medium_family.cat.categories) == f.categories["medium_family"]


def test_compact_table_cache_and_unreadable(tmp_path):
    t = features.compact_table(["CCO", "not a smiles", "CCO"])
    assert t.shape == (3, 46) and t.iloc[1].isna().all() and t.iloc[0].equals(t.iloc[2])
    assert (features.cache_dir()).exists() and any(features.cache_dir().glob("compact_v1_*.parquet"))


def test_morgan_and_tanimoto():
    fp = features.morgan(["c1ccccc1O.[Na+]", "Oc1ccccc1", ""], counts=False, n_bits=2048)
    assert (fp[0] == fp[1]).all() and fp[2].sum() == 0         # parent structure; empty SMILES -> zeros
    S = features.tanimoto(fp, fp)
    assert S[0, 1] == 1 and S[2, 2] == 0 and S[0, 2] == 0


# ------------------------------------------------------------------------------------------------ models
@pytest.mark.parametrize("name", list(models.MODELS))
def test_interface(d, name):
    tr, te = split(d)
    m = models.make(name, **SMALL[name])
    with pytest.raises(RuntimeError):
        m.predict(d[te])
    m.fit(d[tr], d.y[tr])
    mean, lo, hi = m.predict(d[te])
    assert mean.shape == lo.shape == hi.shape == (te.sum(),)
    assert np.isfinite(mean).all() and np.isfinite(lo).all() and (lo <= hi).all()
    if name != "rf":                                   # symmetric intervals around the point prediction
        assert (lo <= mean + 1e-12).all() and (mean <= hi + 1e-12).all()
    i = m.info
    assert i["build"] == "synthetic" and i["rows"] == tr.sum() and i["feature_version"] and i["interval"]
    assert i["paper_groups"] == d.paper_group[tr].nunique() and i["model"] == m.name
    c = m.clone()
    assert c.info is None and m.name == name
    if name != "gp":                                   # the GP's params add its fitted settings
        assert c.params == m.params


@pytest.mark.parametrize("name", ["compact", "rf", "knn", "gp"])
def test_reproducible_and_level(d, name):
    tr, te = split(d)
    a = models.make(name, **SMALL[name]).fit(d[tr], d.y[tr]).predict(d[te])
    b = models.make(name, **SMALL[name]).fit(d[tr], d.y[tr]).predict(d[te])
    for x, y in zip(a, b):
        np.testing.assert_array_equal(x, y)
    narrow = models.make(name, level=0.5, **SMALL[name]).fit(d[tr], d.y[tr]).predict(d[te])
    assert ((a[2] - a[1]) >= (narrow[2] - narrow[1]) - 1e-12).all()


def test_lgbm_without_members_has_no_interval(d):
    tr, te = split(d)
    mean, lo, hi = models.make("compact", members=0, lgbm={"n_estimators": 30}).fit(d[tr], d.y[tr]).predict(d[te])
    assert np.isfinite(mean).all() and np.isnan(lo).all() and np.isnan(hi).all()


def test_group_bootstrap():
    g = np.array(["a", "a", "b", "c", "c", "c"])
    c = models.group_bootstrap(g, 50, seed=3)
    assert c.shape == (50, 6)
    assert (c[:, 0] == c[:, 1]).all() and (c[:, 3] == c[:, 5]).all()         # a group is drawn as a whole
    per_group = c[:, [0, 2, 3]]
    assert (per_group.sum(1) == 3).all()                                        # as many draws as groups
    perm = np.array([5, 4, 3, 2, 1, 0])
    np.testing.assert_array_equal(models.group_bootstrap(g[perm], 50, seed=3), c[:, perm])   # row order does not matter
    np.testing.assert_array_equal(models.group_bootstrap(g, 50, seed=3), c)


def test_zero_weights_leave_rows_out(d):
    tr, _ = split(d)
    w = np.where(np.arange(tr.sum()) % 2 == 0, 1.0, 0.0)
    m = models.make("knn").fit(d[tr], d.y[tr], sample_weight=w)
    assert m.info["rows"] == int(w.sum())
    with pytest.raises(ValueError):
        models.make("knn").fit(d[tr], d.y[tr], sample_weight=-w)


def test_knn_uses_measured_analogues(d):
    """A structure measured on the same metal and medium predicts (about) its own values there."""
    m = models.make("knn", k=1).fit(d, d.y)
    nb = m.neighbours(d.head(5))
    assert (nb.sim == 1).all() and (nb.level == 0).all()
    mean, lo, hi = m.predict(d.head(5))
    t = d.assign(s=d.isomeric_SMILES.astype(str), m=d.BaseMaterial.astype(str), f=d.medium_family.astype(str))
    want = t.groupby(["s", "m", "f"]).y.mean()
    got = [want[(r.s, r.m, r.f)] for r in t.head(5).itertuples()]
    np.testing.assert_allclose(mean, got)


def test_gp_subsample_keeps_weighted_rows_first(d):
    gp = models.make("gp", max_rows=100)
    w = np.ones(len(d))
    w[:30] = 5.0
    pick = gp._subsample(w)
    assert len(pick) == 100 and set(range(30)) <= set(pick)


def test_gp_latent_sd_follows_the_nearest_rows(d):
    """The GP conditions each query on the training rows nearest by its kernel: a compound measured on this metal in
    this medium under these conditions gets a small latent SD, an unrelated structure about the prior SD."""
    gp = models.make("gp", max_rows=200, local_rows=64).fit(d, d.y)
    prior = float(np.sqrt(gp.s2_))
    cu = d[(d.BaseMaterial.astype(str) == "Cu") & (d.medium_family.astype(str) == "NaCl")]
    measured = cu.iloc[[0]].reset_index(drop=True)
    cubane = measured.copy()
    for c in (pdata.STRUCT, pdata.FLAT):
        cubane[c] = "C12C3C4C1C5C2C3C45"
    other_metal = measured.copy()
    other_metal["BaseMaterial"] = "Mg"
    q = pd.concat([measured, cubane, other_metal], ignore_index=True)
    _, latent, noise = gp.predict_parts(q)
    assert latent[0] < 0.6 * prior and latent[1] > 0.9 * prior and latent[0] < latent[2] < latent[1]
    assert (noise == noise[0]).all() and noise[0] > 0
    rows_, k = gp.local(q)
    key = features.structure_key(d).to_numpy()
    assert rows_.shape == (3, 64) and (np.diff(k, axis=1) <= 1e-12).all()        # highest kernel value first
    assert key[rows_[0, 0]] == measured[pdata.FLAT].iloc[0]                     # its own rows come first
    # a method left empty is the average over the training rows' methods, not a method unlike all of them
    no_method, odd_method = measured.copy(), measured.copy()
    no_method["Method"], odd_method["Method"] = "", "divination"
    lat_none, lat_odd = gp.predict_parts(pd.concat([no_method, odd_method], ignore_index=True))[1]
    assert lat_none < lat_odd
    # conditioning on more rows can only lower the latent SD; predictions are deterministic
    gp.local_rows = 200
    assert (gp.predict_parts(q)[1] <= latent + 1e-9).all()
    np.testing.assert_array_equal(gp.predict_parts(q)[0], gp.predict_parts(q)[0])
    with pytest.raises(ValueError):
        models.make("gp", rho={"BaseMaterial": 0.0, "medium_family": 0.5, "Method": 0.7})


def test_compact_table_is_safe_with_threads(tmp_path):
    """Threads (the server's preparation and a request) describe structures at the same time: no error, nothing
    lost, no temporary file left."""
    import threading
    sets = [SMILES[i::4] + ["CCO"] for i in range(4)]
    errors, got = [], {}

    def work(i):
        try:
            got[i] = features.compact_table(sets[i])
        except Exception as e:                       # noqa: BLE001 - collected for the assertion
            errors.append(e)

    features._SAR_MEM.clear()
    th = [threading.Thread(target=work, args=(i,)) for i in range(4)]
    for t in th:
        t.start()
    for t in th:
        t.join()
    assert not errors and all(len(got[i]) == len(sets[i]) for i in range(4))
    features._SAR_MEM.clear()
    disk = pd.read_parquet(features._sar_file())
    assert set(SMILES) | {"CCO"} <= set(disk.index) and not disk.index.duplicated().any()
    assert not list(features.cache_dir().glob("*.tmp"))
    # a broken cache file is ignored (and replaced), not an error
    features._SAR_MEM.clear()
    features._sar_file().write_bytes(b"not a parquet file")
    assert features.compact_table(["CCN"]).shape == (1, 46)


def test_vendored_systemexit_becomes_an_error(d):
    """The paper's code stops with SystemExit; called from the workbench it is an ordinary exception."""
    from excorr_workbench.modeling.vendored import VendoredError, guard
    with pytest.raises(VendoredError, match="x: stop"):
        with guard("x"):
            raise SystemExit("stop")
    raw = synthetic_release().drop(columns=["isomeric_SMILES"])
    with pytest.raises(VendoredError, match="neither"):
        rows.load(raw, build="broken")
    odd = d.copy()
    odd["BaseMaterial"], odd["alloy_family"] = "Fe", "unobtainium steel"     # a steel family fam.py has no rule for
    with pytest.raises(VendoredError, match="family_of"):
        evaluate.paper_protocol(odd)


# ------------------------------------------------------------------------------------------------ transfer
def test_paper_rule():
    t = np.r_[np.zeros(900, bool), np.ones(100, bool)]
    w = transfer.target_weights(t)
    assert (w[~t] == 1).all() and (w[t] == 3).all()                    # 900 / (3 * 100)
    assert transfer.target_share(w, t) == pytest.approx(0.25)         # a quarter where the rule is not capped
    np.testing.assert_array_equal(w, fm_fewshot.weights(900, 100))
    t2 = np.r_[np.zeros(100_000, bool), np.ones(10, bool)]
    assert transfer.target_weights(t2)[-1] == 50                       # cap
    t3 = np.r_[np.zeros(10, bool), np.ones(100, bool)]
    assert transfer.target_weights(t3)[-1] == 1                        # floor
    for n_p, n_t in ((900, 100), (100_000, 10), (10, 100), (5000, 7)):
        tt = np.r_[np.zeros(n_p, bool), np.ones(n_t, bool)]
        assert transfer.target_share(transfer.target_weights(tt), tt) == pytest.approx(fm_fewshot.support_share(n_p, n_t))


@pytest.mark.parametrize("share", [0.1, 0.25, 0.5, 0.9])
def test_share_is_exact(share):
    t = np.r_[np.zeros(700, bool), np.ones(37, bool)]
    w = transfer.target_weights(t, share=share)
    assert transfer.target_share(w, t) == pytest.approx(share)
    np.testing.assert_allclose(w, fm_fewshot.weights(700, 37, share))


def test_share_ends_factor_and_own_results():
    t = np.r_[np.zeros(50, bool), np.ones(10, bool)]
    assert (transfer.target_weights(t, share=0)[t] == 0).all()               # pool only
    w1 = transfer.target_weights(t, share=1)
    assert (w1[~t] == 0).all() and (w1[t] == 1).all()                         # target only
    assert (transfer.target_weights(t, factor=7)[t] == 7).all()
    own = np.zeros(60, bool)
    own[-3:] = True
    w = transfer.target_weights(t, own=own, own_factor=4)                    # paper rule: own rows 4 x a target row
    assert w[-1] == pytest.approx(4 * w[-4]) and w[-4] == pytest.approx(50 / 30)
    w = transfer.target_weights(t, share=0.4, own=own, own_factor=4)         # share stays exact
    assert transfer.target_share(w, t) == pytest.approx(0.4) and w[-1] == pytest.approx(4 * w[-4])
    assert (transfer.target_weights(np.zeros(5, bool)) == 1).all()           # no target: plain weights
    assert (transfer.target_weights(np.ones(5, bool), share=0.3) == 1).all() # no pool: the target as it is
    with pytest.raises(ValueError):
        transfer.target_weights(t, share=0.2, factor=3)
    with pytest.raises(ValueError):
        transfer.target_weights(t, share=1.5)
    with pytest.raises(ValueError):
        transfer.target_weights(t, own=~t)


def test_transfer_wrapper(d):
    mg = rows.mask(d, {"BaseMaterial": "Mg"})
    only = transfer.Transfer(models.make("knn"), {"BaseMaterial": "Mg"}, share=1).fit(d, d.y)
    assert only.info["rows"] == mg.sum() and only.info["transfer"]["target_share"] == 1
    pool = transfer.Transfer(models.make("knn"), {"BaseMaterial": "Mg"}, share=0).fit(d, d.y)
    assert pool.info["rows"] == (~mg).sum()
    paper = transfer.Transfer(models.make("compact", **SMALL["compact"]), {"BaseMaterial": "Mg"}).fit(d, d.y)
    assert paper.info["transfer"]["target_row_weight"] == 1.0                # 240 pool rows / (3 * 120) < 1 -> floor 1
    own = d.assign(own_result=mg & (np.arange(len(d)) % 10 == 0))
    w, t, o = transfer.Transfer(models.make("knn"), {"BaseMaterial": "Mg"}, factor=5, own_factor=2).weights(own)
    assert (w[t & ~o] == 5).all() and (w[o] == 10).all() and (w[~t] == 1).all()
    mean, lo, hi = paper.predict(d[mg])
    assert np.isfinite(mean).all()
    c = paper.clone()
    assert c.info is None and c.base.info is None and c.params["target"] == {"BaseMaterial": "Mg"}


# ------------------------------------------------------------------------------------------------ evaluation
def test_scores_of_a_perfect_prediction(d):
    y = d.y.to_numpy()
    s = evaluate.scores(d, y, y, y)
    assert s["r2"] == 1 and s["r2c"] == 1 and s["pairs"] == 1 and s["mae"] == 0 and s["cover"] == 1 and s["width"] == 0
    assert s["cells"] > 0 and s["rows"] == len(d)


def test_cross_validate_by_paper_group(d):
    s, res = evaluate.evaluate(models.make("knn"), d, k=3, seed=1)
    assert np.isfinite(res.mean).all()
    f = pd.DataFrame({"g": d.paper_group, "f": res.folds})
    assert (f.groupby("g").f.nunique() == 1).all()                 # a paper group never sits in two folds
    assert s["folds"] == 3 and s["r2c"] > 0 and 0 < s["cover"] <= 1 and s["fit_s"] >= 0
    # transfer mode: scored on the target rows, trained on pool + target of the other folds
    mg = rows.mask(d, {"BaseMaterial": "Mg"})
    st, rt = evaluate.evaluate(transfer.Transfer(models.make("knn"), {"BaseMaterial": "Mg"}), d, k=3, score_rows=mg)
    assert np.isfinite(rt.mean[mg]).all() and np.isnan(rt.mean[~mg]).all() and st["rows"] == mg.sum()


def test_compare_command(tmp_path, capsys):
    f = tmp_path / "release.parquet"
    synthetic_release().to_parquet(f)
    out = tmp_path / "t.csv"
    assert compare.main(["--data", str(f), "--models", "knn,cond", "--members", "2", "--folds", "3", "--quiet",
                         "--out", str(out)]) == 0
    text = capsys.readouterr().out
    assert "R2 in cells" in text and "knn" in text and "cond" in text and "360 rows" in text
    assert set(pd.read_csv(out).model) == {"knn", "cond"}
    assert compare.main(["--data", str(f), "--models", "knn", "--where", "BaseMaterial=Mg", "--transfer", "--folds", "3",
                         "--quiet", "--ci"]) == 0
    text = capsys.readouterr().out
    assert "knn+transfer" in text and "120 rows" in text and "[" in text
    assert compare.main(["--data", str(f), "--where", "BaseMaterial=Ti", "--quiet"]) == 2
    # mistakes in the arguments end with a message and exit code 2, not a traceback
    capsys.readouterr()
    assert compare.main(["--data", str(f), "--models", "knn,nosuchmodel", "--quiet"]) == 2
    assert "unknown models ['nosuchmodel']" in capsys.readouterr().err
    assert compare.main(["--data", str(f), "--models", "knn", "--where", "NoSuchColumn=1", "--quiet"]) == 2
    assert "no column 'NoSuchColumn'" in capsys.readouterr().err
    assert compare.main(["--data", str(f), "--models", "knn", "--where", "BaseMaterial", "--quiet"]) == 2
    assert "COLUMN=VALUE" in capsys.readouterr().err


# ------------------------------------------------------------------------------------------------ predictive interval
def test_weighted_quantile():
    v = np.array([3.0, 1.0, 4.0, 2.0])
    assert models.weighted_quantile(v, np.ones(4), 0.5) == pytest.approx(2.5)
    # a weight of 2 counts about like the value twice (exactly in the limit of many values)
    rng = np.random.default_rng(0)
    x, w = rng.normal(size=2000), rng.integers(1, 3, 2000)
    a = models.weighted_quantile(x, w, [0.05, 0.5, 0.95])
    b = models.weighted_quantile(np.repeat(x, w), np.ones(w.sum()), [0.05, 0.5, 0.95])
    np.testing.assert_allclose(a, b, atol=0.01)


def test_predictive_interval_from_out_of_bag_residuals(d):
    tr, te = split(d)
    m = models.make("compact", members=5, min_group=60, lgbm={"n_estimators": 60}).fit(d[tr], d.y[tr])
    i = m.info
    assert i["interval_used"] == "predictive" and i["interval"].startswith("predictive")
    oob = i["out_of_bag"]
    assert oob["rows"] + oob["rows_without"] == tr.sum() and oob["rows"] > 100
    assert "*" in oob["quantiles"] and set(oob["quantiles"]) - {"*"} <= {"Cu", "Fe", "Mg"}
    mean, lo, hi = m.predict(d[te])
    assert (lo <= mean).all() and (mean <= hi).all()
    # one pair of quantiles per base metal (or all rows): the offsets depend only on the metal
    off = pd.DataFrame({"metal": d.BaseMaterial[te].astype(str).to_numpy(), "lo": (lo - mean).round(9),
                        "hi": (hi - mean).round(9)})
    assert (off.groupby("metal")[["lo", "hi"]].nunique() == 1).all().all()
    spread = models.make("compact", members=5, interval="model", lgbm={"n_estimators": 60}).fit(d[tr], d.y[tr])
    assert spread.info["interval_used"] == "model" and "out_of_bag" not in spread.info
    s_mean, s_lo, s_hi = spread.predict(d[te])
    np.testing.assert_array_equal(s_mean, mean)                          # same point prediction
    assert (hi - lo).mean() > (s_hi - s_lo).mean()                       # the scatter of new papers is wider


def test_predictive_interval_fallback_and_coverage(d):
    tiny = d[d.paper_group.isin(sorted(d.paper_group.unique())[:2])]       # 2 papers, 24 rows
    m = models.make("compact", members=2, lgbm={"n_estimators": 20}).fit(tiny, tiny.y)
    assert m.info["interval_used"].startswith("model (fallback") or m.info["interval_used"] == "predictive"
    none = models.make("compact", members=1, lgbm={"n_estimators": 20}).fit(tiny, tiny.y)
    assert none.info["interval_used"].startswith("none")
    # in a cross-validation by paper the predictive interval covers far more measured values than the model spread
    cov = {}
    for kind in ("predictive", "model"):
        s, _ = evaluate.evaluate(models.make("compact", members=5, interval=kind, lgbm={"n_estimators": 60}), d, k=3)
        cov[kind] = s["cover"]
    assert cov["predictive"] > cov["model"] and cov["predictive"] > 0.7


# ------------------------------------------------------------------------------------------------ schemes, repetitions
def test_lopo_and_selection_folds(d):
    f = evaluate.make_folds(d, scheme="lopo")
    assert len(np.unique(f)) == d.paper_group.nunique() and (f >= 0).all()
    mg = rows.mask(d, {"BaseMaterial": "Mg"})
    f = evaluate.make_folds(d, mg, "kfold", 3, seed=0)
    assert (f[~mg] == -1).all() and set(f[mg]) == {0, 1, 2}               # other papers: always training rows
    s, res = evaluate.evaluate(models.make("knn"), d, folds=evaluate.make_folds(d, mg, "lopo"), score_rows=mg,
                               train_rows=mg)
    assert s["folds"] == d.paper_group[mg].nunique() and np.isfinite(res.mean[mg]).all()
    assert all(i["rows"] <= mg.sum() for i in res.infos)                   # the selection only


def test_repetitions_average(d):
    res = evaluate.repeat(models.make("knn"), d, reps=2, seed=4, k=3)
    assert [r.seed for r in res] == [4, 5] and not (res[0].folds == res[1].folds).all()
    P = {r.seed: r.mean for r in res}
    s = evaluate.scores(d, P, {r.seed: r.lo for r in res}, {r.seed: r.hi for r in res})
    one = [evaluate.scores(d, r.mean, r.lo, r.hi) for r in res]
    assert s["r2c"] == pytest.approx(np.mean([x["r2c"] for x in one]))
    assert s["cover"] == pytest.approx(np.mean([x["cover"] for x in one]))
    assert s["rows_neg"] == int((d.y < 0).sum())                            # accelerators counted, none dropped


def test_per_paper_scores_and_table(d):
    s, res = evaluate.evaluate(models.make("knn"), d, k=3, per_paper=True, ci=True, B=50)
    assert {"r2c_mp", "pairs_mp", "mae_mp", "r2c_mp_lo"} <= set(s)
    t = evaluate.paper_table(d, res.mean)
    assert len(t) == d.DOI.nunique() and t.rows.sum() == len(d) and t.rows.is_monotonic_decreasing
    assert s["mae_mp"] == pytest.approx(t.mae.mean())
    assert s["pairs_mp"] == pytest.approx(t.pairs[t.pair_count > 0].mean())


# ------------------------------------------------------------------------------------------------ holdouts
def test_holdout_by_doi_file_and_steel_test(tmp_path):
    raw = synthetic_release()
    raw.loc[raw.DOI == "10.1/p01", "DOI"] = "10.1002/jhet.3752"          # an Fe paper becomes a steel test paper
    d = rows.load(raw, build="synthetic")
    kept, info = holdout.apply(d, "steel-test")
    assert info["steel-test"]["papers_found"] == 1 and info["rows_removed"] == 12 and len(kept) == len(d) - 12
    assert kept.attrs["build"] == "synthetic" and "10.1002/jhet.3752" not in set(kept.DOI)
    f = tmp_path / "dois.txt"
    f.write_text("# papers to hold out\nhttps://doi.org/10.1/P00\n\ndoi:10.1/p03\n10.9/not-there\n", encoding="utf-8")
    kept, info = holdout.apply(d, dois=f)
    # 10.1/p00 is linked to its repeat 10.1/p00-dup (left out by load()), so its group holds just its 12 rows
    assert info["dois"] == {"file": str(f), "papers_listed": 3, "papers_found": 2, "rows": 24}
    assert not kept.DOI.isin(["10.1/p00", "10.1/p03"]).any()
    with pytest.raises(ValueError):
        holdout.apply(d, "nope")
    assert holdout.normalise_key(" DOI: 10.1/ABC ") == "10.1/abc"


# ------------------------------------------------------------------------------------------------ paired, protocol
def test_paired_differences(d):
    mg = rows.mask(d, {"BaseMaterial": "Mg"})
    res = evaluate.repeat(models.make("knn"), d, reps=2, k=3, score_rows=mg, train_rows=mg)
    P = {r.seed: r.mean for r in res}
    same = evaluate.paired(d, P, P, mg, "a", "b", B=100)
    assert same["d_r2c"] == 0 and same["d_r2c_lo"] == 0 and same["d_r2c_hi"] == 0 and same["seeds"] == 2
    Q = {k: v + 0.1 for k, v in P.items()}                       # a shift: same order inside cells, larger MAE
    x = evaluate.paired(d, Q, P, mg, "shifted", "knn", B=100)
    assert x["d_r2c"] == pytest.approx(0) and x["d_pairs"] == pytest.approx(0) and x["d_mae"] != 0


def test_compare_options(tmp_path, capsys):
    f = tmp_path / "release.parquet"
    synthetic_release().to_parquet(f)
    base = ["--data", str(f), "--quiet", "--folds", "3"]
    assert compare.main(base + ["--models", "knn,cond", "--members", "3", "--where", "BaseMaterial=Mg", "--paired",
                                "--per-paper", "--paper-table", str(tmp_path / "papers.csv"), "--B", "50"]) == 0
    text = capsys.readouterr().out
    assert "paired differences" in text and "knn+transfer - knn" in text and "cond - knn" in text
    assert "R2c/paper" in text and "cover<0" in text
    assert set(pd.read_csv(tmp_path / "papers.csv").model) == {"knn", "knn+transfer", "cond", "cond+transfer"}
    assert compare.main(base + ["--models", "knn", "--where", "BaseMaterial=Mg", "--scheme", "lopo"]) == 0
    assert "leave one paper group out (10 folds)" in capsys.readouterr().out
    capsys.readouterr()
    # the refusal counts the fits of the models asked for (it said "x 11 fits for LightGBM" whatever --models was)
    assert compare.main(base + ["--models", "knn", "--scheme", "lopo", "--max-folds", "5"]) == 2
    err = capsys.readouterr().err
    assert "1 fit per fold for --models knn" in err and "LightGBM" not in err and "11" not in err
    assert compare.main(base + ["--models", "knn,cond", "--members", "3", "--scheme", "lopo", "--max-folds", "5"]) == 2
    err = capsys.readouterr().err
    assert "5 fits per fold for --models knn,cond" in err and "LightGBM model (cond) fits 1 + 3" in err
    assert compare.main(base + ["--models", "cond", "--interval", "model", "--members", "2"]) == 0
    assert "LightGBM model with 2 bootstrap members" in capsys.readouterr().out
    assert compare.main(base + ["--models", "knn", "--holdout", "steel-test"]) == 0
    assert compare.main(["--data", str(f), "--quiet", "--models", "knn", "--protocol", "paper", "--reps", "2",
                         "--B", "50"]) == 0
    text = capsys.readouterr().out
    assert "paper's protocol" in text and "t_numbers.txt" in text and "2 repetition(s)" in text
    assert compare.main(["--data", str(f), "--quiet", "--protocol", "paper", "--where", "BaseMaterial=Mg"]) == 2
