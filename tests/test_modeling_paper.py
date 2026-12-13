"""The vendored paper code (excorr_workbench.modeling.paper) gives the same results as the paper's code on the release.

Needs the release table (EXCORR2_DATA, e.g. data/excorr_v2_0.parquet of a clone of the ExCorr 2.0 release) and the
paper's experiment folder (EXCORR2_PAPER_EXP, the folder experiments/ of the same clone); skipped otherwise.

The paper code is used strictly read-only:
  - its modules are imported from PAPER_EXP with sys.dont_write_bytecode (no __pycache__ there);
  - EXCORR2_WORK points to a temporary folder before `data` is imported, and the paper's helpers that write files
    (check_build and no_archive, the folder guards of load(); write_atomic, used by mol_features for its cache) are
    replaced by no-ops on the imported module, so the paper code writes nothing, anywhere;
  - fm_fewshot.py runs its experiment when imported, so its two weight functions are compiled from a copy of their
    source (read with ast) instead;
  - split.py would read the steel test list from the temporary work folder; it is pointed at the folder's
    results/fs_steel_papers.csv (read);
  - the paper protocol check reads the paper's predictions of its CV over papers (cache/fm_pred/study__*.parquet,
    written by running the release's experiments/fm_run.py, the paper's CV over papers; not distributed) and its
    results/t_cells.csv, and is skipped if they are not there;
  - the build's parsers (v2_harmonize.py in the experiment folder) are imported the same way.
The paper's modules are removed from sys.modules afterwards (their names, e.g. `data`, `models`, are generic).
"""
import ast
import hashlib
import os
import pathlib
import sys
import warnings

import numpy as np
import pandas as pd
import pytest

from excorr_workbench.modeling import evaluate, features, holdout, models, rows, transfer
from excorr_workbench.modeling.paper import alloy as v_alloy
from excorr_workbench.modeling.paper import data as v_data
from excorr_workbench.modeling.paper import fam as v_fam
from excorr_workbench.modeling.paper import fm_fewshot as v_fm
from excorr_workbench.modeling.paper import split as v_split
from excorr_workbench.modeling.paper import models as v_models
from excorr_workbench.modeling.paper import rankm as v_rankm
from excorr_workbench.modeling.paper import sar as v_sar
from excorr_workbench.modeling.paper import score as v_score

PAPER_EXP = pathlib.Path(os.environ.get("EXCORR2_PAPER_EXP") or "experiments_folder_not_set")
PAPER_MODULES = ("data", "sar", "alloy", "rankm", "models", "score", "s6_paper_variants", "fam", "split")
PAPER_CACHE = PAPER_EXP / "cache" / "fm_pred"          # written by experiments/fm_run.py (CV over papers); read only
DATA = os.environ.get("EXCORR2_DATA")

pytestmark = pytest.mark.skipif(not (DATA and pathlib.Path(DATA).is_file() and (PAPER_EXP / "data.py").is_file()),
                                reason="needs EXCORR2_DATA (the release table) and EXCORR2_PAPER_EXP (its experiments/ folder)")


@pytest.fixture(scope="module")
def paper(tmp_path_factory):
    """The paper's modules, imported read-only (see the module docstring)."""
    work = tmp_path_factory.mktemp("paper_work")
    old_path, old_bytecode = list(sys.path), sys.dont_write_bytecode
    clash = [m for m in PAPER_MODULES if m in sys.modules]
    assert not clash, f"modules named like the paper's are loaded already: {clash}"
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("EXCORR2_WORK", str(work))
        mp.delenv("EXCORR2_MATERIAL", raising=False)
        sys.dont_write_bytecode = True
        sys.path.insert(0, str(PAPER_EXP))
        try:
            import data
            mp.setattr(data, "check_build", lambda: None)       # no guard files
            mp.setattr(data, "no_archive", lambda path=None: None)
            mp.setattr(data, "write_atomic", lambda f, write: None)   # no feature cache
            assert data.WORK == work and data.DATA == pathlib.Path(DATA)
            import alloy
            import fam
            import models
            import rankm
            import s6_paper_variants
            import sar
            import score
            import split
            # split.py reads results/fs_steel_papers.csv of the work folder: point it at the experiment folder's file
            mp.setattr(split, "TEST_FILE", PAPER_EXP / "results" / "fs_steel_papers.csv")
            ns = type("Paper", (), dict(data=data, sar=sar, alloy=alloy, rankm=rankm, models=models, score=score,
                                        s6=s6_paper_variants, fam=fam, split=split))
            ns.d = data.load()
            yield ns
        finally:
            sys.path[:] = old_path
            sys.dont_write_bytecode = old_bytecode
            for m in PAPER_MODULES:
                sys.modules.pop(m, None)


@pytest.fixture(scope="module")
def mine(paper):
    return rows.load(DATA)


@pytest.fixture(autouse=True)
def _cache(tmp_path, monkeypatch):
    """The workbench's structure cache goes to a temporary folder."""
    monkeypatch.setenv("EXCORR_WORKBENCH_CONFIG", str(tmp_path / "config"))
    monkeypatch.setenv("EXCORR_WORKBENCH_CACHE", str(tmp_path / "cache"))


def fewshot_source():
    """weights and support_share compiled from a copy of fm_fewshot.py's source (the module runs when imported)."""
    tree = ast.parse((PAPER_EXP / "fm_fewshot.py").read_text(encoding="utf-8"))
    keep = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ("weights", "support_share")]
    assert len(keep) == 2
    ns = {"np": np}
    exec(compile(ast.Module(body=keep, type_ignores=[]), "fm_fewshot.py (copy)", "exec"), ns)
    return ns["weights"], ns["support_share"]


def same(a: dict, b: dict) -> bool:
    return a.keys() == b.keys() and all(a[k] == b[k] or (pd.isna(a[k]) and pd.isna(b[k])) for k in a)


# ------------------------------------------------------------------------------------------------ rows and target
def test_rows_target_groups_identical(paper, mine):
    """load(): the same rows in the same order with every column equal (paper_group with linked papers merged, y,
    the condition columns, compound, scaffolds merged by merge_groups, categories), and the same build id."""
    pd.testing.assert_frame_equal(mine, paper.d)
    assert len(mine) == 56767 and mine.paper_group.nunique() == 2568        # build f51ccae9a5cf
    ie = np.r_[-250.0, -1, 0, 37.5, 99.5, 99.99, 100, 120]
    np.testing.assert_array_equal(v_data.ip_of(ie), paper.data.ip_of(ie))
    np.testing.assert_array_equal(v_data.ie_of(ie / 50), paper.data.ie_of(ie / 50))
    assert (v_data.IE_CAP, v_data.TARGET, v_data.MATERIAL_DEFAULT) == (paper.data.IE_CAP, paper.data.TARGET,
                                                                       paper.data.MATERIAL_DEFAULT)
    assert mine.attrs["build"] == paper.data.build_id()


def test_group_functions_on_other_input(paper, mine):
    """paper_groups, merge_groups, paper_key and cell_key on inputs that load() does not produce."""
    raw = pd.read_parquet(DATA)
    raw = raw[v_data.default_rows(raw)].copy()
    raw = v_data.structure_columns(raw)
    sub = raw.iloc[::7]
    np.testing.assert_array_equal(v_data.paper_groups(raw, sub), paper.data.paper_groups(raw, sub))
    rng = np.random.default_rng(0)
    g = rng.choice([f"s{i}" for i in range(300)], 5000)
    c = rng.choice([f"c{i}" for i in range(400)] + [""], 5000)
    np.testing.assert_array_equal(v_data.merge_groups(g, c), paper.data.merge_groups(g, c))
    np.testing.assert_array_equal(v_rankm.paper_key(mine), paper.rankm.paper_key(paper.d))
    np.testing.assert_array_equal(v_rankm.cell_key(mine), paper.rankm.cell_key(paper.d))


# ------------------------------------------------------------------------------------------------ inputs
def test_compact_description_of_every_structure(paper, mine):
    s = sorted(mine[v_data.STRUCT].unique())
    want = paper.sar.table(s)
    pd.testing.assert_frame_equal(v_sar.table(s), want)
    pd.testing.assert_frame_equal(features.compact_table(s), want, check_names=False)


def test_condition_and_material_inputs(paper, mine):
    for variant in (None, "base+comp_stated", "base+comp_rounded", "family", "family+comp", "base+block"):
        pd.testing.assert_frame_equal(v_data.material(mine, variant), paper.data.material(paper.d, variant))
    pd.testing.assert_frame_equal(v_alloy.composition_inputs(mine, with_basis=True),
                                  paper.alloy.composition_inputs(paper.d, with_basis=True))
    pd.testing.assert_frame_equal(mine[v_data.NUM_COND + v_data.CAT_COND].reset_index(drop=True),
                                  paper.data.design(paper.d, ("cond",)))
    # the model inputs as a whole: compact = s6_paper_variants.features(d, set()) (the paper's lgbm_sar), cond = the
    # same without the molecule (lgbm_cond)
    for kind, opt in (("compact", set()), ("cond", {"nomol"})):
        F = features.Features(kind).fit(mine).transform(mine)
        pd.testing.assert_frame_equal(F.set_axis([f"f{i}" for i in range(F.shape[1])], axis=1),
                                      paper.s6.features(paper.d, opt))


def test_morgan_counts_as_mol_features(paper, mine):
    s = sorted(mine[v_data.STRUCT].unique())[::25]
    mf = paper.data.mol_features(s)                 # its cache write is a no-op here
    want = mf[[f"fp_{i}" for i in range(paper.data.N_FP)]].to_numpy()
    np.testing.assert_array_equal(features.morgan(s), want)


# ------------------------------------------------------------------------------------------------ folds, model, scores
def test_group_folds(paper, mine):
    for seed in range(4):
        np.testing.assert_array_equal(v_models.group_folds(mine.paper_group, 5, seed),
                                      paper.models.group_folds(paper.d.paper_group, 5, seed))
    mg = (mine.BaseMaterial == "Mg").to_numpy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)       # Mg: one paper holds 56 % of the rows
        np.testing.assert_array_equal(v_models.group_folds(mine.paper_group[mg], 5, 1),
                                      paper.models.group_folds(paper.d.paper_group[mg], 5, 1))
    assert v_models.LGBM == paper.models.LGBM


def test_compact_lightgbm_is_the_papers_fit(paper, mine):
    """The point prediction of the compact model equals the paper's fit_predict on the same rows (Mg, one fold)."""
    mg = (mine.BaseMaterial == "Mg").to_numpy()
    d, d0 = mine[mg].reset_index(drop=True), paper.d[mg].reset_index(drop=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        folds = v_models.group_folds(d.paper_group, 5, 0)
    small = [j for j in range(5) if (folds == j).sum() < 1000]       # a fold that is not the large paper
    te = folds == small[0]
    tr = ~te
    X0 = paper.s6.features(d0, set())
    want = paper.models.fit_predict(X0[tr], d0.y.to_numpy()[tr], X0[te], "lgbm", seed=0)
    got, _, _ = models.make("compact", members=0).fit(d[tr], d.y[tr]).predict(d[te])
    np.testing.assert_array_equal(got, want)


@pytest.mark.filterwarnings("ignore:All-NaN slice:RuntimeWarning")      # bootstrap of a group without cells (both codes)
def test_cell_scores(paper, mine):
    """CellScorer (R2 inside cells, pairs, R2, MAE, bootstrap intervals, paired differences) for a fixed prediction."""
    y = mine.y.to_numpy()
    p = y + np.random.default_rng(0).normal(0, 0.3, len(y))
    scored = np.arange(len(y)) % 3 != 0
    for group in (None, mine.BaseMaterial.astype(str).to_numpy()):
        a = v_score.CellScorer(mine, scored, group=group, B=200, seed=1)
        b = paper.score.CellScorer(paper.d, scored, group=group, B=200, seed=1)
        assert same(a.summary(p, "x"), b.summary(p, "x"))
        assert a.counts() == b.counts()
        assert same(a.compare(p, y + 0.1, "x", "y"), b.compare(p, y + 0.1, "x", "y"))
    assert v_score.self_test(mine, scored, p) == paper.score.self_test(paper.d, scored, p)
    s = evaluate.scores(mine, np.where(scored, p, np.nan))
    s0 = paper.score.CellScorer(paper.d, scored, B=1).summary(p, "x", ci=False)
    assert (s["r2c"], s["pairs"], s["r2"], s["mae"]) == (s0["r2c_all"], s0["pairs_all"], s0["r2_all"], s0["mae_all"])


def test_transfer_weights():
    weights, support_share = fewshot_source()
    for n_pool in (0, 1, 10, 900, 45_000, 100_000):
        for n_sup in (1, 7, 100, 3_000):
            for share in (None, 0.1, 0.25, 0.5, 0.9):
                np.testing.assert_array_equal(v_fm.weights(n_pool, n_sup, share), weights(n_pool, n_sup, share))
            assert v_fm.support_share(n_pool, n_sup) == support_share(n_pool, n_sup)
            if n_pool:
                t = np.r_[np.zeros(n_pool, bool), np.ones(n_sup, bool)]
                np.testing.assert_array_equal(transfer.target_weights(t), weights(n_pool, n_sup))


# ------------------------------------------------------------------------------------------------ steel test, protocol
def test_steel_test_list_is_the_papers_file():
    """The vendored list (package data) is a byte copy of the experiment folder's results/fs_steel_papers.csv."""
    live = (PAPER_EXP / "results" / "fs_steel_papers.csv").read_bytes()
    assert v_split.TEST_FILE.read_bytes() == live
    assert hashlib.sha256(live).hexdigest() in v_split.TEST_FILE.with_name("fs_steel_papers.SOURCE.txt").read_text()


def test_families_masks_and_holdout(paper, mine):
    np.testing.assert_array_equal(v_fam.family_of(mine), paper.fam.family_of(paper.d))
    assert v_fam.AGG == paper.fam.AGG
    pd.testing.assert_frame_equal(v_split.test_papers(), paper.split.test_papers())
    a, b = v_split.masks(mine), paper.split.masks(paper.d)          # check=True: 684 test rows of 10 papers
    assert a.keys() == b.keys()
    for k in a:
        np.testing.assert_array_equal(a[k], b[k], err_msg=k)
    assert a["test"].sum() == 684 and a["blocked"].sum() == 703
    kept, info = holdout.apply(mine, "steel-test")
    assert info["steel-test"] == {"papers_listed": 10, "papers_found": 10, "rows": 703}
    assert len(kept) == len(mine) - 703 and kept.sample_id.isin(mine.sample_id[a["dev"]]).all()


@pytest.mark.filterwarnings("ignore:All-NaN slice:RuntimeWarning")
@pytest.mark.parametrize("arm, label", [("lgbm_sar", "compact (lgbm_sar)"), ("lgbm_cond", "conditions only (lgbm_cond)")])
def test_paper_protocol_reproduces_t_cells(mine, arm, label):
    """--protocol paper: the paper's own predictions of its CV over papers (cache/fm_pred, 20 repetitions; written
    by the release's experiments/fm_run.py, not distributed), scored on the rows, folds and families of
    evaluate.paper_protocol, give t_cells.csv / t_numbers.txt exactly."""
    files = [PAPER_CACHE / f"study__{arm}__rep{r}.parquet" for r in range(evaluate.PAPER_REPS)]
    if not all(f.is_file() for f in files):
        pytest.skip("the paper's predictions are not there (not distributed; experiments/fm_run.py writes them)")
    dd, score_rows, G, info = evaluate.paper_protocol(mine)
    P = {}
    for r, f in enumerate(files):
        t = pd.read_parquet(f).set_index("sample_id")
        assert len(t) == len(dd)                                    # every development row predicted
        fold = t.fold.reindex(dd.sample_id).to_numpy()
        np.testing.assert_array_equal(evaluate.make_folds(dd, None, "kfold", 5, r), fold)   # the same folds
        P[r] = t.pred.reindex(dd.sample_id).to_numpy(float)
    # the label keys the bootstrap's stream of repetition indices (CellScorer.boot_seeds): the paper's arm label
    s = evaluate.scores(dd, P, rows=score_rows, group=G, ci=True, B=2000, seed=0, label=label)
    ref = pd.read_csv(PAPER_EXP / "results" / "t_cells.csv")
    ref = ref[(ref.arm == label) & (ref.scope == "nine families")].iloc[0]
    for m in ("r2c", "pairs", "r2", "mae"):
        for suffix in ("", "_lo", "_hi"):
            assert s[m + suffix] == pytest.approx(ref[f"{m}_all{suffix}"], rel=1e-4, abs=1e-6), m + suffix
    want = evaluate.PAPER_REFERENCE["compact" if arm == "lgbm_sar" else "cond"]
    assert all(round(s[k], 3) == v for k, v in want.items())


BUILD_TOOLS = PAPER_EXP          # the release ships the build's parsers as experiments/v2_harmonize.py


@pytest.mark.skipif(not (BUILD_TOOLS / "v2_harmonize.py").is_file(), reason="needs the build code (v2_harmonize.py)")
def test_build_parsers_identical():
    """modeling/paper/harmonize.py = the build's v2_harmonize.py (imported read-only, no bytecode) on every printed
    medium, every printed concentration and a sample of structures of the release."""
    from excorr_workbench.modeling.paper import harmonize as v_h
    old_path, old_bytecode = list(sys.path), sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(BUILD_TOOLS))
    try:
        assert "v2_harmonize" not in sys.modules
        import v2_harmonize as b_h
        raw = pd.read_parquet(DATA, columns=["AggressiveComponent", "conc_value", "conc_unit", "MW", "SMILES"])
        for text in raw.AggressiveComponent.dropna().unique():
            assert v_h.medium_parse(text) == b_h.medium_parse(text), text
        for v, u, mw in raw[["conc_value", "conc_unit", "MW"]].drop_duplicates().itertuples(index=False):
            a, b = v_h.conc_convert(v, u, mw), b_h.conc_convert(v, u, mw)
            assert a == b or all(x == y or (x != x and y != y) for x, y in zip(a, b)), (v, u, mw)
        for s in raw.SMILES.dropna().unique()[::20]:
            assert v_h.mol_info(s) == b_h.mol_info(s), s
    finally:
        sys.path[:] = old_path
        sys.dont_write_bytecode = old_bytecode
        sys.modules.pop("v2_harmonize", None)
