"""Model core of the workbench: training rows, features, models with intervals, the transfer mode, and the
cross-validation by paper group with the paper's scores. No web code.

    rows        rows.load(path): the paper's rows and target IP, with the build id of the data (d.attrs["build"])
    features    feature frames: the compact description, Morgan fingerprints, conditions, material
    models      the model interface (fit, predict -> mean, lo, hi) and the models: compact, lgbm_fp, cond, rf, knn, gp
    transfer    the paper's transfer model (pool + target rows, target weighted up) as a mode of any model
    evaluate    cross_validate by paper group (k folds or leave one paper out, repetitions), scores (R2, MAE, R2
                inside cells, pairs, per-paper means, interval coverage), paired differences, the paper's protocol
    holdout     papers held out of an evaluation (the paper's steel test set, a DOI list)
    compare     the command that compares models in one table
    predict     query rows from what a user enters (with messages), models fitted on every row of a build, saved and
                reloaded (pickles for this machine; portable files of the LightGBM models for shipping)
    uncertainty how far a prediction for a new compound under given conditions can be trusted: chemical and
                condition distance, spread of near compounds, model spreads, cross-validated error at that distance,
                an applicability-domain verdict with its rules
    paper/      frozen copies of the paper's code (data, sar, alloy, rankm, score, models, fm_fewshot, fam, split,
                harmonize) and the steel test list; tests/test_paper_manifest.py holds their digests
    vendored    guard(): calls into paper/ turn its SystemExit into VendoredError

Evaluation options (holdouts, leave one paper out, repetitions, paired runs) never change how a model for use is
fitted: that always takes every row, and no value is filtered (IE capped at 99.99 % only, accelerators kept).

Example:

    from excorr_workbench.modeling import rows, models, evaluate
    d = rows.load("excorr_v2_0.parquet")
    mg = rows.select(d, {"BaseMaterial": "Mg"})
    s, res = evaluate.evaluate(models.make("compact"), mg)
"""
