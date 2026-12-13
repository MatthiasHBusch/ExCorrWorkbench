"""Compare models in the cross-validation by paper group and print one table. Evaluation only: every option here
changes how models are tested, never how a model for use is fitted (that always takes every row).

    python -m excorr_workbench.modeling.compare --data <excorr_v2_0.parquet> [--where BaseMaterial=Mg]
        [--models compact,lgbm_fp,rf,knn,gp] [--folds 5] [--seed 0] [--members 10] [--interval predictive|model]
        [--transfer] [--paired] [--scheme kfold|lopo] [--reps 1] [--per-paper] [--paper-table FILE]
        [--holdout steel-test] [--holdout-dois FILE] [--protocol paper] [--ci] [--out file.csv]

Rows: the paper's rows (default filter, no value threshold: accelerators are kept; IE is only capped at 99.99 %).
--where COLUMN=VALUE[,VALUE...] (repeatable) selects rows: by default the models are trained and scored on them only.
    With --transfer the selection is the target instead: every model is fitted in the transfer mode on all rows
    (pool + target rows, target rows weighted up by the paper's rule, or --share / --factor) and scored on the target
    rows. The folds run over the selection's paper groups in both modes; the rows of a held-out paper leave the pool
    too.
--paired runs every model both ways (selection only and transfer, with --where) on the same folds, or, without
    --where, all models on the same folds, and prints the paired differences with the paper's paired bootstrap
    interval. Off by default: it doubles the runtime with --where.
--scheme lopo: leave one paper group out instead of --folds groups (many fits: refused above --max-folds groups; the
    time to go is printed). --reps R: R repetitions with seeds seed..seed+R-1 (folds and models), scores averaged.
--per-paper adds the per-paper means (every paper counts once; read pairs/paper first, R2c/paper is dominated by
    papers with little spread inside their cells); --paper-table FILE writes the scores of every paper.
--holdout steel-test leaves the paper groups of the paper's 10 steel test papers out of the evaluation;
    --holdout-dois FILE those of the papers listed in FILE (one DOI per line).
--protocol paper repeats the paper's own cross-validation over papers (t_cells.py): steel test papers held out,
    scored on the nine families ("other metals" trained on, not scored), groups = families, 20 repetitions, 2,000
    bootstrap draws, no bootstrap members (point predictions; --members to add them); the paper's numbers are printed
    beside.
--data defaults to the data file of the workbench (EXCORR2_DATA, else the saved setting).

Columns: R2 and MAE on the scored rows (IP), R2 inside cells (r2c) and the share of pairs in the right order, the
share of measured values inside the interval (cover; "cover<0" on the accelerators, IP < 0) and its mean width (IP),
the fit and predict time summed over folds and repetitions (seconds). --ci adds 95 % bootstrap intervals over papers.
"""
import argparse
import sys
import time

import numpy as np
import pandas as pd

from .. import config
from . import evaluate, holdout, models, rows
from .transfer import Transfer
from .vendored import VendoredError

DEFAULT_MODELS = "compact,lgbm_fp,rf,knn,gp"
LGBM_MODELS = ("compact", "lgbm_fp", "cond")


def build_parser():
    p = argparse.ArgumentParser(prog="python -m excorr_workbench.modeling.compare",
                                description="Compare models in the cross-validation by paper group.")
    p.add_argument("--data", help="the release table excorr_v2_0.parquet")
    p.add_argument("--where", action="append", default=[], metavar="COLUMN=VALUE[,VALUE]",
                   help="select rows (repeatable), e.g. BaseMaterial=Mg")
    p.add_argument("--models", default=DEFAULT_MODELS, help=f"comma-separated, of {', '.join(models.MODELS)}")
    p.add_argument("--folds", type=int, default=5, help="k of the k-fold scheme")
    p.add_argument("--scheme", choices=evaluate.SCHEMES, default="kfold",
                   help="kfold (group_folds over paper groups) or lopo (leave one paper group out)")
    p.add_argument("--max-folds", type=int, default=300, help="refuse leave-one-paper-out above this many groups")
    p.add_argument("--reps", type=int, help="repetitions (seeds seed, seed+1, ...); default 1, 20 with --protocol paper")
    p.add_argument("--seed", type=int, default=0, help="seed of the folds and the models")
    p.add_argument("--members", type=int, help="bootstrap members of the LightGBM models (interval); default 10, "
                                               "0 with --protocol paper")
    p.add_argument("--interval", choices=sorted(models.INTERVALS), default="predictive",
                   help="LightGBM interval: predictive (where a new measurement falls) or model (spread of the model)")
    p.add_argument("--level", type=float, default=0.9, help="level of the intervals")
    p.add_argument("--transfer", action="store_true", help="the selection is the target of the transfer mode")
    p.add_argument("--paired", action="store_true", help="identical folds for all arms and paired differences")
    p.add_argument("--share", type=float, help="transfer: the target's share of the total weight")
    p.add_argument("--factor", type=float, help="transfer: weight of one target row")
    p.add_argument("--holdout", choices=holdout.NAMES, help="leave these papers out of the evaluation")
    p.add_argument("--holdout-dois", metavar="FILE", help="leave the papers listed in FILE (one DOI per line) out")
    p.add_argument("--protocol", choices=["paper"], help="the paper's cross-validation over papers (t_cells.py)")
    p.add_argument("--per-paper", action="store_true", help="add per-paper means (every paper counts once)")
    p.add_argument("--paper-table", metavar="FILE", help="write the scores of every paper (CSV, all models)")
    p.add_argument("--ci", action="store_true", help="95 %% bootstrap intervals over papers")
    p.add_argument("--B", type=int, help="bootstrap draws (default 1000; 2000 with --protocol paper)")
    p.add_argument("--out", help="write the table as CSV")
    p.add_argument("--quiet", action="store_true", help="no progress lines")
    return p


def make_model(name, a, seed=None):
    kw = {"level": a.level, "seed": a.seed if seed is None else seed}
    if name in LGBM_MODELS:
        kw.update(members=a.members, interval=a.interval)
    return models.make(name, **kw)


def _f(v, nd=3):
    return "" if v is None or pd.isna(v) else f"{v:.{nd}f}"


def _fmt_table(head, lines):
    width = [max(len(h), *(len(x[i]) for x in lines)) for i, h in enumerate(head)]
    fmt = lambda xs: "  ".join(x.ljust(w) if i == 0 else x.rjust(w) for i, (x, w) in enumerate(zip(xs, width)))
    return "\n".join([fmt(head), fmt(["-" * w for w in width])] + [fmt(x) for x in lines])


def table_text(t: pd.DataFrame, ci: bool, per_paper: bool = False) -> str:
    def with_ci(r, m, nd=3):
        v = _f(r.get(m), nd)
        return v + (f" [{_f(r.get(m + '_lo'), nd)}, {_f(r.get(m + '_hi'), nd)}]" if ci and f"{m}_lo" in r else "")
    head = ["model", "R2", "MAE", "R2 in cells", "pairs"]
    if per_paper:
        head += ["R2c/paper", "pairs/paper", "MAE/paper"]
    head += ["cover", "cover<0", "width", "fit s", "predict s"]
    lines = []
    for _, r in t.iterrows():
        x = [r.model, _f(r.r2), _f(r.mae), with_ci(r, "r2c"), with_ci(r, "pairs")]
        if per_paper:
            x += [with_ci(r, "r2c_mp"), with_ci(r, "pairs_mp"), _f(r.get("mae_mp"))]
        x += [_f(r.get("cover"), 2), _f(r.get("cover_neg"), 2), _f(r.get("width"), 2), _f(r.fit_s, 1), _f(r.predict_s, 1)]
        lines.append(x)
    return _fmt_table(head, lines)


def diff_text(diffs: list[dict], per_paper: bool) -> str:
    ms = ["r2c", "pairs", "r2", "mae"] + (["r2c_mp", "pairs_mp"] if per_paper else [])
    names = {"r2c": "d R2 in cells", "pairs": "d pairs", "r2": "d R2", "mae": "d MAE", "r2c_mp": "d R2c/paper",
             "pairs_mp": "d pairs/paper"}
    lines = [[f"{x['arm']} - {x['ref']}"] + [f"{x[f'd_{m}']:+.3f} [{x[f'd_{m}_lo']:+.3f}, {x[f'd_{m}_hi']:+.3f}]"
                                             for m in ms] for x in diffs]
    return _fmt_table(["arm - reference"] + [names[m] for m in ms], lines)


def plan_arms(names, spec, a):
    """(label, model name, mode) per arm; mode: all | selection | transfer."""
    arms = []
    for n in names:
        if spec and a.paired:
            arms += [(n, n, "selection"), (f"{n}+transfer", n, "transfer")]
        elif spec and a.transfer:
            arms.append((f"{n}+transfer", n, "transfer"))
        else:
            arms.append((n, n, "selection" if spec else "all"))
    return arms


def lopo_refusal(g: int, names, spec, a) -> str:
    """Why leave-one-paper-out is refused: the folds and the fits per fold of the models asked for (a LightGBM model
    fits 1 + its bootstrap members, the others once; each arm of --paired or --transfer counts)."""
    arms = plan_arms(names, spec, a)
    per_fold = sum(1 + a.members if name in LGBM_MODELS else 1 for _, name, _ in arms)
    lgbm = sorted({name for _, name, _ in arms if name in LGBM_MODELS})
    how = (f"; each LightGBM model ({', '.join(lgbm)}) fits 1 + {a.members} bootstrap members"
           if lgbm and a.members else "")
    return (f"leave-one-paper-out would need {g} folds above --max-folds {a.max_folds}: {per_fold} fit"
            f"{'s' if per_fold != 1 else ''} per fold for --models {','.join(names)}, {g * per_fold:,} in all{how}. "
            "Select fewer rows (--where), or raise --max-folds")


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    try:
        return _run(a)
    except VendoredError as e:                   # the paper's code stopped on these data
        print(str(e), file=sys.stderr)
        return 2


def _run(a) -> int:
    paper = a.protocol == "paper"
    reps = a.reps or (evaluate.PAPER_REPS if paper else 1)
    a.members = (0 if paper else 10) if a.members is None else a.members
    B = a.B or (2000 if paper else 1000)
    ci = a.ci or paper
    unknown = [m.strip() for m in a.models.split(",") if m.strip() and m.strip() not in models.MODELS]
    if unknown:                                  # before the data are loaded: a typo costs no wait
        print(f"unknown models {unknown}; known: {', '.join(models.MODELS)}", file=sys.stderr)
        return 2
    try:
        spec = rows.parse_where(a.where)
    except ValueError as e:
        print(e, file=sys.stderr)
        return 2
    path = config.data_path(a.data)
    if path is None:
        print("no data file: give --data or set EXCORR2_DATA", file=sys.stderr)
        return 2
    log = None if a.quiet else (lambda m: print(m, file=sys.stderr, flush=True))
    t_all = time.perf_counter()
    d = rows.load(path)
    missing = [c for c in spec if c not in d.columns]
    if missing:
        print(f"--where: no column {', '.join(map(repr, missing))} in the rows", file=sys.stderr)
        return 2
    if paper and spec:
        print("--protocol paper scores the nine families of all rows; it takes no --where", file=sys.stderr)
        return 2
    if a.transfer and not spec:
        print("--transfer needs a target (--where)", file=sys.stderr)
        return 2
    group, hinfo = None, {}
    if paper:
        d, score_rows, group, hinfo = evaluate.paper_protocol(d)
        fold_rows, sel = np.ones(len(d), bool), np.ones(len(d), bool)
    else:
        if a.holdout or a.holdout_dois:
            d, hinfo = holdout.apply(d, a.holdout, a.holdout_dois)
        sel = rows.mask(d, spec)
        score_rows = fold_rows = sel
    if not score_rows.any():
        print(f"no rows for {spec}", file=sys.stderr)
        return 2
    if a.scheme == "lopo":
        g = evaluate.n_groups(d, fold_rows)
        if g > a.max_folds:
            print(lopo_refusal(g, [m.strip() for m in a.models.split(",") if m.strip()], spec, a), file=sys.stderr)
            return 2
    if log:
        log(f"{len(d)} rows loaded in {time.perf_counter() - t_all:.1f} s (build {d.attrs['build']})"
            + (f"; held out {hinfo}" if hinfo else ""))
    folds = [evaluate.make_folds(d, fold_rows, a.scheme, a.folds, a.seed + r) for r in range(reps)]
    note = evaluate.fold_note(d, folds[0], score_rows)
    names = [m.strip() for m in a.models.split(",") if m.strip()]
    arms = plan_arms(names, spec, a)
    preds, out, tables = {}, [], []
    for label, name, mode in arms:
        m = make_model(name, a)
        if mode == "transfer":
            m = Transfer(m, spec, share=a.share, factor=a.factor)
        res = evaluate.repeat(m, d, reps, a.seed, folds=folds, score_rows=score_rows,
                              train_rows=sel if mode == "selection" else None, log=log)
        P = {r.seed: r.mean for r in res}
        L, H = {r.seed: r.lo for r in res}, {r.seed: r.hi for r in res}
        preds[label] = P
        boot_label = evaluate.PAPER_LABELS.get(label, label) if paper else label      # the paper's bootstrap stream
        s = evaluate.scores(d, P, L, H, rows=score_rows, group=group, ci=ci, B=B, seed=a.seed, label=boot_label,
                            per_paper=a.per_paper)
        s.update(model=label, fit_s=sum(r.fit_seconds for r in res), predict_s=sum(r.predict_seconds for r in res),
                 folds=int(len(np.unique(folds[0][score_rows & (folds[0] >= 0)]))), reps=reps,
                 interval=res[0].infos[0].get("interval_used", res[0].infos[0].get("interval")))
        out.append(s)
        if a.paper_table:
            tables.append(evaluate.paper_table(d, P, score_rows).assign(model=label))
        if log:
            log(f"{label}: R2 {s['r2']:.3f}, R2 in cells {s['r2c']:.3f}, pairs {s['pairs']:.3f}, cover {s.get('cover', np.nan):.2f}, "
                f"fit {s['fit_s']:.0f} s")
    t = pd.DataFrame(out)
    s0 = out[0]
    what = ("the paper's protocol (t_cells.py): steel test papers held out, nine families scored" if paper else
            f"transfer, target {spec}" if a.transfer and not a.paired else f"rows {spec}" if spec else "all rows")
    scheme = f"{s0['folds']} folds by paper group" if a.scheme == "kfold" else f"leave one paper group out ({s0['folds']} folds)"
    print(f"ExCorr build {d.attrs['build']}, target {rows.TARGET}, material {rows.MATERIAL}; {what}")
    if hinfo:
        print(f"held out of the evaluation: {hinfo}")
    print(f"scored: {s0['rows']} rows ({s0.get('rows_neg', 0)} accelerators, IP < 0), {s0['papers']} papers, {s0['cells']} "
          f"cells with >= 2 compounds, {s0['pair_count']} pairs; {scheme}, {reps} repetition(s) from seed {a.seed}; "
          f"interval {a.level:.0%}" + (f", LightGBM {a.interval} with {a.members} bootstrap members"
                                       if any(n in LGBM_MODELS for n in names) else ""))
    if note and a.scheme == "kfold":
        print(note)
    print(table_text(t, ci, a.per_paper))
    if paper:
        ref = evaluate.PAPER_REFERENCE
        print("paper (t_numbers.txt, 'all'): compact R2 in cells {r2c:.3f} [{r2c_lo:.3f}, {r2c_hi:.3f}], pairs {pairs:.3f} "
              "[{pairs_lo:.3f}, {pairs_hi:.3f}], R2 {r2:.3f}, MAE {mae:.3f}".format(**ref["compact"])
              + "; conditions only R2 in cells {r2c:.3f}, pairs {pairs:.3f}".format(**ref["cond"]))
    if a.paired:
        diffs = []
        if spec:
            for n in names:
                diffs.append(evaluate.paired(d, preds[f"{n}+transfer"], preds[n], score_rows, f"{n}+transfer", n,
                                             group=group, B=B, seed=a.seed, per_paper=a.per_paper))
        ref_label = arms[0][0]
        for label, _, mode in arms[1:]:
            if mode != "transfer":
                diffs.append(evaluate.paired(d, preds[label], preds[ref_label], score_rows, label, ref_label,
                                             group=group, B=B, seed=a.seed, per_paper=a.per_paper))
        if diffs:
            print(f"\npaired differences (same folds and repetitions; 95 % paired bootstrap over papers, {B} draws):")
            print(diff_text(diffs, a.per_paper))
            if a.out:
                pd.DataFrame(diffs).to_csv(str(a.out).replace(".csv", "") + "_paired.csv", index=False, float_format="%.5g")
    print(f"total time {time.perf_counter() - t_all:.0f} s")
    if a.out:
        t.to_csv(a.out, index=False, float_format="%.5g")
    if a.paper_table:
        pd.concat(tables).to_csv(a.paper_table, index=False, float_format="%.5g")
    return 0


if __name__ == "__main__":
    sys.exit(main())
