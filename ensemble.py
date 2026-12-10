import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from train import compute_metrics

METRICS = ("accuracy", "balanced_accuracy", "macro_f1")
THRESHOLDS = np.round(np.concatenate([[0.0], np.arange(0.30, 1.0, 0.01)]), 2)


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def load_predictions(csv_path):
    df = pd.read_csv(csv_path)
    prob_cols = [c for c in df.columns if c.startswith("p_")]
    if not prob_cols:
        raise ValueError(f"{csv_path} has no probability columns (p_<class>). It was written by the "
                         f"older train.py: re-run that model with `python train.py --eval-only ...`.")
    classes = [c[2:] for c in prob_cols]
    return df.set_index("path").sort_index(), classes


def discover(run_dir):
    out = {}
    for seed_dir in sorted(Path(run_dir).glob("seed_*")):
        if not (seed_dir / "summary.json").exists():
            continue
        seed = int(seed_dir.name.split("_", 1)[1])
        for mf in seed_dir.rglob("metrics.json"):
            task = json.loads(mf.read_text())["task"]
            out.setdefault(seed, {})[task] = mf.parent
    return out


def load_split(dirs, split):
    frames, classes = {}, None
    for name, d in dirs.items():
        df, cls = load_predictions(d / f"predictions_{split}.csv")
        if classes is None:
            classes = sorted(cls)
        elif sorted(cls) != classes:
            raise ValueError(f"{name} predicts different classes from the other models")
        frames[name] = df
    paths = None
    for name, df in frames.items():
        if paths is None:
            paths = df.index
        elif not df.index.equals(paths):
            raise ValueError(f"{name}'s {split} images differ from the other models'. All models must be "
                             f"trained with the same data settings and seed.")
    first = next(iter(frames.values()))
    to_idx = {c: i for i, c in enumerate(classes)}
    y = first["true"].map(to_idx).to_numpy()
    probs = {n: df[[f"p_{c}" for c in classes]].to_numpy(float) for n, df in frames.items()}
    return y, probs, classes, first["asset"].to_numpy()


# --------------------------------------------------------------------------- #
# Combination rules
# --------------------------------------------------------------------------- #
def average(probs, members):
    return np.mean([probs[m] for m in members], axis=0)


def resolve(probs, spec):
    return average(probs, spec.split("+"))


def fallback_predict(p_primary, p_backup, t):
    use_backup = p_primary.max(1) < t
    pred = np.where(use_backup, p_backup.argmax(1), p_primary.argmax(1))
    return pred, use_backup.mean()


def score(y, pred, classes):
    m = compute_metrics(y, pred, classes)
    return {k: m[k] for k in METRICS}, m


# --------------------------------------------------------------------------- #
# Main experiment
# --------------------------------------------------------------------------- #
def run(runs, fallbacks, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    found = {name: discover(path) for name, path in runs.items()}
    for name, f in found.items():
        print(f"{name}: finished seeds {sorted(f)}")
    seeds = sorted(set.intersection(*(set(f) for f in found.values())))
    if not seeds:
        raise SystemExit("No seed has finished for every model yet.")
    print(f"Combining seeds present for every model: {seeds}\n")

    names = list(runs)
    rows, per_class = [], []
    for seed in seeds:
        tasks = set.intersection(*(set(found[n][seed]) for n in names))
        for task in sorted(tasks):
            dirs = {n: found[n][seed][task] for n in names}
            yv, pv, classes, _ = load_split(dirs, "val")
            yt, pt, classes_t, _ = load_split(dirs, "test")
            assert classes == classes_t

            def record(method, kind, pred_val, pred_test, **extra):
                v, _ = score(yv, pred_val, classes)
                t, full = score(yt, pred_test, classes)
                rows.append({"seed": seed, "task": task, "method": method, "kind": kind,
                             **{f"val_{k}": x for k, x in v.items()},
                             **{f"test_{k}": x for k, x in t.items()}, **extra})
                for c in classes:
                    pc = full["per_class"][c]
                    per_class.append({"seed": seed, "task": task, "method": method, "class": c,
                                      "recall": pc["recall"], "f1": pc["f1"], "support": pc["support"]})

            # Single models
            for n in names:
                record(n, "single", pv[n].argmax(1), pt[n].argmax(1))

            # Soft-voting ensembles of every subset with 2+ models
            for k in range(2, len(names) + 1):
                for combo in itertools.combinations(names, k):
                    record("avg(" + " + ".join(combo) + ")", "ensemble",
                           average(pv, combo).argmax(1), average(pt, combo).argmax(1))

            # Confidence fallback, threshold tuned on validation
            for primary, backup in fallbacks:
                bv, bt = resolve(pv, backup), resolve(pt, backup)
                best = None
                for t in THRESHOLDS:
                    pred, rate = fallback_predict(pv[primary], bv, t)
                    f1 = score(yv, pred, classes)[0]["macro_f1"]
                    # Ties go to the lowest threshold
                    if best is None or f1 > best[0] + 1e-12:
                        best = (f1, t)
                t = best[1]
                pred_v, _ = fallback_predict(pv[primary], bv, t)
                pred_t, rate_t = fallback_predict(pt[primary], bt, t)
                record(f"fallback({primary} -> {backup})", "fallback", pred_v, pred_t,
                       threshold=t, test_fallback_rate=rate_t)

    per_seed = pd.DataFrame(rows)
    per_seed.to_csv(out_dir / "per_seed.csv", index=False)
    pd.DataFrame(per_class).to_csv(out_dir / "per_class_per_seed.csv", index=False)
    summary = summarise(per_seed, names)
    per_class_summary = summarise_per_class(pd.DataFrame(per_class))
    write_report(summary, per_class_summary, seeds, out_dir)
    return summary, per_class_summary


def _pm(series):
    x = series.to_numpy(float) * 100
    return f"{x.mean():.2f} ± {(x.std(ddof=1) if len(x) > 1 else 0):.2f}"


def summarise(per_seed, names):
    out = []
    for (task, method), g in per_seed.groupby(["task", "method"], sort=False):
        row = {"task": task, "method": method, "kind": g["kind"].iloc[0], "seeds": len(g)}
        for k in METRICS:
            row[f"test {k} (%)"] = _pm(g[f"test_{k}"])
        row["val macro_f1 (%)"] = _pm(g["val_macro_f1"])
        if "threshold" in g and g["threshold"].notna().any():
            row["threshold (per seed)"] = ", ".join(f"{t:.2f}" for t in g["threshold"])
            row["test fallback rate (%)"] = f"{g['test_fallback_rate'].mean() * 100:.1f}"
        row["_test_macro_f1"] = g["test_macro_f1"].mean()
        row["_test_bal_acc"] = g["test_balanced_accuracy"].mean()
        row["_val_macro_f1"] = g["val_macro_f1"].mean()
        out.append(row)
    s = pd.DataFrame(out)
    for task, g in s.groupby("task"):
        singles = g[g.kind == "single"]
        ref = singles.loc[singles["_val_macro_f1"].idxmax()]
        idx = g.index
        s.loc[idx, "Δ macro-F1 vs best single (pts)"] = ((g["_test_macro_f1"] - ref["_test_macro_f1"]) * 100).round(2)
        s.loc[idx, "Δ bal. acc vs best single (pts)"] = ((g["_test_bal_acc"] - ref["_test_bal_acc"]) * 100).round(2)
        s.loc[idx, "reference single model"] = ref["method"]
    for col in ("threshold (per seed)", "test fallback rate (%)"):
        if col in s:
            s[col] = s[col].fillna("")   # only fallback rows have these
    return (s.sort_values(["task", "_test_macro_f1"], ascending=[True, False])
             .drop(columns=["_test_macro_f1", "_test_bal_acc", "_val_macro_f1"]).reset_index(drop=True))


def summarise_per_class(pc):
    g = pc.groupby(["task", "method", "class"], sort=False)
    out = g.agg(support=("support", "first"), recall=("recall", "mean"), f1=("f1", "mean")).reset_index()
    out["recall (%)"] = (out.pop("recall") * 100).round(1)
    out["f1 (%)"] = (out.pop("f1") * 100).round(1)
    return out


def write_report(summary, per_class, seeds, out_dir):
    summary.to_csv(out_dir / "summary.csv", index=False)
    per_class.to_csv(out_dir / "per_class.csv", index=False)
    recall_table = per_class.pivot_table(index=["task", "class", "support"], columns="method",
                                         values="recall (%)", sort=False).reset_index()
    recall_table.to_csv(out_dir / "per_class_recall_wide.csv", index=False)

    def md(df):
        try:
            return df.to_markdown(index=False)
        except ImportError:
            return df.to_string(index=False)

    with open(out_dir / "results.md", "w") as f:
        f.write(f"# Model combination results (test split, mean ± std over seeds {seeds})\n\n")
        f.write("Fallback thresholds and the reference single model are chosen on the validation "
                "split only.\n\n## Summary\n\n")
        f.write(md(summary) + "\n\n## Per-class test recall (%), mean over seeds\n\n")
        f.write(md(recall_table) + "\n")
    print(f"Saved results to {out_dir}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True, metavar="NAME=DIR",
                    help="model name and its results folder (containing seed_<n>/); first = baseline")
    ap.add_argument("--fallback", nargs="*", default=None, metavar="PRIMARY:BACKUP",
                    help="fallback pairs; BACKUP may be an average like a+b")
    ap.add_argument("--out", required=True, help="folder for the result tables")
    a = ap.parse_args()

    runs = dict(r.split("=", 1) for r in a.runs)
    names = list(runs)
    if a.fallback is None:
        base, others = names[0], names[1:]
        fallbacks = [(o, base) for o in others]
        if len(others) >= 1:
            fallbacks.append((base, "+".join(others)))
    else:
        fallbacks = [tuple(f.split(":", 1)) for f in a.fallback]
    for p, b in fallbacks:
        for n in [p, *b.split("+")]:
            if n not in runs:
                raise SystemExit(f"Unknown model '{n}' in --fallback; known: {names}")

    summary, _ = run(runs, fallbacks, Path(a.out))
    with pd.option_context("display.max_columns", None, "display.width", 200):
        print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
