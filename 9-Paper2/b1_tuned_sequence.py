"""
b1_tuned_sequence.py
====================

B1 (docs/paper2/b1_rules_2026-12-22.md, committed 67889d6 before any fit): tuned LightGBM,
tuned XGBoost and a GRU over the event prefix at the first add-to-cart, on the public datasets,
against the protocol's untuned models.

  python 9-Paper2/b1_tuned_sequence.py <dataset>          one dataset, writes
                                                          5-Results/paper2__b1__<dataset>__runs.csv
                                                          and ..__cells.csv
  python 9-Paper2/b1_tuned_sequence.py summary            paper2__b1__summary.csv + gate JSON
  python 9-Paper2/b1_tuned_sequence.py <dataset> --smoke  labels permuted, 2 trials, 1 seed,
                                                          1 split, 2 epochs; prints only

  datasets: retail_rocket, rees46_oct, rees46_nov, taobao, ga4

Tables come from the committed builders unchanged. The test part of each split is scored once,
at the end of each run; tuning and early stopping use an inner split of the training part only.
"""

import gc
import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent.parent
for sub in ["0-Shared", "8-REES46", "9-Paper2"]:
    sys.path.insert(0, str(ROOT / sub))
from paper1_protocol import PREFIX13, SEEDS, models, prepare, split  # noqa: E402

RES = ROOT / "5-Results"
DATASETS = ["retail_rocket", "rees46_oct", "rees46_nov", "taobao", "ga4"]
SPLITS = ["visitor_grouped", "temporal"]
N_TRIALS, MAX_TREES, ES_ROUNDS, TREE_FACTOR = 30, 2000, 50, 1.25
SEQ_LEN, EMB, HID, HEAD, DROP = 50, 8, 32, 64, 0.2
LR, BATCH, MAX_EPOCHS, PATIENCE = 1e-3, 512, 20, 3
N_BOOT, CHECK_TOL = 1000, 0.0005
THREADS = 4
SUMMARY_FILE = {
    "retail_rocket": "taobao__paper1-replication__all__summary.csv",  # its retail_rocket_roc_auc column
    "rees46_oct": "rees46__paper1-replication__from-2019-10-09__summary.csv",
    "rees46_nov": "rees46__paper1-replication__2019-Nov__all-month__summary.csv",
    "taobao": "taobao__paper1-replication__all__summary.csv",
    "ga4": "ga4__paper1-replication__summary.csv",
}


# ============================================================================
# DATA: first add-to-cart table (protocol order) + the events up to t0
# ============================================================================
def load(dataset):
    """Returns pref (index session_key, in the order run_plan used; columns visitorid, start_ts,
    y, t0, PREFIX13) and ev (session_key, timestamp, event, item)."""
    if dataset == "retail_rocket":  # as 6-Point-In-Time/probes/agg_probe.py
        pref = pd.read_parquet(ROOT / "1-Data/decision-time/prefix_dataset.parquet")
        pref = pref[pref["cutoff_k"] == 0].copy()
        ev = pd.read_csv(ROOT / "1-Data/events_clean.csv",
                         usecols=["timestamp", "visitorid", "event", "itemid", "session_key"])
        ev = ev.sort_values("timestamp", kind="stable").reset_index(drop=True)
        fc = (ev[(ev["event"] == "addtocart") & ev["session_key"].isin(set(pref["session_key"]))]
              .groupby("session_key").first()[["timestamp"]].rename(columns={"timestamp": "t0"}))
        start = ev.groupby("session_key")["timestamp"].min().rename("start_ts")
        pref = (pref.merge(fc, left_on="session_key", right_index=True)
                .merge(start, left_on="session_key", right_index=True).set_index("session_key"))
        ev = ev.rename(columns={"itemid": "item"})
    elif dataset == "ga4":
        import ga4_models as g4
        pref = g4.prefix.copy()
        ev = g4.ev[["session_key", "timestamp", "event", "items"]].copy()
        ev["item"] = ev["items"].map(lambda a: (g4.ids(a) or [None])[0])
        ev = ev.drop(columns="items")
    else:
        sys.argv = [sys.argv[0]] + {"rees46_oct": ["--from", "2019-10-09"],
                                    "rees46_nov": ["--month", "2019-Nov"],
                                    "taobao": ["--dataset", "taobao"]}[dataset]
        import replicate_paper1_rees46 as a
        pref = a.prefix.copy()
        pref["t0"] = a.risk.reindex(pref.index).values
        ev = a.ev[["session_key", "timestamp", "event", "itemid"]].rename(columns={"itemid": "item"})
    pref = pref[["visitorid", "start_ts", "y", "t0"] + PREFIX13].copy()
    pref["y"] = pref["y"].astype(int)
    assert pref["t0"].notna().all()
    return pref, ev[["session_key", "timestamp", "event", "item"]]


def sequences(pref, ev):
    """Padded event tensors in pref's row order: types (event code + 2, 0 = pad), numeric
    (log gap to previous, log time to t0, item seen earlier, same item as the first add),
    lengths, and the event vocabulary."""
    pos = pd.Series(np.arange(len(pref)), index=pref.index)
    e = ev[ev["session_key"].isin(pos.index)].copy()
    e["t0"] = e["session_key"].map(pref["t0"])
    e = e[e["timestamp"] <= e["t0"]].sort_values(["session_key", "timestamp"], kind="stable")
    g = e.groupby("session_key", sort=False)
    gap = (g["timestamp"].diff().fillna(0).clip(lower=0) / 1000.0).values
    to_t0 = ((e["t0"] - e["timestamp"]) / 1000.0).values
    item_ok = e["item"].notna().values
    seen = e.duplicated(["session_key", "item"]).values & item_ok
    first_item = e[e["event"] == "addtocart"].groupby("session_key")["item"].first()
    same = (e["item"].values == e["session_key"].map(first_item).values) & item_ok
    vocab = sorted(e["event"].astype(str).unique())
    code = pd.Categorical(e["event"].astype(str), categories=vocab).codes.astype(np.int64) + 2
    keep = (g.cumcount(ascending=False) < SEQ_LEN).values
    sidx = e["session_key"].map(pos).values[keep]
    step = pd.Series(sidx).groupby(sidx).cumcount().values
    n = len(pref)
    lengths = np.bincount(sidx, minlength=n)
    assert lengths.min() >= 1, "every session has at least its first add-to-cart"
    types = np.zeros((n, SEQ_LEN), dtype=np.int64)
    num = np.zeros((n, SEQ_LEN, 4), dtype=np.float32)
    types[sidx, step] = code[keep]
    num[sidx, step] = np.column_stack([np.log1p(gap), np.log1p(to_t0), seen, same])[keep]
    return types, num, lengths, vocab


# ============================================================================
# SPLITS
# ============================================================================
def inner_split(pref, tr, kind, seed):
    """Positions (within tr) of inner-train and inner-validation: training part only."""
    if kind == "visitor_grouped":
        return next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
                    .split(tr, groups=pref["visitorid"].values[tr]))
    order = np.argsort(pref["start_ts"].values[tr], kind="mergesort")
    cut = int(len(tr) * 0.8)
    return order[:cut], order[cut:]


# ============================================================================
# M1, M2: tuned gradient boosting
# ============================================================================
def sample_lgb(rng, w):
    return {"num_leaves": int(round(np.exp(rng.uniform(np.log(8), np.log(128))))),
            "learning_rate": float(np.exp(rng.uniform(np.log(0.01), np.log(0.2)))),
            "min_child_samples": int(round(np.exp(rng.uniform(np.log(10), np.log(300))))),
            "feature_fraction": float(rng.uniform(0.5, 1.0)),
            "bagging_fraction": float(rng.uniform(0.5, 1.0)), "bagging_freq": 1,
            "lambda_l2": float(np.exp(rng.uniform(np.log(1e-3), np.log(10)))),
            "scale_pos_weight": float(w if rng.random() < 0.5 else 1.0)}


def sample_xgb(rng, w):
    return {"max_depth": int(rng.integers(2, 11)),
            "learning_rate": float(np.exp(rng.uniform(np.log(0.01), np.log(0.2)))),
            "min_child_weight": float(np.exp(rng.uniform(np.log(1), np.log(100)))),
            "subsample": float(rng.uniform(0.5, 1.0)), "colsample_bytree": float(rng.uniform(0.5, 1.0)),
            "reg_lambda": float(np.exp(rng.uniform(np.log(1e-3), np.log(10)))),
            "gamma": float(rng.uniform(0, 5)),
            "scale_pos_weight": float(w if rng.random() < 0.5 else 1.0)}


def lgb_fit(params, X, y, seed, rounds, valid=None):
    p = dict(params, objective="binary", metric="auc", seed=seed, num_threads=THREADS,
             deterministic=True, force_row_wise=True, verbose=-1)
    dtr = lgb.Dataset(X, y)
    if valid is None:
        return lgb.train(p, dtr, num_boost_round=rounds)
    dva = lgb.Dataset(valid[0], valid[1], reference=dtr)
    return lgb.train(p, dtr, num_boost_round=rounds, valid_sets=[dva],
                     callbacks=[lgb.early_stopping(ES_ROUNDS, verbose=False)])


def tuned(kind, X_tr, y_tr, X_te, inn, val, seed, trials):
    """Random search on the inner split; refit the winner on the whole training part."""
    rng = np.random.default_rng(seed + (0 if kind == "LGBM_tuned" else 1))
    Xi, yi, Xv, yv = X_tr.iloc[inn], y_tr[inn], X_tr.iloc[val], y_tr[val]
    w = (yi == 0).sum() / max((yi == 1).sum(), 1)
    best = (-1.0, None, None)
    for _ in range(trials):
        if kind == "LGBM_tuned":
            params = sample_lgb(rng, w)
            m = lgb_fit(params, Xi, yi, seed, MAX_TREES, valid=(Xv, yv))
            it = max(m.best_iteration, 1)
            score = roc_auc_score(yv, m.predict(Xv, num_iteration=it))
        else:
            params = sample_xgb(rng, w)
            m = XGBClassifier(n_estimators=MAX_TREES, early_stopping_rounds=ES_ROUNDS, eval_metric="auc",
                              tree_method="hist", random_state=seed, n_jobs=THREADS, **params)
            m.fit(Xi, yi, eval_set=[(Xv, yv)], verbose=False)
            it = m.best_iteration + 1
            score = roc_auc_score(yv, m.predict_proba(Xv, iteration_range=(0, it))[:, 1])
        if score > best[0]:
            best = (score, params, it)
    score, params, it = best
    trees = max(int(round(TREE_FACTOR * it)), 1)
    if kind == "LGBM_tuned":
        prob = lgb_fit(params, X_tr, y_tr, seed, trees).predict(X_te)
    else:
        m = XGBClassifier(n_estimators=trees, eval_metric="auc", tree_method="hist",
                          random_state=seed, n_jobs=THREADS, **params).fit(X_tr, y_tr)
        prob = m.predict_proba(X_te)[:, 1]
    return prob, score, params, trees


# ============================================================================
# M3: GRU over the prefix
# ============================================================================
class Net(nn.Module):
    def __init__(self, n_types):
        super().__init__()
        self.emb = nn.Embedding(n_types, EMB, padding_idx=0)
        self.gru = nn.GRU(EMB + 4, HID, batch_first=True)
        self.head = nn.Sequential(nn.Linear(HID + len(PREFIX13), HEAD), nn.ReLU(), nn.Dropout(DROP),
                                  nn.Linear(HEAD, 1))

    def forward(self, t, x, lengths, s):
        z = torch.cat([self.emb(t), x], dim=-1)
        _, h = self.gru(pack_padded_sequence(z, lengths, batch_first=True, enforce_sorted=False))
        return self.head(torch.cat([h[-1], s], dim=-1)).squeeze(-1)


def gru_run(seq, X_tr, y_tr, X_te, tr, te, inn, val, seed, epochs):
    types, num, lengths, vocab = seq
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    # vocabulary from the training part; unseen types share index 1
    known = np.zeros(len(vocab) + 2, dtype=bool)
    known[np.unique(types[tr])] = True
    remap = np.where(known, np.arange(len(vocab) + 2), 1)
    remap[0] = 0
    T = torch.from_numpy(remap[types])
    nmu = num[tr].reshape(-1, 4)[(types[tr] > 0).reshape(-1)].mean(0)
    nsd = num[tr].reshape(-1, 4)[(types[tr] > 0).reshape(-1)].std(0) + 1e-6
    nmu[2:], nsd[2:] = 0.0, 1.0  # the two flags stay 0/1
    N = torch.from_numpy(((num - nmu) / nsd * (types > 0)[..., None]).astype(np.float32))
    L = torch.from_numpy(lengths)
    smu, ssd = X_tr.values.mean(0), X_tr.values.std(0) + 1e-6
    S_tr = torch.from_numpy(((X_tr.values - smu) / ssd).astype(np.float32))
    S_te = torch.from_numpy(((X_te.values - smu) / ssd).astype(np.float32))
    rows_tr, rows_te = torch.from_numpy(tr), torch.from_numpy(te)
    Y = torch.from_numpy(y_tr.astype(np.float32))

    def predict(net, rows, S):
        net.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(rows), 4096):
                r = rows[i:i + 4096]
                out.append(torch.sigmoid(net(T[r], N[r], L[r], S[i:i + 4096])))
        return torch.cat(out).numpy()

    net = Net(len(vocab) + 2)
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    yi = y_tr[inn]
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((yi == 0).sum() / max((yi == 1).sum(), 1),
                                                           dtype=torch.float32))
    inn_t, val_t = torch.from_numpy(inn), torch.from_numpy(val)
    best, best_state, best_ep, bad = -1.0, None, 0, 0
    for ep in range(1, epochs + 1):
        net.train()
        perm = inn_t[torch.randperm(len(inn_t), generator=gen)]
        for i in range(0, len(perm), BATCH):
            b = perm[i:i + BATCH]
            r = rows_tr[b]
            opt.zero_grad()
            loss_fn(net(T[r], N[r], L[r], S_tr[b]), Y[b]).backward()
            opt.step()
        score = roc_auc_score(y_tr[val], predict(net, rows_tr[val_t], S_tr[val_t]))
        if score > best:
            best, best_state, best_ep, bad = score, {k: v.clone() for k, v in net.state_dict().items()}, ep, 0
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    net.load_state_dict(best_state)
    return predict(net, rows_te, S_te), best, {"best_epoch": best_ep}, best_ep


# ============================================================================
# ONE DATASET
# ============================================================================
def paired_boot(y, p_a, p_b, seed=42):
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(N_BOOT):
        i = rng.integers(0, len(y), size=len(y))
        if len(np.unique(y[i])) == 2:
            d.append(roc_auc_score(y[i], p_a[i]) - roc_auc_score(y[i], p_b[i]))
    return np.percentile(d, 2.5), np.percentile(d, 97.5)


def committed(dataset):
    s = pd.read_csv(RES / SUMMARY_FILE[dataset]).query("table == 'first_add_k0'")
    col = "retail_rocket_roc_auc" if dataset == "retail_rocket" else "roc_auc"
    return s.set_index(["split", "model"])[col]


def run(dataset, smoke):
    torch.set_num_threads(THREADS)
    t_start = time.time()
    pref, ev = load(dataset)
    seq = sequences(pref, ev)
    del ev
    gc.collect()
    print(f"{dataset}: {len(pref)} rows, positive {pref['y'].mean():.4f}, event types {seq[3]}, "
          f"median prefix length {int(np.median(seq[2]))} ({time.time() - t_start:.0f} s)", flush=True)
    if smoke:
        pref["y"] = np.random.default_rng(0).permutation(pref["y"].values)
    seeds, splits = ([42], ["visitor_grouped"]) if smoke else (SEEDS, SPLITS)
    trials, epochs = (2, 2) if smoke else (N_TRIALS, MAX_EPOCHS)
    ref = committed(dataset)
    rows, probs42 = [], {}
    for kind in splits:
        for seed in seeds:
            tr, te = split(pref, kind, seed, "first_add_k0")
            tr, te = np.asarray(tr), np.asarray(te)
            X_tr, X_te, y_tr, y_te = prepare(pref, PREFIX13, tr, te)
            inn, val = inner_split(pref, tr, kind, seed)
            jobs = [("XGB_default", None), ("LGBM_tuned", None), ("XGB_tuned", None), ("GRU", None)]
            for name, _ in jobs:
                t = time.time()
                if name == "XGB_default":
                    m = models(seed, y_tr, extra=False)["XGB"].fit(X_tr, y_tr)
                    prob, vscore, params, size = m.predict_proba(X_te)[:, 1], np.nan, {}, 100
                elif name == "GRU":
                    prob, vscore, params, size = gru_run(seq, X_tr, y_tr, X_te, tr, te, inn, val, seed, epochs)
                else:
                    prob, vscore, params, size = tuned(name, X_tr, y_tr, X_te, inn, val, seed, trials)
                row = {"dataset": dataset, "model": name, "split": kind, "seed": seed,
                       "roc_auc": roc_auc_score(y_te, prob), "pr_auc": average_precision_score(y_te, prob),
                       "inner_val_auc": vscore, "trees_or_epochs": size, "params": json.dumps(params),
                       "seconds": round(time.time() - t, 1), "n_train": len(tr), "n_test": len(te),
                       "test_positive_rate": float(y_te.mean())}
                rows.append(row)
                if seed == 42:
                    probs42[(kind, name)] = (y_te, prob)
                print(f"  {kind:15s} s{seed} {name:11s} test {row['roc_auc']:.4f}  inner "
                      f"{vscore:.4f}  size {size}  {row['seconds']:.0f} s", flush=True)
    runs = pd.DataFrame(rows)
    cells = []
    for kind in splits:
        r = runs[runs["split"] == kind]
        means = r.groupby("model")["roc_auc"].agg(["mean", "std"])
        b1 = means.drop("XGB_default")
        best_model = b1["mean"].idxmax()
        y42, p_best = probs42[(kind, best_model)]
        lo, hi = paired_boot(y42, p_best, probs42[(kind, "XGB_default")][1])
        pub = ref.loc[kind]
        cells.append({"dataset": dataset, "split": kind,
                      "xgb_default_mean": means.loc["XGB_default", "mean"],
                      "xgb_committed_mean": pub["XGB"],
                      "check_diff": means.loc["XGB_default", "mean"] - pub["XGB"],
                      **{f"{m}_mean": b1.loc[m, "mean"] for m in b1.index},
                      **{f"{m}_sd": b1.loc[m, "std"] for m in b1.index},
                      "b1_best_model": best_model, "b1_best_mean": b1.loc[best_model, "mean"],
                      "published_best_model": pub.idxmax(), "published_best": pub.max(),
                      "gap_vs_published_best": b1.loc[best_model, "mean"] - pub.max(),
                      "s42_best_minus_default": roc_auc_score(y42, p_best)
                      - roc_auc_score(y42, probs42[(kind, "XGB_default")][1]),
                      "s42_ci_lo": lo, "s42_ci_hi": hi})
    cells = pd.DataFrame(cells)
    print(cells.round(4).T.to_string(), flush=True)
    if smoke:
        print(f"smoke run done ({time.time() - t_start:.0f} s); permuted labels, nothing written")
        return
    bad = cells[cells["check_diff"].abs() > CHECK_TOL]
    runs.round(4).to_csv(RES / f"paper2__b1__{dataset}__runs.csv", index=False)
    cells.round(4).to_csv(RES / f"paper2__b1__{dataset}__cells.csv", index=False)
    if len(bad):
        print("INTEGRITY CHECK FAILED (rules §3): default XGB does not reproduce the committed means:")
        print(bad[["split", "xgb_default_mean", "xgb_committed_mean", "check_diff"]].to_string())
        sys.exit(1)
    print(f"integrity check passed; wrote paper2__b1__{dataset}__*.csv ({time.time() - t_start:.0f} s)")


def summary():
    cells = pd.concat([pd.read_csv(RES / f"paper2__b1__{d}__cells.csv") for d in DATASETS])
    cells.to_csv(RES / "paper2__b1__summary.csv", index=False)
    crossed = cells[cells["gap_vs_published_best"] > 0.05]
    gate = {"rule": "model-limited if B1 best - published best > 0.05 in any of 10 cells (rules section 6)",
            "cells": len(cells), "cells_crossed": len(crossed),
            "max_gap": round(float(cells["gap_vs_published_best"].max()), 4),
            "verdict": "model-limited" if len(crossed) else "data-limited strengthened"}
    (RES / "paper2__b1__gate.json").write_text(json.dumps(gate, indent=2), encoding="utf-8")
    print(cells.round(4).to_string(index=False))
    print(json.dumps(gate, indent=2))


if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else ""
    if arg == "summary":
        summary()
    elif arg in DATASETS:
        run(arg, "--smoke" in sys.argv)
    else:
        sys.exit(__doc__)
