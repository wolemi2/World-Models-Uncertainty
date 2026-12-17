"""Heteroscedastic residual ensemble (HRE) against persistence, ridge, an MLP ensemble and the project's GP.

One compact network predicts all six targets. A ridge baseline gives the centre; a shared trunk
predicts a residual mean and a residual log-variance for every target; three seeds form an ensemble;
a multiplicative factor per target is calibrated on 2022, exactly as for the project's GP.
Training years 2019 to 2021, validation and calibration 2022, evaluation 2023, stress years 2024-2025.
Runs on CPU, CUDA or Apple MPS. Usage: python -I hre_experiment.py <trans.parquet> <gp_q4_metrics.csv> <outdir> [device]
"""
import json, resource, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

S = ["ndvi", "ndwi", "vv_asc_linear", "vh_asc_linear", "vv_desc_linear", "vh_desc_linear"]
SEEDS = (0, 1, 2)
ALPHAS = (0.1, 1, 10, 100, 1e3, 3e3, 1e4, 3e4)


def ridge_fit(X, y, alpha):
    Xa = np.c_[X, np.ones(len(X))]
    A = Xa.T @ Xa + alpha * np.diag(np.r_[np.ones(X.shape[1]), 0.0])
    return np.linalg.solve(A, Xa.T @ y)


def ridge_pred(X, w):
    return np.c_[X, np.ones(len(X))] @ w


class Net(torch.nn.Module):
    def __init__(self, d, h, k, hetero):
        super().__init__()
        self.trunk = torch.nn.Sequential(torch.nn.Linear(d, h), torch.nn.ReLU(), torch.nn.Linear(h, h), torch.nn.ReLU())
        self.mean = torch.nn.Linear(h, k)
        self.logvar = torch.nn.Linear(h, k) if hetero else None

    def forward(self, x):
        z = self.trunk(x)
        lv = self.logvar(z).clamp(-10, 6) if self.logvar is not None else None
        return self.mean(z), lv


def train(net, Xtr, ytr, Xva, yva, hetero, seed, dev, beta=0.5, epochs=80, patience=10, lr=1e-3, wd=1e-5):
    torch.manual_seed(seed)
    opt = torch.optim.Adam([p for p in net.parameters() if p.requires_grad], lr=lr, weight_decay=wd)
    Xtr, ytr = torch.tensor(Xtr, dtype=torch.float32, device=dev), torch.tensor(ytr, dtype=torch.float32, device=dev)
    Xva, yva = torch.tensor(Xva, dtype=torch.float32, device=dev), torch.tensor(yva, dtype=torch.float32, device=dev)

    def loss_fn(mu, lv, y, weighted=True):
        if not hetero:
            return ((mu - y) ** 2).mean()
        var = lv.exp()
        nll = 0.5 * (lv + (y - mu) ** 2 / var)
        return (nll * var.detach() ** beta).mean() if weighted else nll.mean()  # beta-NLL (Seitzer et al., 2022)

    best, state, wait = np.inf, None, 0
    g = torch.Generator(device="cpu").manual_seed(seed)
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(Xtr), generator=g)
        for i in range(0, len(Xtr), 1024):
            idx = perm[i:i + 1024].to(dev)
            mu, lv = net(Xtr[idx])
            loss = loss_fn(mu, lv, ytr[idx])
            opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            mu, lv = net(Xva)
            v = float(loss_fn(mu, lv, yva, weighted=False))  # early stopping on the plain validation NLL
        if v < best - 1e-5:
            best, wait = v, 0
            state = {k: t.detach().clone() for k, t in net.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    net.load_state_dict(state)
    return ep + 1


def gauss_nll(y, mu, var):
    return 0.5 * (np.log(2 * np.pi * var) + (y - mu) ** 2 / var)


def metrics(y, mu, var, scale):
    out = {}
    e = y - mu
    sd = np.sqrt(var) if var is not None else None
    for j, s in enumerate(S):
        r = {"nrmse": float(np.sqrt(np.mean(e[:, j] ** 2)) / scale[j])}
        if sd is not None:
            r.update(nll=float(gauss_nll(y[:, j], mu[:, j], var[:, j]).mean()),
                     cov95=float(np.mean(np.abs(e[:, j]) <= 1.959964 * sd[:, j])),
                     mean_sd=float(sd[:, j].mean()),
                     sd_cv=float(sd[:, j].std() / sd[:, j].mean()),
                     spearman=float(spearmanr(sd[:, j], np.abs(e[:, j])).statistic))
        out[s] = r
    keys = out[S[0]].keys()
    out["__macro__"] = {k: float(np.mean([out[s][k] for s in S])) for k in keys}
    return out


def main(trans, gpcsv, outdir, device="cpu", cfg_json="{}"):
    cfg = {"h": 64, "lr": 1e-3, "beta": 0.5, "wd": 1e-5, **json.loads(cfg_json)}
    dev = torch.device(device)
    torch.set_num_threads(4)
    outdir = Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
    d = pd.read_parquet(trans)
    feats = pd.read_csv(trans.replace(".parquet", "_features.csv"), header=None)[0].tolist()
    T = [f"{s}_t1" for s in S]
    # regimes exactly as in the project's Q4 analysis (pre-2023 climatology over the same rows)
    d["rain_tr"] = np.log1p(d.rainfall_mm.clip(lower=0)); mt = d.date.dt.month
    b = d.year_t1 <= 2022
    for v, z in (("rain_tr", "rz"), ("temperature_c", "tz")):
        st = d[b].groupby(d[b].date.dt.month)[v].agg(["mean", "std"])
        d[z] = (d[v] - mt.map(st["mean"])) / mt.map(st["std"])
    later = d.year_t1 >= 2023
    sets = {f"year_{y}": d.year_t1 == y for y in (2022, 2023, 2024, 2025)}
    sets.update(later_warm=later & (d.tz >= 1), later_cool=later & (d.tz <= -1), later_wet=later & (d.rz >= 1),
                later_dry=later & (d.rz <= -1), later_moderate=later & (d.tz.abs() < 0.5) & (d.rz.abs() < 0.5))
    tr, va = d.year_t1.between(2019, 2021), d.year_t1 == 2022
    X = d[feats].to_numpy(float); Y = d[T].to_numpy(float); P = d[S].to_numpy(float)
    med = np.nanmedian(X[tr], axis=0); X = np.where(np.isnan(X), med, X)
    xm, xs = X[tr].mean(0), X[tr].std(0) + 1e-9; Xz = (X - xm) / xs
    scale = Y[tr].std(0)  # fixed NRMSE scale, training targets
    report = {"rows": {k: int(v.sum()) for k, v in sets.items()}, "train_rows": int(tr.sum()), "device": str(dev)}

    # ridge per target, alpha on 2022 NRMSE
    W, alphas = np.zeros((X.shape[1] + 1, 6)), []
    for j in range(6):
        best = min(ALPHAS, key=lambda a: np.mean((ridge_pred(Xz[va], ridge_fit(Xz[tr], Y[tr, j], a)) - Y[va, j]) ** 2))
        W[:, j] = ridge_fit(Xz[tr], Y[tr, j], best); alphas.append(best)
    base = ridge_pred(Xz, W)
    report["ridge_alphas"] = alphas
    Rz = (Y - base) / scale  # standardised residual targets

    preds = {"persistence": (P, None), "ridge": (base, None)}
    cost = {}
    models = (("mlp_ensemble", False, 128, False), ("hre", True, cfg["h"], True))
    if cfg.get("hre_only"):
        models = models[1:]
    for name, hetero, h, resid in models:
        mus, vs, eps, sds = [], [], [], []
        target = Rz if resid else (Y - Y[tr].mean(0)) / scale
        for seed in SEEDS:
            torch.manual_seed(seed)
            net = Net(Xz.shape[1], h, 6, hetero).to(dev)
            t0 = time.perf_counter()
            kw = dict(beta=cfg["beta"], lr=cfg["lr"], wd=cfg["wd"]) if hetero else {}
            if hetero and cfg.get("two_stage"):
                # stage 1: fit the residual mean by least squares; stage 2: freeze it and fit the log-variance head by NLL
                lv_head = net.logvar; net.logvar = None
                e1 = train(net, Xz[tr], target[tr], Xz[va], target[va], False, seed, dev, lr=cfg["lr"], wd=cfg["wd"])
                net.logvar = lv_head
                for name_, p_ in net.named_parameters():
                    p_.requires_grad = name_.startswith("logvar")
                e2 = train(net, Xz[tr], target[tr], Xz[va], target[va], True, seed, dev, beta=0.0, lr=cfg["lr"], wd=0.0)
                for p_ in net.parameters():
                    p_.requires_grad = True
                eps.append([e1, e2])
            else:
                eps.append(train(net, Xz[tr], target[tr], Xz[va], target[va], hetero, seed, dev, **kw))
            cost.setdefault(name, {})["train_seconds_per_seed"] = cost.get(name, {}).get("train_seconds_per_seed", 0) + (time.perf_counter() - t0) / len(SEEDS)
            with torch.no_grad():
                mu, lv = net(torch.tensor(Xz, dtype=torch.float32, device=dev))
            mus.append(mu.cpu().numpy()); vs.append(lv.exp().cpu().numpy() if lv is not None else None)
            sds.append({k_: v_.detach().cpu().clone() for k_, v_ in net.state_dict().items()})
            n_par = sum(p.numel() for p in net.parameters())
        mus = np.stack(mus)
        centre = (base if resid else Y[tr].mean(0)) + scale * mus.mean(0)
        epi = (scale ** 2) * mus.var(0)
        if hetero:
            ale = (scale ** 2) * np.stack(vs).mean(0)
        else:  # homoscedastic: constant residual variance from training residuals
            ale = np.broadcast_to(np.mean((Y[tr] - centre[tr]) ** 2, 0), centre.shape).copy()
        var = ale + epi
        s_cal = np.mean((Y[va] - centre[va]) ** 2 / var[va], 0)  # Lemma: optimal multiplicative calibration
        preds[name] = (centre, var * s_cal)
        if hetero and cfg.get("save_bundle"):
            # everything needed to reuse the fitted HRE inside the planner and in recursive forecasts
            r = (Y[va] - centre[va]) / np.sqrt(var[va] * s_cal)
            clim = {}
            for v_, z_ in (("rain_log", "rain_z"), ("temperature_c", "temp_z")):
                x_ = np.log1p(d.rainfall_mm.clip(lower=0)) if v_ == "rain_log" else d.temperature_c
                rows_ = {}
                for m_, g_ in d.assign(_x=x_).groupby(d.date.dt.month):
                    sl_, ic_ = np.polyfit(g_["_x"].to_numpy(float), g_[z_].to_numpy(float), 1)  # z = (x - mu) / sd exactly
                    rows_[int(m_)] = (float(-ic_ / sl_), float(1.0 / sl_))
                clim[v_] = rows_
            torch.save({"feats": feats, "targets": S, "med": med, "xm": xm, "xs": xs, "W": W, "scale": scale,
                        "h": int(h), "state_dicts": sds, "s_cal": s_cal, "resid_corr_2022": np.corrcoef(r.T),
                        "forcing_climatology_2018_2021": clim, "cfg": cfg, "seeds": list(SEEDS)}, cfg["save_bundle"])
        cost[name].update(params_per_member=int(n_par), members=len(SEEDS), params_total=int(n_par * len(SEEDS) + (W.size if resid else 0)),
                          epochs=eps, calibration_factors=s_cal.round(3).tolist())
        # latency on one planning step (343 x 512 inputs), all six targets, whole ensemble
        xb = torch.randn(343 * 512, Xz.shape[1], device=dev)
        nets = []
        for seed in SEEDS:
            torch.manual_seed(seed); nets.append(Net(Xz.shape[1], h, 6, hetero).to(dev).eval())
        rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        ts = []
        for _ in range(3):
            t0 = time.perf_counter()
            with torch.no_grad():
                for i in range(0, len(xb), 16384):
                    for n_ in nets:
                        n_(xb[i:i + 16384])
            if dev.type == "mps": torch.mps.synchronize()
            ts.append(time.perf_counter() - t0)
        cost[name]["latency_step_all_targets_s"] = sorted(ts)[1]

    np.savez_compressed(outdir / "preds.npz", Y=Y, scale=scale, cell=d.cell_id.astype(str).to_numpy(),
        **{f"mask_{k}": v.to_numpy() for k, v in sets.items()},
        **{f"mu_{k}": v[0] for k, v in preds.items()}, **{f"var_{k}": v[1] for k, v in preds.items() if v[1] is not None})
    rows = []
    for mname, (mu, var) in preds.items():
        for sname, mask in sets.items():
            m = mask.to_numpy()
            res = metrics(Y[m], mu[m], None if var is None else var[m], scale)
            for tgt, r in res.items():
                rows.append({"model": mname, "set": sname, "target": tgt, **r})
    gp = pd.read_csv(gpcsv)
    for _, r in gp.iterrows():
        rows.append({"model": "project_gp", "set": r.regime, "target": r.target, "nrmse": r.nrmse, "nll": r.gaussian_nll,
                     "cov95": r.coverage95, "mean_sd": r.mean_total_predictive_sd})
    out = pd.DataFrame(rows)
    out.to_csv(outdir / "hre_metrics.csv", index=False)
    report["cost"] = cost
    report["hre_config"] = cfg
    (outdir / "hre_report.json").write_text(json.dumps(report, indent=1))
    piv = out[out.target == "__macro__"].pivot_table(index="set", columns="model", values=["nrmse", "cov95", "nll", "mean_sd"])
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(piv.round(4))
        nd = out[(out.target == "ndvi") & out.set.str.startswith("year")].pivot_table(index="set", columns="model", values=["nrmse", "cov95", "mean_sd"])
        print(nd.round(4))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
