"""Load a fitted heteroscedastic residual ensemble (HRE) and predict with it.

The bundle is written by hre_experiment.py (cfg key "save_bundle"). Predictions reproduce the
training-time pipeline exactly: median imputation, standardisation, ridge centre, three residual
networks, ensemble moments and the 2022 multiplicative calibration.

HRE.predict returns three arrays of shape (n, 6):
  centre   ensemble mean in original units
  var_full calibrated predictive variance, (mean member variance + variance of member means) * s_cal
  var_epi  between-seed variance of the member means, uncalibrated (the epistemic part)

HRE.from_project_features maps the project's 67 history features (names such as ndvi_t_lag3) to
the HRE's 69 inputs, adding the two forcing-anomaly z-scores for the month of the current state.
Self-test: python -I hre_model.py <bundle.pt> <trans.parquet>
"""
import math
import sys

import numpy as np
import torch


class Net(torch.nn.Module):
    def __init__(self, d, h, k, hetero=True):
        super().__init__()
        self.trunk = torch.nn.Sequential(torch.nn.Linear(d, h), torch.nn.ReLU(), torch.nn.Linear(h, h), torch.nn.ReLU())
        self.mean = torch.nn.Linear(h, k)
        self.logvar = torch.nn.Linear(h, k) if hetero else None

    def forward(self, x):
        z = self.trunk(x)
        lv = self.logvar(z).clamp(-10, 6) if self.logvar is not None else None
        return self.mean(z), lv


def project_to_hre_name(name):
    """ndvi_t -> ndvi, ndvi_t_lag3 -> ndvi_lag3, vv_asc_log10_t_lag1 -> vv_asc_log10_lag1."""
    if name.endswith("_t"):
        return name[:-2]
    return name.replace("_t_lag", "_lag")


class HRE:
    def __init__(self, path, device="cpu", batch=65536):
        b = torch.load(path, map_location="cpu", weights_only=False)
        self.feats = list(b["feats"])
        self.targets = list(b["targets"])
        self.med = np.asarray(b["med"], float)
        self.xm = np.asarray(b["xm"], float)
        self.xs = np.asarray(b["xs"], float)
        self.W = np.asarray(b["W"], float)
        self.scale = np.asarray(b["scale"], float)
        self.s_cal = np.asarray(b["s_cal"], float)
        self.resid_corr = np.asarray(b["resid_corr_2022"], float)
        self.clim = {k: {int(m): tuple(v) for m, v in d.items()} for k, d in b["forcing_climatology_2018_2021"].items()}
        self.device = torch.device(device)
        self.batch = int(batch)
        self.nets = []
        for sd in b["state_dicts"]:
            net = Net(len(self.feats), int(b["h"]), len(self.targets), True)
            net.load_state_dict(sd)
            self.nets.append(net.to(self.device).eval())
        self.n_params = sum(p.numel() for n in self.nets for p in n.parameters()) + self.W.size

    def from_project_features(self, Xfull, project_names, month_t):
        """Return the 69 HRE inputs from the project's feature matrix. month_t is a scalar or array of months (1-12)."""
        pos = {project_to_hre_name(n): i for i, n in enumerate(project_names)}
        n = len(Xfull)
        X = np.empty((n, len(self.feats)), float)
        month_t = np.broadcast_to(np.asarray(month_t, int), (n,))
        rain = np.log1p(np.clip(Xfull[:, pos["rainfall_mm"]], 0, None))
        temp = Xfull[:, pos["temperature_c"]]
        for j, f in enumerate(self.feats):
            if f == "rain_z":
                mu = np.array([self.clim["rain_log"][int(m)][0] for m in range(1, 13)])[month_t - 1]
                sd = np.array([self.clim["rain_log"][int(m)][1] for m in range(1, 13)])[month_t - 1]
                X[:, j] = (rain - mu) / sd
            elif f == "temp_z":
                mu = np.array([self.clim["temperature_c"][int(m)][0] for m in range(1, 13)])[month_t - 1]
                sd = np.array([self.clim["temperature_c"][int(m)][1] for m in range(1, 13)])[month_t - 1]
                X[:, j] = (temp - mu) / sd
            else:
                X[:, j] = Xfull[:, pos[f]]
        return X

    @torch.no_grad()
    def predict(self, X):
        X = np.where(np.isnan(X), self.med, np.asarray(X, float))
        Xz = (X - self.xm) / self.xs
        base = np.c_[Xz, np.ones(len(Xz))] @ self.W
        mus, vs = [], []
        for net in self.nets:
            m_parts, v_parts = [], []
            for i in range(0, len(Xz), self.batch):
                t = torch.tensor(Xz[i:i + self.batch], dtype=torch.float32, device=self.device)
                mu, lv = net(t)
                m_parts.append(mu.cpu().numpy())
                v_parts.append(lv.exp().cpu().numpy())
            mus.append(np.concatenate(m_parts)); vs.append(np.concatenate(v_parts))
        mus = np.stack(mus)
        centre = base + self.scale * mus.mean(0)
        var_epi = (self.scale ** 2) * mus.var(0)
        var_ale = (self.scale ** 2) * np.stack(vs).mean(0)
        return centre, (var_ale + var_epi) * self.s_cal, var_epi


def _selftest(bundle, trans):
    import pandas as pd
    S = ["ndvi", "ndwi", "vv_asc_linear", "vh_asc_linear", "vv_desc_linear", "vh_desc_linear"]
    d = pd.read_parquet(trans)
    m = HRE(bundle)
    d = d[d.year_t1 == 2023]
    X = d[m.feats].to_numpy(float)
    Y = d[[f"{s}_t1" for s in S]].to_numpy(float)
    c, v, ve = m.predict(X)
    nrmse = np.sqrt(((Y - c) ** 2).mean(0)) / m.scale
    cov = (np.abs(Y - c) <= 1.959964 * np.sqrt(v)).mean(0)
    print("2023 macro NRMSE", round(float(nrmse.mean()), 4), "coverage", round(float(cov.mean()), 4), "params", m.n_params)
    # the z-score rebuild from raw forcing must match the stored inputs
    proj = [f"{s}_t" for s in S] + ["rainfall_mm_t", "temperature_c_t"] + [f for f in m.feats if f not in S + ["rainfall_mm", "temperature_c", "rain_z", "temp_z"]]
    Xp = d[[project_to_hre_name(n) if project_to_hre_name(n) in d.columns else n for n in proj]].to_numpy(float)
    X2 = m.from_project_features(Xp, proj, d.date.dt.month.to_numpy())
    print("max |rebuilt - stored| inputs", float(np.nanmax(np.abs(X2 - X))))


if __name__ == "__main__":
    _selftest(*sys.argv[1:3])
