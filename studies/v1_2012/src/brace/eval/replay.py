"""E15 real-data consistency check: historical replay with DIRECT impact only (biased by design:
the market never reacts to the agent). Used for fill rates, participation and action plausibility,
never for performance claims (PDF 5C, E15).

Mechanics on the test split of the real event stream (coarse-binned book, AES units):
  * market sell: walks the real bid bins at the decision time (prices p_ref - (i - 1/2) w); the
    real book is NOT depleted for later decisions (direct impact only);
  * limit sell at ask level l: joins behind the real queue; real buy market orders reaching that
    level consume the volume ahead first; real cancellations at that level reduce the volume ahead
    in proportion ahead/queue (assumption 5, in expectation); the order is cancelled at the next
    decision; if the reference price moves above the order it is filled at its price.
"""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from brace.data.lobster import load_events
from brace.sim.env import action_table


class ReplayEnv:
    OBS_DIM = 24

    def __init__(self, cfg, assets, B=512, seed=0, T_sec=360.0, q_frac=0.0015, kappa=6.0, device="cuda"):
        self.cfg, self.B, self.dev = cfg, B, torch.device(device)
        self.N = cfg["execution"]["N"]
        self.K = cfg["data"]["K"]
        self.u_tab, self.p_tab = action_table(cfg["execution"]["u_grid"])
        self.n_actions = len(self.u_tab)
        self.cap = cfg["execution"]["participation_cap"]
        rng = np.random.default_rng(seed)
        self.data = {}
        for a, tk in enumerate(assets):
            ev, meta, _ = load_events(tk)
            sub = ev[ev.split == "test"].reset_index(drop=True)
            self.data[a] = {"t": sub.t.values, "pref": (sub.pref_pre + sub.dpref).values / meta.w,
                            "q": np.stack([sub[f"qp{i}"].values for i in range(2 * self.K)], -1) / meta.aes,
                            "kind": sub.kind.values, "side": sub.side.values, "level": sub.level.values,
                            "su": sub.su.values, "tix": sub.tix.values, "meta": meta}
        self.assets = assets
        self.asset_np = np.arange(B) % len(assets)
        self.T = np.full(B, T_sec)
        self.t_start = np.array([rng.uniform(self.data[a]["t"][0] + 30, self.data[a]["t"][-1] - T_sec - 30) for a in self.asset_np])
        self.q_frac = q_frac
        self.kappa_v = kappa
        self.sim = SimpleNamespace(mst={}, model=SimpleNamespace(), asset=torch.as_tensor(self.asset_np, device=self.dev))

    # policy-facing attributes -----------------------------------------------------------
    def _t(self, x):
        return torch.as_tensor(np.asarray(x, dtype=np.float32), device=self.dev)

    def reset(self):
        B = self.B
        self.k = 0
        self.Q_np = np.array([self.q_frac * self.data[a]["meta"].daily_volume / self.data[a]["meta"].aes for a in self.asset_np])
        self.inv = self.Q_np.copy()
        self.cash = np.zeros(B)
        self.filled = np.zeros(B)
        self.p0 = np.array([self._state(b, self.t_start[b])[1] for b in range(B)])
        self.last = {k: np.zeros(B) for k in ("signed", "vol", "events", "fillfrac", "dpref", "mo")}
        self.lim_posted = np.zeros(B)
        self.lim_filled = np.zeros(B)
        self.mkt_vol = np.zeros(B)
        self.actions = []
        self.tick_bps = np.array([self.data[a]["meta"].tick_bps for a in self.asset_np])
        self.exp_epoch_vol_np = np.array([self.data[a]["meta"].daily_volume / self.data[a]["meta"].aes for a in self.asset_np]) \
            * (self.T / self.N) / 23400.0
        self.sim.ag_inv = self._t(self.inv)
        self.Q = self._t(self.Q_np)
        self.kappa = self._t(np.full(B, self.kappa_v))
        self.nu = torch.zeros(B, device=self.dev)
        self.exp_epoch_vol = self._t(self.exp_epoch_vol_np)
        return self.obs()

    def _idx(self, b, t):
        d = self.data[self.asset_np[b]]
        return max(0, np.searchsorted(d["t"], t, side="right") - 1)

    def _state(self, b, t):
        d = self.data[self.asset_np[b]]
        i = self._idx(b, t)
        return d["q"][i], d["pref"][i]

    def obs(self):
        B, K, N = self.B, self.K, self.N
        O = np.zeros((B, self.OBS_DIM), dtype=np.float32)
        for b in range(B):
            meta = self.data[self.asset_np[b]]["meta"]
            q, pref = self._state(b, self.t_start[b] + self.k * self.T[b] / N)
            b1, a1 = q[0], q[K]
            ev = max(self.exp_epoch_vol_np[b], 1e-3)
            sig = max(meta.sigma_d * math.sqrt(self.T[b] / N / 23400.0) * 1e4 / meta.tick_bps, 0.05)
            cost_hs = (self.filled[b] * self.p0[b] - self.cash[b]) / self.Q_np[b] / 0.5
            exp_events = meta.events_per_sec * self.T[b] / N
            O[b, :18] = [(N - self.k) / N, self.inv[b] / self.Q_np[b], (b1 - a1) / max(b1 + a1, 1.0),
                         (pref - self.p0[b]) / (sig * math.sqrt(N)), self.last["signed"][b] / ev, self.last["vol"][b] / ev,
                         self.last["events"][b] / max(exp_events, 1.0), self.last["fillfrac"][b], self.last["dpref"][b] / sig,
                         cost_hs / 10, self.kappa_v / 10, 0.0, float(meta.large_tick), math.log(meta.tick_bps) / 2,
                         np.clip(math.log(self.Q_np[b] / (ev * N)), -5, 5) / 3, float(b1 <= 0 or a1 <= 0),
                         self.last["mo"][b] / max(exp_events, 1.0) * 10, 0.0]
            O[b, 18:] = np.log1p(np.clip(q, 0, None)) / 4.0
        return torch.as_tensor(O, device=self.dev)

    def privileged(self):
        return torch.zeros(self.B, 16 + 2 * self.K + self.K + 1 + 2, device=self.dev)

    def step(self, action):
        a = action.cpu().numpy() if isinstance(action, torch.Tensor) else action
        u, plc = self.u_tab.numpy()[a], self.p_tab.numpy()[a]
        self.actions.append(a)
        K, N = self.K, self.N
        last = self.k == N - 1
        for b in range(self.B):
            d = self.data[self.asset_np[b]]
            t0 = self.t_start[b] + self.k * self.T[b] / N
            t1 = t0 + self.T[b] / N
            i0, i1 = self._idx(b, t0), self._idx(b, t1)
            q, pref = d["q"][i0], d["pref"][i0]
            child = min(u[b] * self.Q_np[b] / N, self.inv[b], self.cap * self.exp_epoch_vol_np[b] * (2 if last else 1))
            got = 0.0
            if child > 0 and plc[b] == 0:
                rem = child
                for i in range(K):
                    c = min(rem, q[i])
                    self.cash[b] += c * (pref - (i + 0.5))
                    rem -= c
                    got += c
                if rem > 0:
                    self.cash[b] += rem * (pref - (K + 0.5))
                    got += rem
            elif child > 0:
                lvl = int(plc[b])
                price = pref + lvl - 0.5
                ahead = q[K + lvl - 1]
                self.lim_posted[b] += child
                sl = slice(i0 + 1, i1 + 1)
                kinds, sides, levels, su, pr = d["kind"][sl], d["side"][sl], d["level"][sl], d["su"][sl], d["pref"][sl]
                qq = d["q"][sl]
                rem = child
                for j in range(len(kinds)):
                    if rem <= 1e-9:
                        break
                    cur_lvl = price - pr[j] + 0.5               # level of the order in the current frame
                    if cur_lvl < 1:                              # price moved through the order
                        got += rem
                        self.cash[b] += rem * price
                        rem = 0.0
                        break
                    if kinds[j] == "M" and sides[j] == "ask" and cur_lvl <= 1.0:
                        v = su[j]
                        f = min(max(v - ahead, 0.0), rem)
                        ahead = max(ahead - v, 0.0)
                        got += f
                        self.cash[b] += f * price
                        rem -= f
                    elif kinds[j] == "C" and sides[j] == "ask" and abs(levels[j] - cur_lvl) < 0.5:
                        qt = max(qq[j][K + min(int(round(cur_lvl)), K) - 1], 1e-6)
                        ahead = max(ahead - su[j] * min(ahead / (qt + child), 1.0), 0.0)
                self.lim_filled[b] += child - rem
            self.inv[b] -= got
            self.filled[b] += got
            sl = slice(i0 + 1, i1 + 1)
            m = d["kind"][sl] == "M"
            sgn = np.where(d["side"][sl] == "ask", 1.0, -1.0)
            self.last["signed"][b] = float((sgn * d["su"][sl] * m).sum())
            self.last["vol"][b] = float((d["su"][sl] * m).sum())
            self.mkt_vol[b] += self.last["vol"][b]
            self.last["events"][b] = float((d["tix"][sl] >= 0).sum())
            self.last["mo"][b] = float(m.sum())
            self.last["fillfrac"][b] = got / child if child > 0 else 0.0
            self.last["dpref"][b] = d["pref"][i1] - pref
            if last and self.inv[b] > 1e-9:                       # clean-up market order
                q1, p1 = d["q"][i1], d["pref"][i1]
                rem = self.inv[b]
                for i in range(K):
                    c = min(rem, q1[i])
                    self.cash[b] += c * (p1 - (i + 0.5))
                    rem -= c
                self.cash[b] += rem * (p1 - (K + 0.5))
                self.filled[b] += self.inv[b]
                self.inv[b] = 0.0
        self.sim.ag_inv = self._t(self.inv)
        self.k += 1
        return self.obs(), None, self.k >= N, {}

    def summary(self):
        is_ticks = (self.filled * self.p0 - self.cash) / self.Q_np
        A = np.stack(self.actions, 1)
        return pd.DataFrame({"asset": [self.assets[a] for a in self.asset_np], "is_bps": is_ticks * self.tick_bps,
                             "limit_fill_rate": np.where(self.lim_posted > 0, self.lim_filled / np.maximum(self.lim_posted, 1e-9), np.nan),
                             "participation": self.Q_np / np.maximum(self.mkt_vol + self.Q_np, 1e-9),
                             "share_wait": (A == 0).mean(1), "share_mo": ((A > 0) & ((A - 1) % 4 == 0)).mean(1),
                             "share_limit": ((A > 0) & ((A - 1) % 4 > 0)).mean(1), "share_deep": ((A > 0) & ((A - 1) % 4 >= 2)).mean(1)})


def e15(cfg, rids: list, B: int = 256):
    from brace.exp.common import load_policy
    from brace.exp.methods import policy_path
    from brace.utils.common import RESULTS, run_record
    rows = []
    for rid in rids:
        if not policy_path(rid).exists():
            continue
        env = ReplayEnv(cfg, cfg["data"]["train_assets"], B=B, seed=15)
        pol = load_policy(policy_path(rid))
        obs = env.reset()
        pol.reset(env)
        for _ in range(env.N):
            obs, _, _, _ = env.step(pol.act(env, obs))
        df = env.summary()
        df["run_id"] = rid
        rows.append(df)
    D = pd.concat(rows)
    D.to_csv(RESULTS / "e15_replay_episodes.csv", index=False)
    S = D.groupby("run_id").agg(is_bps=("is_bps", "mean"), limit_fill_rate=("limit_fill_rate", "mean"),
                                participation=("participation", "mean"), share_wait=("share_wait", "mean"),
                                share_mo=("share_mo", "mean"), share_limit=("share_limit", "mean"),
                                share_deep=("share_deep", "mean")).reset_index()
    S["plausible"] = (S.participation < cfg["execution"]["participation_cap"]) & (S.limit_fill_rate.fillna(0) <= 1.0)
    S.to_csv(RESULTS / "metrics" / "e15_replay.csv", index=False)
    run_record("calls", "e15", cfg, "done", {})
    return S
