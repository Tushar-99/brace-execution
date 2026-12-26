# PLAN W2, amendment 1: literature-motivated variants, strong classical baselines, both sides

Written 2026-11-29, after a literature survey, while the stage-1 jobs of PLAN_W2.md (sha b6024ce9) were running and
before any stage-1 result was read. One smoke-test run on one development set was seen: trig:ppo_snes@qr_s0:4 on
rp_test, mean only. Hashed in `PLAN_W2_amend1.sha256` before any stage-1 output is read. Everything in PLAN_W2.md
stays, except where this file adds to it.

## Added learned candidates (eligible for selection; no retraining; `scripts/w2_eval.py`)

Each is a small change to how a stored BRACE policy is used. Each has a classical counterpart from the same literature,
added as a strong baseline below.

| Name | Rule | Motivation |
|---|---|---|
| `trigaim:ppo_snes@qr:<theta>`, theta in {2, 4, 6} | TWAP until the price has moved *in favour* of the order by >= theta hs, then BRACE + SNES (latched) | aggressive-in-the-money (Almgren & Lorenz 2007; Lorenz & Almgren 2011; Kissell & Malamut) |
| `imbg:ppo_snes@qr:<tau>`, tau in {0.2, 0.5} | at each decision, BRACE + SNES's action if the top-of-book imbalance signals pressure against the order (imb < -tau for a seller), else TWAP's | queue imbalance and micro-price as short-term predictors (Gould & Bonart 2015; Stoikov 2018; Cartea, Donnelly & Jaimungal 2018; Bellani et al. 2018) |
| `lim:<rid>:1.5`, rid in {ppo_snes@qr, stack@qr} | the BRACE policy's action with its child size capped at 1.5 TWAP slices (same placement) | speed limiter (Bulthuis, Concha, Leung & Ward 2017) |
| kappa-relaxed `run:<rid>` at kappa = k_hi (22.31, the top of the training range), rid in {ppo_snes@qr, stack@qr} | the BRACE policy with its own CVaR-budget input at the least tail-averse trained value | risk-sensitivity parameter of CVaR execution (Min, Moallemi & Maglaras 2022) |

Seeds are 0-4 for every added candidate. The stage-1 candidates therefore number 6 + 3 + 2 + 2 + 2 = 15, and the
selection rule of PLAN_W2.md applies unchanged to all 15.

## Added strong classical baselines (not eligible; evaluated on development data and on U25)

- `trigacaim:<kT>:<theta>`: TWAP until a favourable move of theta, then AC(kT) on the remaining horizon. This is an
  adaptive (AIM) Almgren-Chriss strategy; kT in {3, 6}, theta in {2, 4, 6}.
- `imbtw:<tau>`: TWAP whose child is scaled by 1.5 when the imbalance signals pressure against the order
  (imb < -tau) and by 0.5 when it signals pressure in favour (imb > tau), market orders. This is an imbalance-tilted
  schedule (Cartea, Donnelly & Jaimungal 2018; Gould & Bonart 2015); tau in {0.2, 0.5}.
- On U25, in addition to PLAN_W2.md's list:
  - the continuous-order AC grid (`acc:*`, 12 urgencies);
  - the two families above;
  - the classical stop-loss controls `trigac:*`.

## Both sides

The U25 tests T1-T3 are run on the sell windows `rp_u25` and on their price mirror `rp_u25_buy` (buying; built with
`x1_mirror.py`, as in X1). Holm is taken across the 6 tests (T1-T3 x 2 sides).

Secondary, without correction, on both sides:
- V* minus each strong baseline (TWAP, VWAP, POV, KL-robust AC, calibrated AC, the best AC grid point at V*'s tail,
  the best continuous-order AC point at V*'s tail, the best `trigac`, the best `trigacaim`, the best `imbtw`), in mean
  and in CVaR95;
- frontier regret of V* against the continuous-order AC grid.

"Best" baseline means the baseline with the lowest mean among those whose CVaR95 is at most V*'s. This is reported
for every baseline family, chosen on U25 itself, which favours the baselines.

## Unchanged

The stage-1 data, metrics and selection rule, the U25 day set, window seed 2971, the statistics, and the reading rule.
