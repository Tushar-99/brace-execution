# PLAN v4d, amendment 2

Written 21 Dec 2026 (07:23 IST), after the code check and before any v4d main run started (all 145 evaluation
shards were held by the code check). PLAN_V4d_stress.md and amendment 1 are otherwise unchanged.

## What the code check found

On rp_u25 (TWAP, overlay seed 3 and its clone), setting a14 reproduces the stored v4c runs exactly (cost and path
differences 0). Under flat, thin and thick the costs are ordered as they must be (flat <= thick <= a14 <= thin per order,
up to 4e-5 hs), but TWAP's inventory path differs from the stored one by up to 2.97e-6 of the order (thin 1.18e-6).
This is float32 rounding: the executed volume of a market order is a sum over the price ladder (filled + overflow), and a
different ladder rounds differently. A changed decision moves a path by at least one child order, i.e. by percent of the
order, not by 1e-6. The tolerance of amendment 1 (1e-6) was set below that rounding.

## Change

- G-path for TWAP and the 14 AC schedules: max absolute path difference <= 1e-4 of the order (33 x the rounding seen,
  and 100 x below one changed decision).
- For the overlays and clones an order counts as having a changed path if its path differs by more than 1e-3 of the
  order at some step (the threshold the paper already uses for changed orders).
- Nothing else changes.
