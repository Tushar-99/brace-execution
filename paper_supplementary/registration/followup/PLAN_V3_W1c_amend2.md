# PLAN_V3 W1c amendment 2 (3 Dec 2026, 21:19): seeds 3-9 are trained alongside the dev runs (compute only)

Written after the W1c data were built and the timing pilot ran (2 iterations, nothing saved or evaluated), and before
any W1c policy was evaluated anywhere. PLAN_V3_W1c.md and amendment 1 are unchanged except as stated here.

Reason: time. The pilot measured about 2.5-3 minutes per PPO iteration on the 3-minute sets (about 4 minutes on
average with the 6-minute sets), so a 200-iteration run takes about 13 hours. Training seeds 3-9 only after the
selection would add another ~13 hours.

Change: seeds 3-9 of both arms are started now as full 200-iteration runs with snapshots every 25 iterations, the
same code, schedule and snapshot rule as the dev runs. For the selected arm and iteration, the snapshot at that
iteration is exactly the policy a run "stopped at that iteration" produces (stopping does not change the entropy
schedule, the set draws or anything before it). The other arm's seeds 3-9 are discarded and never evaluated.
Selection still uses seeds 0-2 on the validation days only; no seed 3-9 snapshot is evaluated on any day before
out/W1c/selection.json is written.
