# PLAN_V3 W1c amendment 1 (3 Dec 2026, 17:00): the training days are processed as two consecutive halves

Written before any W1c event, deep or window data were built and before any training or evaluation (only the day
list, w1c_days.json, existed or was being written). PLAN_V3_W1c.md is unchanged except as stated here.

Reason: memory. The study's event builder (brace.data.itch.process_asset) holds every day of one stock in memory; for
the 107 fresh days it peaked at about 215 GB (INTC, NVDA), and the constants-table step at 224 GB. The 99 training
days would need about 200-235 GB, and no node with that much free memory can be allocated now (the 500 GB nodes are
fully allocated; the 256 GB nodes are reserved for another job).

Change:
- The training days are processed as two markets of consecutive days: iexw1ca (the first ceil(n / 2) training days)
  and iexw1cb (the rest), both split "train". The validation days are market iexw1cv, split "val". Same pipeline,
  same rules; the day lists are unchanged.
- Each market has its own constants table (the constants of its own period, as every registered set of the study
  uses its own period's constants). Training chunks dv_tr0 and dv_tr1 are drawn from iexw1ca, dv_tr2 and dv_tr3
  from iexw1cb, so the pool still covers every training day, half of it from each half of the period.
- Window draws: a set's window generator uses its set seed + 77, as cached_windows does for every registered set
  (dv_val: 3917; training chunks: 41000-41003).

Nothing else changes: arms, iterations, selection, tests, seeds and readings are as in PLAN_V3_W1c.md.
