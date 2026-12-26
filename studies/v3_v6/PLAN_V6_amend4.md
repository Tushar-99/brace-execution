# PLAN v6, amendment 4: a read-back failure on a book whose runs already exist (PSX MSFT)

Written 21 Dec 2026 (21:13 IST), after amendments 1-3, before the failing book is rebuilt and before its rebuilt windows
are compared with the ones the runs used.

## What is found

The read-back of amendment 3 (job 191900, ub_readback.py) passed for 92 of the 93 deep books of NQ-HO40, BX, PSX and CHIX
(difference 0 on every row). It failed for PSX MSFT (built on n141, 16:33-16:45; no process of that job was killed): 131 of
2,321,943 rows of the saved file differ from the registered book. Among them, rows 1,392,485-1,392,535 (51 rows, one 4 KB
page of the `dq` array) are stored as zeros; a second read on another node gives the same 131 rows. The PSX runs of the
core and tier A were already made from deep windows built from this file (16:50-16:55).

The deep windows take, per event, the `dqp` levels (gated against the registered windows by G-mirror: exact, so no bad
`dqp` row lies inside a replayed window with a non-zero registered queue) and, per episode, the `dq` row at the episode's
start (`q0d`, not covered by any gate). A bad `dq` row can therefore change a run only if it starts an episode.

## Rule (fixed before the comparison)

1. PSX MSFT is rebuilt on n174 and read back (difference 0 required).
2. The deep windows and the buy mirrors of all three PSX draws are rebuilt from it, to new files.
3. If the rebuilt deep windows (`qd`, `q0d`) and buy mirrors are bitwise identical to the ones the runs used, the inputs of
   every PSX run are unchanged and the runs are kept (the evaluator is deterministic, gate G3). Otherwise every PSX run on a
   draw whose windows differ is deleted and rerun on the rebuilt windows, and only those runs are reported.
4. The same rule applies to any further read-back failure, including the books of IEX-25, IEX-26 and NQ behind the stored
   runs of v4b, v4c, v4d and v5 (read-back job 191901): a rebuilt book whose derived windows differ from the ones used
   invalidates the stored runs on those windows, which are then rerun, and any reported number that changes is corrected
   in RESULTS_V4.md and the paper with a note.
5. The rebuild and every comparison are logged in logs/v6/jobs.txt and reported in the paper's registration appendix.
