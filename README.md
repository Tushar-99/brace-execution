# BRACE: learned order execution, robustness as urgency, and UrgencyBench

Code, analysis scripts, analysis plans and result summaries of the BRACE research project (10 Nov – 25 Dec 2026).
**Start with [`docs/RESEARCH_HANDOVER.md`](docs/RESEARCH_HANDOVER.md)**: it describes the problem, data, every approach
tried (including failures), all results, limitations, proposed next steps and how to reproduce each number.

Market data, fitted simulators, policy checkpoints, episode files and run logs are **not** in this repository. They
come from licensed or rate-limited public sources and are tens to hundreds of gigabytes; Section 2 and Section 10 of
the handover describe them, where they live on the IIT Mandi cluster, and the scripts that rebuild them.

## Layout

| Path | Contents |
|---|---|
| `src/brace/` | the BRACE library (v2 code, extended in v3–v6): simulators (`sim/`), calibration (`calib/`), feed readers (`data/`), policies, PPO, CVaR dual, evolution strategies and SNES (`policy/`), the constrained adversary (`adv/`), schedules (`baselines/`), replay of recorded flow (`replay/`, `eval/`), ten-level deep books and overlays (`v3/`), statistics (`stats/`) |
| `scripts/` | v2 experiment drivers; `scripts/v3/` the follow-up programme (real ten-level book, W1c, overlays V18–V20, R/S/P stress tests, Nasdaq N1–N3) and **UrgencyBench** (`ub_*.py`) |
| `configs/` | `base.yaml` (all hyperparameters), `v2_prereg.yaml` (main-study plan and amendments A6–A12) |
| `tests/` | unit and reproduction tests (`PYTHONPATH=src python -m pytest -q tests`; see `docs/README_v3_code.md`) |
| `tools/` | `itch_symstats` (symbol statistics of Nasdaq ITCH files); the feed converters are in `studies/v1_2012/tools/` |
| `docs/` | handover, v2 design and experimental design, literature notes, run diary (`PROGRESS.md`), v3 code notes |
| `studies/v1_2012/` | the first study (2012 LOBSTER day): its code, configs, tests and `REPORT.md` / `AUDIT.md`; the N25 Nasdaq-2025 study also ran on this code |
| `studies/n25/` | N25 configs (pre-specified rules, method search, stage D) and its report |
| `studies/v2_reports/` | v2 main-study and amendment reports (`RESULTS.md`, `A9.md`–`A12.md`) with their tables and number files |
| `studies/a13_a15/` | the A13–A15, X1/X2, W1/W2 analysis plans (with SHA-256 digest files), scripts, results write-ups and theory note |
| `studies/v3_v6/` | the v3–v6 plans and digests, `RESULTS.md`, `RESULTS_V4.md`, verification notes, `bench/` (UrgencyBench README, leaderboard, task registry with file digests) and `ops/` (scripts used to finish the benchmark during a storage failure: final results assembly, count-file repair, CPU-class quarantine, supervisors) |
| `paper_supplementary/` | the manuscript's supplementary material: number/table/figure generators (`make_assets*.py`), `check_consistency.py`, analysis code, registration copies of all plans, and the result JSON files the paper is built from |

Branch history: `8d5eac7` is the v2 code as run (snapshot of 27 Nov 2026), followed by the provenance fix, the v3 work
(2–8 Dec) and the v4–v6 code (19–25 Dec, the last commit).

## Paths inside the code

Scripts refer to the cluster's storage (`/wd/users/s24124/...` for code, data and results;
`/users/home/s24124/ub_fallback` for the benchmark's second results store). The handover's Section 10.1 maps them to
this repository's folders. Set `BRACE_ROOT` and the paths in `scripts/v3/ub_registry.py` to run elsewhere.

## Notes

- Plans are pre-specified (internally registered): time-stamped, hashed files, not publicly registered. Each `.md`
  plan is kept unedited next to its `.sha256` file so the digest verifies.
- Three result files were renamed for portability: `counts_run:…` and `counts_trun:…` became `counts_run__…` and
  `counts_trun__…` (Windows cannot store `:` in file names).
- Compiled converters from the first study (`chix_filter`, `iex_filter`, `itch_filter`) are omitted; build them from
  the `.c` sources in `studies/v1_2012/tools/`.
- Data licences: Nasdaq TotalView-ITCH samples, IEX DEEP+, Nasdaq CHI-X, LOBSTER and Tardis.dev data are governed by
  their providers' terms and are not redistributed here.
