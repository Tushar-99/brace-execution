# Evolutionary methods for BRACE: literature review and options

Written 2026-11-11. Purpose: decide whether, and how, evolutionary search should be added to BRACE without
moving far from the existing study. Claims marked *(search)* were checked in this review's web search; claims
marked *(background)* are standard results recalled from the literature and were not re-checked here.

## 1. The term

"Evolutionary reinforcement learning" is an established field name, not a new one. A 2024 survey (Li, Hao et
al., "Bridging Evolutionary Algorithms and Reinforcement Learning") organises it into three directions:
evolution assisting RL, RL assisting evolution, and the two optimising together *(search)*. A new name is
only available for a specific method, not for the combination as such.

## 2. Families of methods

| Family | Idea | Key work | Fit to BRACE |
|---|---|---|---|
| Pure evolution strategies (ES) | Perturb policy parameters, keep what scores well; no gradients, no value function | OpenAI-ES (Salimans et al. 2017) *(search)*; ARS, CMA-ES *(background)* | High |
| Hybrid ES + RL | A population explores while a gradient learner exploits; they share experience or parameters | ERL, CEM-RL, PDERL, ERL-Re², EvoRainbow *(search, via the survey)* | Low |
| Population-based training | Many RL runs; evolution tunes their hyperparameters during training | PBT *(background)*; included in the EvoRL library *(search)* | Medium |
| Evolving the environment | Evolution searches for training scenarios that expose the policy's weaknesses | POET, PAIRED, ACCEL *(search)*; adversarial populations, RAP (Vinitsky et al. 2020) *(search)* | High |
| Quality-diversity (QD) | Keep an archive of many different good solutions, not one best | MAP-Elites for execution (de Witt and Pakkanen 2026) *(search)*; QD scenario generation (Fontaine and Nikolaidis), MADRID *(search)* | Medium |
| Evolutionary calibration | Fit simulator parameters by black-box search on realism measures | Mostly Bayesian and neural methods in recent work; no CMA-ES study found *(search)* | Separate track |

### What each family offers

- **Pure ES.** Salimans et al. report that ES needs no discounting or value function, tolerates delayed
  rewards, and parallelises almost perfectly; they also report that it was brittle without careful network
  parameterisation *(search)*. Direct policy search optimises the whole-episode outcome, so a tail-risk
  measure such as CVaR can be the objective itself; methods that search the policy directly avoid CVaR's
  time-inconsistency problem *(search)*.
- **Hybrids.** CEM-RL uses a TD3 critic to guide the population; ERL-Re² and EvoRainbow add shared
  representations *(search)*. All of these are built on off-policy learners with replay buffers and are
  benchmarked on robot-control tasks.
- **Evolving the environment.** ACCEL evolves a curriculum of environments scored by regret and reports better
  zero-shot transfer than other methods of its kind. A later study reports that PAIRED is usually beaten by
  well-tuned domain randomisation *(search)*. RAP argues that one adversary does not give reliable robustness
  and trains against a population of them *(search)*.
- **Quality-diversity.** de Witt and Pakkanen apply MAP-Elites to execution for the first time: regime-specialist
  policies gain 8-10% inside their own niche and lose elsewhere, and they note the compute per niche is
  large *(search)*.
- **Tooling.** EvoRL (JAX) and EvoX (PyTorch-compatible) run ES, hybrids and PBT on the GPU *(search)*. BRACE's
  simulator is already batched on the GPU in PyTorch, so a basic ES needs little new code.

### Gaps found

No paper was found that (a) uses evolution strategies for execution in a limit order book, (b) combines ES
with a CVaR constraint, or (c) uses evolutionary search for adversarial market scenarios. These are openings
for a contribution, and also mean there is no prior evidence that they work.

## 3. What BRACE's own results say

- **An evolutionary method is already in the study.** The parametric schedule tuned by CMA-ES reached 2.15 hs
  cost and 0.52 hs regret, mid-table. It searched a small schedule, not a policy that reacts to the market.
- **The gradient-trained adversary failed because realism was an after-check.** 0 of 18 settings were both
  harmful and plausible. Realism tests (price-impact range, stylised facts) are not differentiable.
- **The risk budget is not controlled.** The policy's tail risk stays at about 8.0-8.6 hs whatever budget it is
  given.
- **The best policy is the simplest.** Prior plus bounded residual, trained in the plain simulator.
- **Inside the realistic region the adversary found little harm (0.38 hs).** Any adversarial method, evolutionary
  or not, may have little to teach the policy.

## 4. Options that stay close to BRACE

| Option | Change | Addresses | Deviation | Main risk |
|---|---|---|---|---|
| **A. ES for the residual** | Replace PPO by ES for the bounded residual on top of the behaviour prior; fitness = mean cost with the CVaR budget as a hard constraint | Risk-budget control; code size | Low: same policy, same simulator | ES usually needs more simulated episodes than PPO |
| **B. Evolutionary scenario search** | Replace the gradient adversary by evolutionary search over simulator parameters; reject any candidate that fails the realism tests; score by regret | The failed adversary; keeps BRACE's central idea | Low to medium: only the adversary's optimiser changes | Little harm may exist inside the realistic region |
| **C. Scenario archive for evaluation** | MAP-Elites archive of diverse realistic stress scenarios (axes such as volatility and liquidity); report every strategy across it | "Best in most scenarios" evidence | Medium: new evaluation, no change to training | Compute per archive cell |
| **D. Population-based training** | Evolve PPO hyperparameters across a population | Seed collapse, tuning | Low | Several times the compute |
| **E. Hybrid ES + RL (ERL family)** | Add an off-policy learner and replay buffer | Sample efficiency | High: new learner and more code | Benchmarked on robot control only |

## 5. Recommendation

1. **Start with A.** It is the smallest change, tests the "less code, direct risk control" idea directly, and
   can be compared with PPO on the current data in a few GPU-hours.
2. **Then B, with realism as a hard filter.** It is the option closest to BRACE's central claim.
3. **Use C for evaluation** if A or B shows a gain, to show performance across many scenarios honestly.
4. **Leave out E.** It adds code and compute, and departs furthest from the current design.

Each test needs its rules fixed in advance (comparison methods, seeds, pass criterion), as in the follow-up
study, and should be repeated on the new Nasdaq data once it is ready.

## Sources

- Li, Hao et al., Bridging Evolutionary Algorithms and Reinforcement Learning: https://arxiv.org/abs/2401.11963
- Paper list for the survey: https://github.com/yeshenpy/Awesome-Evolutionary-Reinforcement-Learning
- EvoRainbow: https://openreview.net/pdf?id=75Hes6Zse4
- Salimans et al., Evolution Strategies as a Scalable Alternative to RL: https://arxiv.org/abs/1703.03864
- Evolution Strategies at the Hyperscale (EGGROLL): https://arxiv.org/abs/2511.16652
- EvoRL framework: https://arxiv.org/abs/2501.15129
- ACCEL: https://humancompatible.ai/news/2022/05/12/evolving-curricula-with-regret-based-environment-design/
- Stabilizing Unsupervised Environment Design: https://ar5iv.labs.arxiv.org/html/2308.10797
- Robust RL using Adversarial Populations: https://arxiv.org/abs/2008.01825
- Active Domain Randomization: https://arxiv.org/abs/1904.04762
- de Witt and Pakkanen, Diverse Approaches to Optimal Execution Schedule Generation: https://arxiv.org/abs/2601.22113
- Fontaine and Nikolaidis, QD scenario generation: https://arxiv.org/abs/2012.04283
- Adaptive CVaR optimisation with stochastic search: https://arxiv.org/abs/2009.01090
- Cheridito and Weiss, RL for Trade Execution with Market and Limit Orders: https://arxiv.org/abs/2507.06345
- Calibrating market simulators with neural density estimators: https://arxiv.org/abs/2311.11913
