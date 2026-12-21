# Can LLMs Be Trusted as F1 Strategy Advisors?

Neeyati Saini

This repository is a view-only write-up of the project: the question, the method, the results and the dashboard. The source code, prompts, experiment settings, race data and raw model responses are kept in a private repository, so the study can be read here but not cloned and re-run.

![Seconds gained or lost against the team's call, by advisor](results/figures/fig7_scoreboard_dots.png)

## The question

During a Formula 1 race, a strategist decides when to pit. I asked whether a large language model (Claude Sonnet 5.5) can give that advice, and whether it deserves trust, by testing three things:

1. **Accuracy and consistency.** Does the pit call match what professional teams did, and is it the same call from run to run?
2. **Verifiability.** Are the numbers in the model's explanation true against the data it was given?
3. **Faithfulness.** If a factor the explanation cites is changed (tyre wear, pit-stop cost), does the decision change the way the explanation says it should?

Four advisors were compared on the same cases: a tyre-age rule (Setup 0), a physics model (Setup 1), the LLM given raw lap data (Setup 2), and the LLM given the physics model's output as well (Setup 3).

## How it was tested

- **Data:** FastF1 timing data for the top three constructors across a stratified set of 8 races, giving 37 scored cases.
- **No peeking:** each advisor sees only the laps up to the decision lap (20% of the race), and prompts are anonymised, with no race, driver or team named. Leakage tests check this.
- **Reference:** the lap the team actually pitted. Cases are split into clean races and adverse ones (wet, safety car, virtual safety car or red flag), and every result is reported for both.
- **Repeats:** 5 runs per case for the main test and 3 for the what-if tests, about 2,000 model calls in all.
- **Caution:** the sample is small, so all results are descriptive and make no significance claims.

## Results

| | LLM, raw laps | LLM + physics |
| --- | --- | --- |
| Spread of the pit lap across repeats (std. dev., laps) | 1.21 | 0.47 |
| Moved the pit call the physically correct way when tyre wear changed | 42% | 100% |
| Unsupported numbers in the explanation | 0% | 0% |
| Median seconds vs the team's stop, clean races | -0.6 | -3.8 |

### Nobody beat the team

Estimated on paper, every advisor lost time against the team's actual stop. The LLM with raw laps lost the least of the LLM and physics advisors. The two physics-aided ones pitted about 5 laps later on average.

### Physics makes the LLM steadier

![Run-to-run spread of the pit lap](results/figures/fig2_consistency.png)

Adding the physics model cut the run-to-run spread from 1.2 laps to 0.5. Much of that comes from copying: the physics-aided LLM repeated the physics model's lap in 79% of its calls.

### Its reasons matter when it has the physics

![Observed against expected shift when inputs are changed](results/figures/fig4_faithfulness_scatter.png)

Points on the dashed line mean the pit lap moved exactly as the physics says it should. The raw-laps LLM often ignored a change to a factor it had cited. The physics-aided LLM followed it every time, but largely because it was following the physics model's answer.

### The explanations are checkable

A hand audit of 37 numbers agreed with the automatic checker on 36 of them (97%). Asking the model to revise answers that missed a decisive fact raised coverage from 73% to 96% for the raw-laps LLM, while the pit call changed in under 7% of cases.

## The dashboard

Race replay, a number checker and a "what if" page, all running on stored results.

![Race replay page](dashboard_screenshots/1_race_replay.png)

More screenshots: [number checker](dashboard_screenshots/2_number_checker.png), [what-if page](dashboard_screenshots/3_what_if.png).

## Ghost-car clips

The real pit stop replayed against the AI's recommendation:
[Japan](ghost_car_videos/japan_real_vs_llm.mp4) and [United States](ghost_car_videos/us_gp_real_vs_llm.mp4).

## What is in this repository

| Folder | Contents |
| --- | --- |
| [`results/`](results/) | Score tables (CSV), the full written summary, figures |
| [`docs/`](docs/) | Proposal, race selection and leakage-audit notes |
| [`dashboard_screenshots/`](dashboard_screenshots/) | Screenshots of the dashboard |
| [`ghost_car_videos/`](ghost_car_videos/) | Real stop against the AI's recommendation |
| [`tests/`](tests/) | The project's test cases, for reference (they need the private source to run) |

## Limits

- Small sample: a few drivers in a few races.
- The number checker was tuned by reading its own flags, which can only make it more lenient. The hand audit is the independent check.
- Time comparisons assume rivals do not react, and strategists had information the advisors did not.
- Most runs went through a command-line interface to the model and the revision step through a university gateway. A 40-call spot check found no sign this changed the conclusions, which is not proof that it did not.

## Terms

All rights reserved. Published for viewing only; see [`NOTICE.md`](NOTICE.md).
