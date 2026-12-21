# Race selection

The 8 race slots are filled by a fixed rule (`src/data/select_races.py`, tested in `tests/test_select_races.py`),
not by hand. It uses only race outcomes (stops, flags, weather), never an LLM result. Output:
`results/race_selection.csv` (every race with its stats and role), `results/cases.csv` (every driver in every
race, with eligibility, tier and field window), `results/decision_fraction_sensitivity.csv`.

## The rule

1. **Candidate:** a race with at least `race_selection.min_eligible_pairs` eligible top-3-constructor pairs
   (eligible = no retirement or damage before the first stop, and a first stop later than
   `decision_lap + min_gap_after_decision`).
2. **Adverse:** rank candidates by `adverse_share`, the share of their eligible pairs tagged adverse (wet or
   mixed conditions, or SC/VSC/red flag during the first stint). Ties: more pairs, then earlier round.
   The top 2 are the scored adverse races, the next 1 is the stress-test race. A race with no adverse pair is
   never chosen as adverse.
3. **Clean pool:** the remaining candidates where most pairs are clean (`adverse_share < 0.5`).
4. **low_deg:** the 2 pool races with the lowest share of finishers who made 2+ stops.
   **high_deg:** the 2 highest of the rest. **normal:** the remaining race closest to the median share.

"Two-plus-stop share" is a proxy for tyre degradation (more stops mean tyres wore out faster or the strategy
was more aggressive); it is not a physical measurement. The real degradation is fitted in Phase 2.

## Result

See `results/race_selection.csv` and the "All races" table in `results/data_quality.md`. The chosen races are
copied into `config.yaml` → `races` with `drivers: auto` (every eligible top-3 pair).
