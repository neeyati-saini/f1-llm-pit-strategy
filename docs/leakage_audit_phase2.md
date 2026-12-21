# Leakage audit after Phase 2

Manual audit by reading the code (the `/leakage-audit` steps), backed by tests. Prompts do not exist until Phase 3,
so step 3 (render and scan a prompt per setup) is deferred and must be repeated then.

## Verdict by code path

| Path | Where laps are cut | Finding |
| --- | --- | --- |
| `setup0_predict` | first line: `visible_laps(race_df, decision_lap)` (`src/physics/setup0.py:16`) | **OK.** Reads only the visible laps; end-of-race columns (`status`, `classified`) are dropped by `visible_laps`. Tests: `test_setup0_leakage`. |
| `setup1_predict` | `flag_laps(visible_laps(...))` before anything else (`setup1.py:65`) | **OK.** Fits, compound rates, SC/VSC state and the wet-crossover gap all come from `v`. Tests: `test_setup1_leakage` (upgrades off and on), `..._with_sc_active_at_decision_lap`, `..._negative_slope_policy_still_leak_free`, plus `test_setup1_does_change_when_visible_laps_change` (the cut is not hiding everything). |
| SC discount upgrade | uses the last **visible** lap's flags (`setup1.py`); factor comes from `results/calibration.json` | **OK.** `test_sc_discount_needs_neutralisation_in_visible_laps`. The factor is estimated only from the 16 calibration races. |
| Wet crossover upgrade | last `window_laps` laps `<= decision_lap` | **OK** (inactive on the current cases; tested on synthetic wet races). |
| Pit-loss value | `pit_loss_for_event`: same circuit in the **previous season**, else the calibration median | **OK**, by design. Estimating it from the same race would have leaked (see `docs/calibration_method.md`). Tests: `test_pit_loss_from_previous_season_same_circuit`, `..._falls_back_to_calibration_median`. |
| Calibrated values (Setup 0 limits, fallback rates and offsets, SC/VSC factors) | `calibrate.py` loads only races outside `config.races` | **OK.** `calibration_events` excludes every scored race and the stress-test race. Check: `results/calibration.json` → `calibration_races` lists 16 events, none in `config.yaml` → `races`. |
| `hindsight_best` | deliberately uses the full race | **By design, separate path.** Imports no Setup 1 code and shares no fitted values (only pure helpers: fuel correction, line fit, the search). Test `test_hindsight_uses_the_future_unlike_setup1` confirms it is not truncated. Reference-only, clean tier only, labelled model-derived. |
| `build_cases` (eligibility, tier, field window, actual lap) | uses the whole race | **By design, reference-only.** Never imported by `setup0.py`, `setup1.py` or `state.py`. These columns must never be added to a prompt. |

## Things that are not leaks but are worth knowing

- `total_laps` is used for the fuel correction and the end of the search window. It is public before the race.
- `decision_lap` is `round(0.20 × total_laps)`: derived from race length only.
- **Selection effect (not a setup input):** the eligibility rules and the race-selection rule look at final race
  outcomes (first stop lap, flags). They choose which cases are scored, identically for every setup.
- **Data-source caveat:** FastF1 fields such as `stint`, `tyre_life` and `compound` can be filled in or corrected after
  the session. A team knows its own tyre live, so this is not strategic leakage, but Miami 2025 shows the timing feed
  can lack them early on; the `compound_unknown_at_decision_lap` rule excludes such cases.
- **Still to do:** repeat this audit when the prompt builder exists (Phase 3) and again after Phase 5, rendering
  one prompt per setup and scanning it for any lap, time or name beyond `decision_lap`.

## Not found

No confirmed leak and no risk requiring a fix. No result has changed because of this audit.
