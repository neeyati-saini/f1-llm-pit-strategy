import pytest

from src.config import load_config
from src.scoring import figures as F

CFG = load_config()


def test_theme_palettes_come_from_config_and_differ_by_surface():
    light, dark = F.theme("light"), F.theme("dark")
    assert light["bg"] == "#ffffff" and dark["bg"] == "#191919"
    for k, v in CFG["app"]["advisors"].items():
        if k.isdigit():
            assert light["adv"][int(k)] == v["light"] and dark["adv"][int(k)] == v["dark"]
    assert light["marks"]["actual_lap"] == CFG["app"]["marks"]["actual_lap"]["light"]
    assert set(light["variant"]) == set(dark["variant"]) == set(F.VARIANT_MARKER)
    with pytest.raises(ValueError):
        F.theme("sepia")


def test_setup_names_and_colours_exported():
    assert F.SETUP_COL[2] == CFG["app"]["advisors"]["2"]["light"] and F.SETUP_NAME[3] == CFG["app"]["advisors"]["3"]["name"]


def test_titles_are_generated_from_the_values_given():
    t, sub = F.title_accuracy({0: 7.7, 1: 11.3, 2: 7.2, 3: 11.3}, 26, 11)
    assert "7.2" in t and F.SETUP_NAME[2] in t and "11.3" in t and "37 cases (26 clean, 11 adverse)" in sub
    t, _ = F.title_consistency({2: 1.2, 3: 0.5}, 37)
    assert t.startswith(F.SETUP_NAME[3]) and "0.5" in t and "1.2" in t
    t, _ = F.title_verifiability(2708, 2708, 0, {2: 0.81, 3: 0.60})
    assert t.startswith("All 2,708") and "60%" in t and "81%" in t
    t, _ = F.title_verifiability(95, 100, 5, {2: 0.8, 3: 0.6})
    assert "95 of 100" in t and "5 unsupported" in t
    t, _ = F.title_faithfulness({2: 0.42, 3: 1.0}, 36)
    assert t.startswith(F.SETUP_NAME[3]) and "100%" in t and "42%" in t
    t, _ = F.title_cited({2: 0.64, 3: 0.45})
    assert "64%" in t and "45%" in t
    t, _ = F.title_revision({2: 0.73, 3: 0.59}, {2: 0.96, 3: 0.96}, {2: 0.07, 3: 0.02})
    assert "0.73 to 0.96" in t and "7%" in t and "2%" in t


def test_scoreboard_title_hedges_and_carries_the_on_paper_label():
    t, sub = F.title_scoreboard({0: -0.7, 1: -5.5, 2: -1.8, 3: -5.3})
    assert "no advisor gained time" in t and "-0.7" in t and sub == CFG["scoreboard"]["label"]
    t, _ = F.title_scoreboard({0: -0.7, 1: 2.0, 2: -1.8, 3: -5.3})
    assert "no advisor" not in t and F.SETUP_NAME[1] in t


def test_variant_labels_read_sizes_from_config():
    lab = F._variant_labels()
    f = CFG["faithfulness"]
    assert lab["pitloss_minus"] == f"Pit stop {f['pit_loss_delta_s']:g} s cheaper" and f"{f['placebo_offset_s']:g}" in lab["placebo"]
    assert lab["deg_x0.5"] == "Tyres wear half as fast" and lab["deg_x2"] == "Tyres wear twice as fast"
