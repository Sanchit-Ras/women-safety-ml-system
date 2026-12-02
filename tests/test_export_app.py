"""Batch scoring for the app: next-year windows, the watch list, the parameters read from the report, the plain
summaries and the download table, and the committed files agreeing with the reports and the panel (so the site cannot
drift from the evidence)."""
import json
import math
import re

import numpy as np
import pandas as pd
import pytest

from ml import bakeoff, export_app
from ml import panel as unit_panel
from test_bakeoff import growth, unit_rows


def test_include_next_adds_one_unlabelled_row_per_unit_after_the_last_year():
    p = pd.DataFrame(unit_rows("a", 9, growth(12)))                         # 2001-2012
    w = bakeoff.windows(p, {}, include_next=True)
    nxt = w[w["label_year"] == 2013].iloc[0]
    assert len(w) == len(bakeoff.windows(p, {})) + 1 and np.isnan(nxt["y"]) and np.isnan(nxt["count_next"])
    assert nxt["lag_1"] == pytest.approx(np.log(1.1)) and nxt["count_prev"] == pytest.approx(100 * 1.1 ** 11)


def test_score_next_watches_the_top_tenth_of_scored_units():
    rng = np.random.default_rng(0)
    rows = []
    for k in range(25):
        totals = 100 * np.exp(np.cumsum(rng.normal(0.05, 0.2, 14)))
        rows += unit_rows(f"u{k:02d}", 9 if k % 2 else 10, totals.tolist())
    rows += unit_rows("tiny", 9, [5.0 + (i % 3) for i in range(14)])                   # never 30 cases: not ranked
    hot = {"hotspot": {"max_depth": 2, "n_estimators": 20}}
    scored, facts, small = export_app.score_next(pd.DataFrame(rows), {}, "hotspot", hot)
    assert small == ["tiny"] and facts["units_too_few_cases"] == 1 and facts["min_cases"] == 30
    assert facts["units_scored"] == len(scored) == 25 and facts["units_watched"] == math.ceil(0.1 * 25) == 3
    assert scored["rank"].tolist() == list(range(1, 26)) and scored["watch"].sum() == 3 and scored["watch"].iloc[:3].all()
    assert scored["score"].is_monotonic_decreasing and (scored["label_year"] == 2015).all()
    two, facts2, _ = export_app.score_next(pd.DataFrame(rows), {}, "hotspot", hot, groups=2)
    assert sorted(two["group"].unique()) == [1, 2] and facts2["size_groups"] == 2
    for _g, part in two.groupby("group"):                                     # each size group: its own ranks and its own top tenth
        assert sorted(part["rank"]) == list(range(1, len(part) + 1)) and part["watch"].sum() == math.ceil(0.1 * len(part))
    small_group, large = two[two["group"] == 1], two[two["group"] == 2]
    assert small_group["count_prev"].max() <= large["count_prev"].min() and (small_group["group_max"] == small_group["count_prev"].max()).all()
    rule, _f, _s = export_app.score_next(pd.DataFrame(rows), {}, "fell_most", {})       # the one-line rule: needs no model
    assert rule["score"].tolist() == sorted((-rule["lag_1"]).tolist(), reverse=True) and rule.iloc[0]["lag_1"] == rule["lag_1"].min()


def test_each_rankers_setting_is_read_from_the_names_the_report_chose():
    chosen = {"credibility": "credibility K=100", "ridge": "ridge alpha=10", "xgb": "xgb depth 3, 600 trees",
              "poisson": "poisson depth 4, 300 trees", "hotspot": "hotspot depth 3, 300 trees"}
    assert bakeoff.settings_of(chosen) == {"credibility": 100.0, "ridge": 10.0, "xgb": {"max_depth": 3, "n_estimators": 600},
                                           "poisson": {"max_depth": 4, "n_estimators": 300}, "hotspot": {"max_depth": 3, "n_estimators": 300}}
    with pytest.raises(ValueError):
        bakeoff.rank_scores("crystal ball", pd.DataFrame(), pd.DataFrame(), {})


def test_kind_of_tells_filed_adjusted_and_estimated_apart():
    assert [export_app.kind_of(b) for b in ("observed", "remainder", "crime:3y", "area")] == [0, 1, 2, 2]


RECENT = export_app.WINDOWS["recent"][1]
LONG = export_app.WINDOWS["long"][1]


def test_bands_are_named_by_their_range_and_few_cases_overrule_them():
    assert export_app.band_labels(RECENT) == ["down more than 10%", "-10% to +10%", "+10% to +50%", "up 50% or more"]
    assert export_app.band_labels(LONG) == ["down more than 10%", "-10% to +50%", "+50% to +150%", "+150% to +300%",
                                            "up 300% or more"]
    band = lambda c, n=100, b=RECENT: export_app.band_of(c, n, b)                              # noqa: E731
    assert [band(c) for c in (-0.5, -0.1, 0.0999, 0.1, 0.4999, 0.5, 3.0)] == \
        ["down more than 10%", "-10% to +10%", "-10% to +10%", "+10% to +50%", "+10% to +50%", "up 50% or more", "up 50% or more"]
    assert [band(c, b=LONG) for c in (-0.2, 0.4, 1.5, 2.9, 3.0)] == \
        ["down more than 10%", "-10% to +50%", "+150% to +300%", "+150% to +300%", "up 300% or more"]
    assert band(1.0, 29) == band(None) == export_app.FEW_CASES and band(1.0, 30) == "up 50% or more"
    assert export_app.change_of(0, 5) is None and export_app.change_of(40, 30) == -0.25


YEARS = list(range(2017, 2023))


def district(code, state, totals, bases, cat="cruelty_by_husband"):
    """One district's rows, 2017-2022: every case in one category; bases name how each year's number came about."""
    return [{"unit_id": f"d{code}", "state_code": state, "district_code": code, "year": y,
             **{c: 0.0 for c in export_app.CORE_CATEGORIES}, cat: float(t), "total": float(t), "share_basis": b}
            for y, t, b in zip(YEARS, totals, bases)]


def small_panel():
    obs, rem, est = "observed", "remainder", "crime:3y"
    rows = (district(1, 1, [100, 110, 120, 130, 140, 150], [obs] * 6)               # filed in both years
            + district(2, 1, [60, 58, 56, 54, 52, 50], [rem] * 5 + [obs])            # 2 and 3: one unit, split in 2022
            + district(3, 1, [40, 41, 42, 43, 44, 45], [est] * 5 + [obs])
            + district(4, 1, [35, 38, 40, 36, 33, 30], [est] * 2 + [obs] * 4)        # alone, counted as today from 2019
            + district(5, 2, [10, 12, 14, 16, 18, 20], [obs] * 6)                    # too few cases for a percentage
            + district(6, 2, [50, 50, 50, 50, 50, 70], [est] * 5 + [obs])            # alone, borders changed in 2022
            + [{"unit_id": "s2u", "state_code": 2, "district_code": None, "year": 2017, "total": 5.0, "share_basis": obs,
                **{c: 0.0 for c in export_app.CORE_CATEGORIES}}])                    # a state-level unit, no district
    p = pd.DataFrame(rows).astype({"district_code": "Int64"})
    tie = (p["district_code"] == 1) & (p["year"] == 2022)                            # 2022: rape and dowry deaths equal
    p.loc[tie, ["cruelty_by_husband", "rape", "dowry_deaths"]] = [0.0, 75.0, 75.0]
    return p


def test_summaries_compare_like_with_like():
    windows = {"all": (None, RECENT), "late": (2019, LONG)}                         # all the years (here 2017-2022), and since 2019
    facts, meta = export_app.summaries(small_panel(), {"u1": [1], "u23": [2, 3], "u4": [4], "u5": [5], "u6": [6]}, windows)
    w = meta["trends"]["all"]
    assert (w["from_year"], w["to_year"]) == (2017, 2022) and meta["trends"]["late"]["from_year"] == 2019
    assert w["india"] == {"from_total": 300.0, "to_total": 365.0, "change": 0.2167}          # the state unit counts here
    assert meta["india_series"][0] == [2017, 300.0, 0] and meta["india_series"][-1] == [2022, 365.0, 0]
    assert [y for y, _t, _k in meta["india_series"]] == YEARS                                 # every year, not only the two compared
    assert w["states"]["1"]["change"] == 0.1702 and w["states"]["2"]["change"] == 0.3846
    assert [b["label"] for b in meta["trends"]["late"]["bands"]] == export_app.band_labels(LONG)
    t = {c: f["all"] for c, f in facts.items()}
    assert t[1] == {"scope": "district", "from_year": 2017, "to_year": 2022, "begins": "window", "from_total": 100.0, "to_total": 150.0,
                    "change": 0.5, "band": "up 50% or more", "state_change": 0.1702, "india_change": 0.2167}
    assert t[2]["scope"] == t[3]["scope"] == "area" and (t[2]["from_total"], t[2]["to_total"], t[2]["band"]) == (100.0, 95.0, "-10% to +10%")
    assert t[2] == t[3]                                                                    # one unit, one comparison
    assert (t[4]["from_year"], t[4]["change"], t[4]["band"]) == (2019, -0.25, "down more than 10%")   # its first year as today
    assert (t[4]["begins"], t[2]["begins"]) == ("borders", "window")
    assert (t[4]["state_change"], t[4]["india_change"]) == (0.0659, 0.1335)                # over the same, shorter years
    assert (t[5]["change"], t[5]["band"]) == (1.0, export_app.FEW_CASES) and t[6] is None
    late = {c: f["late"] for c, f in facts.items()}                                        # the second window, its own bands
    assert (late[1]["from_total"], late[1]["change"], late[1]["band"]) == (120.0, 0.25, "-10% to +50%")
    assert (late[4]["scope"], late[4]["from_year"], late[4]["change"]) == ("district", 2019, -0.25) and late[6] is None
    assert late[1]["state_change"] == late[4]["state_change"] == 0.0659 and late[1]["india_change"] == 0.1335
    assert [facts[c]["rank"]["rank"] for c in (1, 2, 3, 4)] == [1, 2, 3, 4] and facts[4]["rank"]["of"] == 4
    assert (facts[6]["rank"], facts[5]["rank"]["rank"]) == ({"year": 2022, "rank": 1, "of": 2}, 2)
    assert facts[1]["top"] == {"category": "rape", "share": 0.5, "state_share": 0.2727}   # the first of equals
    assert facts[6]["top"]["category"] == "cruelty_by_husband" and None not in facts


UNITS = {"u1": [1], "u23": [2, 3], "u4": [4], "u5": [5], "u6": [6]}


def test_no_percentage_rests_on_a_doubtful_year():
    windows = {"all": (None, RECENT)}
    compare = lambda doubt: {c: f["all"] for c, f in export_app.summaries(small_panel(), UNITS, windows, doubt=doubt)[0].items()}   # noqa: E731
    plain = compare(None)
    first = compare({1: {2017}})                                               # the first year in doubt: start from the next good one
    assert (first[1]["from_year"], first[1]["begins"], first[1]["from_total"], first[1]["change"]) == (2018, "doubt", 110.0, 0.3636)
    assert (first[1]["state_change"], first[1]["india_change"]) != (plain[1]["state_change"], plain[1]["india_change"])   # same, shorter years
    assert compare({1: {2017, 2018}})[1]["from_year"] == 2019                  # and the one after, when that is in doubt too
    assert compare({1: {2022}})[1] is None                                     # the last year in doubt: no percentage at all
    assert {c: t for c, t in first.items() if c != 1} == {c: t for c, t in plain.items() if c != 1}   # nobody else is touched
    area = compare({3: {2017}})                                                # a member's first year in doubt: the area is not compared
    assert plain[2]["scope"] == plain[3]["scope"] == "area" and area[2] is None and area[3] is None
    assert compare({2: {2019}})[2] == plain[2]                                 # a doubtful year in between changes nothing


def test_no_comparison_spans_a_change_of_police_units_and_an_area_needs_its_members_own_numbers():
    windows = {"all": (None, RECENT)}
    compare = lambda **kw: {c: f["all"] for c, f in export_app.summaries(small_panel(), UNITS, windows, **kw)[0].items()}   # noqa: E731
    plain = compare()
    broken = compare(breaks={1: {2019}})                                          # district 1's police units changed in 2019
    assert (broken[1]["from_year"], broken[1]["begins"], broken[1]["from_total"]) == (2019, "units", 120.0)
    assert compare(breaks={1: {2017}})[1] == plain[1]                             # a change in the first year itself spans nothing
    assert compare(breaks={1: {2022}})[1] is None                                 # in the last year: nothing after it to compare
    assert compare(area_breaks={2: {2020}})[2] is None and compare(area_breaks={2: {2020}})[3] is None
    assert compare(crossing={"u23": {2017}})[2] is None                           # an estimate crosses the area's border in 2017
    assert compare(crossing={"u23": {2019}})[2] == plain[2]                       # only the compared years matter
    facts, _ = export_app.summaries(small_panel(), UNITS, windows, quiet={1})
    assert facts[1]["rank"] is None and facts[1]["top"] is None and facts[4]["rank"] is not None


def test_a_state_change_on_too_few_cases_is_not_given():
    _facts, meta = export_app.summaries(small_panel(), UNITS, {"all": (None, RECENT)}, min_cases=200)
    assert meta["trends"]["all"]["states"]["2"]["change"] is None                 # 65 cases in its first year
    assert meta["trends"]["all"]["states"]["1"]["change"] == 0.1702 and meta["trends"]["all"]["india"]["change"] == 0.2167


def test_estimated_pieces_that_cross_an_areas_border_mark_its_years():
    pieces = pd.DataFrame([{"member_code": 3, "holder_code": 2, "kind": "split", "year": 2017, "amount": 40.0},   # inside the area
                           {"member_code": 3, "holder_code": 7, "kind": "split", "year": 2018, "amount": 5.0},    # from outside
                           {"member_code": 9, "holder_code": 2, "kind": "split", "year": 2019, "amount": 2.0},    # to outside
                           {"member_code": 9, "holder_code": 3, "kind": "split", "year": 2020, "amount": 0.0}])   # nothing moved
    assert export_app.crossing_years(pieces, UNITS) == {"u23": {2018, 2019}}
    assert export_app.crossing_years(None, UNITS) == {}


def test_the_notes_say_what_a_police_unit_or_a_shared_row_changed():
    row = pd.Series({"message": "police units old (100 cases in 2018) do not file in 2019; units north, south first file (180); "
                                "the district's total goes 100 -> 180, +80 beyond its state's change", "value": 180.0, "usual": 100.0})
    assert export_app.unit_note(row, 2019) == ("In 2019 the police units NCRB files for it changed (old stopped, north, south began), "
                                               "and its total went from 100 to 180, far from its state's change that year; years "
                                               "before 2019 are not compared with later ones.")
    parts = [{"member": 5, "holder": 1, "kind": "reported_together", "year": 2020, "files": True},
             {"member": 6, "holder": 1, "kind": "split", "year": 2022, "files": True}]
    nm = lambda c: f"District {c}"                                                # noqa: E731
    one = export_app.shared_notes(1, parts, 2017, nm)
    assert one[0].startswith("From 2020 its numbers also hold part of District 5: one police unit covers parts of both")
    assert one[1] == ("Until 2021 its numbers also held part of today's District 6, so those years are compared with later "
                      "ones only together with District 6.")
    assert export_app.shared_notes(5, parts, 2017, nm)[0].startswith("From 2020 part of it is counted under District 1")
    assert export_app.shared_notes(6, parts, 2017, nm)[0].startswith("Until 2021 NCRB's row for it held only part of today's district")
    always = [{"member": 5, "holder": 1, "kind": "reported_together", "year": 2017, "files": True}]
    assert export_app.shared_notes(1, always, 2017, nm) == ["In every year its numbers also hold part of District 5: one police unit "
                                                           "covers parts of both and NCRB files it here."]


def flag(code, year, rule, category="", value=None, usual=None, doubtful=1):
    return {"district_code": code, "year": year, "rule": rule, "category": category, "value": value, "usual": usual,
            "doubtful": doubtful, "message": "from the flags file"}


def test_a_districts_notes_say_which_year_is_in_doubt_and_why():
    flags = pd.DataFrame([flag(1, 2017, "collapse", "cruelty_by_husband", 0.0, 640.0), flag(1, 2017, "collapse", "rape", 15.0, 236.0),
                          flag(1, 2018, "spike", "insult_to_modesty", 90.0, 4.0), flag(1, 2020, "spike", "rape", 60.0, 2.0, doubtful=0),
                          flag(3, 2017, "collapse", "kidnapping_abduction", 2.0, 80.0), flag(5, 2021, "missing_year"),
                          flag(6, 2019, "repeated_year")])
    doubt = export_app.panel_flags.doubtful_years(flags)
    assert doubt == {1: {2017, 2018}, 3: {2017}, 5: {2021}, 6: {2019}}
    windows = {"all": (None, RECENT)}
    plain, _ = export_app.summaries(small_panel(), UNITS, windows)
    facts, _ = export_app.summaries(small_panel(), UNITS, windows, doubt=doubt)
    rows = {(int(c), int(y)): g for (c, y), g in flags[flags["doubtful"] == 1].groupby(["district_code", "year"])}
    notes = lambda code, others=(): export_app.doubt_notes(code, list(others), plain[code], facts[code], rows, doubt, {"all": 2017}, 2022,   # noqa: E731
                                                           lambda c: f"District {c}")
    assert notes(1) == [
        "In NCRB's file for 2017, cruelty by husband or relatives is 0 against about 640 in the same police unit's other years and rape is "
        "15 against about 236 in the same police unit's other years. No change is worked out from that year.",                     # the larger gap first
        "Other years with a count more than ten times, or less than a tenth of, the police unit's usual in NCRB's file: 2018. "
        "No change is worked out from that year either."]
    assert notes(2, others=[3]) == ["In NCRB's file for District 3 in 2017, kidnapping and abduction is 2 against about 80 in the same "
                                    "police unit's other years. No change is worked out from that year."]                          # why its area is not compared
    assert notes(5) == ["NCRB's file has no row for this district in 2021, so there is no number for that year."]
    assert notes(6) == ["NCRB's file repeats the 2018 numbers in 2019 for every district of the state, so 2019 is a copy, not a count of its own."]
    assert notes(4) == []


def test_the_download_table_has_a_row_per_district_and_year_and_says_how_each_was_counted():
    table = export_app.dataset(small_panel(), {1: {"name": "Alpha"}, 6: {"name": "Zeta"}}, {1: "Beta State", 2: "Alpha State"})
    assert len(table) == 36 and table["district_code"].notna().all()                       # the state unit is left out
    assert table["state"].iloc[0] == "Alpha State" and table.loc[table["district_code"] == 6, "district"].iloc[0] == "Zeta"
    counted = table.set_index(["district_code", "year"])["how_counted"]
    assert (counted[(2, 2017)], counted[(3, 2017)], counted[(3, 2022)]) == ("adjusted", "estimated", "filed")
    assert list(table.columns[-3:]) == ["total", "how_counted", "in_doubt"] and set(table["in_doubt"]) == {"no"}
    panel = small_panel().assign(holder_code=None)
    panel.loc[(panel["district_code"] == 3) & (panel["year"] < 2022), "holder_code"] = 2          # 3's estimates are shares of 2's rows
    marked = export_app.dataset(panel, {}, {}, doubt={2: {2018}, 5: {2020}}).set_index(["district_code", "year"])["in_doubt"]
    assert marked[marked == "yes"].index.tolist() == [(2, 2018), (3, 2018), (5, 2020)]             # a share of a doubtful row is in doubt too


# ---- the committed files ------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def app_data():
    return json.loads(export_app.APP_DATA.read_text(encoding="utf-8"))


def test_the_app_shows_the_numbers_of_the_latest_bakeoff_report(app_data):
    path, report = export_app.latest_bakeoff()
    m, rec, g = app_data["meta"], report["ranking_recommended"], report["size_groups"]
    assert m["evidence"]["report"] == f"ml/reports/{path.stem}.md"
    assert m["evidence"]["size_groups"] == g["chosen"] == m["model"]["size_groups"]
    assert m["evidence"]["precision_at_10"] == round(g["test"]["model"], 3)
    assert m["evidence"]["ci95"] == [round(x, 3) for x in g["test"]["ci95"]]
    assert m["evidence"]["size_only"] == round(max(g["test"]["smallest_first"], g["test"]["largest_first"]), 3)
    assert m["model"]["setting"] == report["chosen"][rec] and m["size_of_change"]["model"] == report["recommended"]
    peers = {d["unit_id"]: d["peer"] for d in app_data["districts"].values() if d["peer"]}
    sizes = {p["group"]: p["size"] for p in peers.values()}
    assert m["model"]["units_watched"] == sum(math.ceil(export_app.WATCH_SHARE * n) for n in sizes.values())


def test_every_district_of_the_panel_is_in_the_app_and_on_the_map(app_data):
    rebased = pd.read_parquet(unit_panel.REBASED_PATH)
    panel_codes = {int(c) for c in rebased["district_code"].dropna().unique()}
    app_codes = {int(c) for c in app_data["districts"]}
    geo = json.loads(export_app.MAP_OUT.read_text(encoding="utf-8"))
    map_codes = [f["properties"]["code"] for f in geo["features"]]
    assert panel_codes <= app_codes and app_codes <= set(map_codes) and len(map_codes) == len(set(map_codes))
    assert all(str(d["state_code"]) in app_data["states"] for d in app_data["districts"].values())
    watched_units = {d["unit_id"] for d in app_data["districts"].values() if d["status"] == "watch"}
    assert len(watched_units) == app_data["meta"]["model"]["units_watched"]


def test_the_download_table_is_the_rebased_panel(app_data):
    table = pd.read_csv(export_app.DATASET)
    rebased = pd.read_parquet(unit_panel.REBASED_PATH)
    d = rebased[rebased["district_code"].notna()]
    shape = app_data["meta"]["dataset"]
    assert list(table.columns) == shape["columns"] and len(table) == len(d) == shape["rows"]
    assert table["district_code"].nunique() == shape["districts"] and not table.duplicated(["district_code", "year"]).any()
    assert table["total"].sum() == pytest.approx(d["total"].sum(), abs=0.05 * len(d))       # rounded to one decimal
    assert (table["how_counted"] == "filed").sum() == (d["share_basis"] == "observed").sum()
    doubt = export_app.panel_flags.doubtful_years(export_app.panel_flags.read())
    own = table[table["how_counted"] != "estimated"]                                       # a filed or adjusted row answers for itself
    assert (own["in_doubt"] == "yes").tolist() == [y in doubt.get(c, ()) for c, y in zip(own["district_code"], own["year"])]
    assert set(table["in_doubt"]) == {"yes", "no"} and (table["in_doubt"] == "yes").sum() >= (own["in_doubt"] == "yes").sum()
    assert shape["path"] == "/" + export_app.DATASET.relative_to(export_app.ROOT / "frontend" / "public").as_posix()


def test_every_summary_agrees_with_the_districts_own_numbers(app_data):
    windows = app_data["meta"]["trends"]
    first, last = app_data["meta"]["data_years"]
    assert (windows["long"]["from_year"], windows["recent"]["from_year"]) == (first, 2017)
    india = {y: t for y, t, _k in app_data["meta"]["india_series"]}
    assert list(india) == list(range(first, last + 1))
    flags = export_app.panel_flags.read()
    doubt = export_app.panel_flags.doubtful_years(flags)                                   # no percentage rests on these years
    breaks, area_breaks = export_app.panel_flags.breaks(flags), export_app.panel_flags.breaks(flags, "area_unit_change")
    assert len(doubt) > 100
    for name, m in windows.items():
        assert (india[m["from_year"]], india[m["to_year"]]) == (m["india"]["from_total"], m["india"]["to_total"])
        bounds = export_app.WINDOWS[name][1]
        for d in app_data["districts"].values():
            years, t = {p[0]: p for p in d["series"]}, d["summary"][name]
            if t is None:
                continue
            assert t["band"] == export_app.band_of(t["change"], t["from_total"], bounds, m["min_cases"]) and t["to_year"] == last
            if t["from_year"] == m["from_year"]:
                assert t["india_change"] == m["india"]["change"] and t["state_change"] == m["states"][str(d["state_code"])]["change"]
            assert (t["begins"] == "window") == (t["from_year"] == m["from_year"])
            if t["scope"] == "district":                                                  # both years as filed, its own
                assert years[t["from_year"]][2] == years[t["to_year"]][2] == export_app.FILED
                assert (years[t["from_year"]][1], years[t["to_year"]][1]) == (t["from_total"], t["to_total"])
                assert not {t["from_year"], t["to_year"]} & doubt.get(d["code"], set())
                if t["begins"] == "doubt":                                                # the window's own first year was filed, and is in doubt
                    assert years[m["from_year"]][2] == export_app.FILED and m["from_year"] in doubt[d["code"]]
            else:
                assert len(d["unit_members"]) > 1 and t["from_year"] == m["from_year"]
                assert not any(y in doubt.get(c, ()) for c in d["unit_members"] for y in (t["from_year"], t["to_year"]))
                assert not any(t["from_year"] < y <= t["to_year"] for c in d["unit_members"] for y in area_breaks.get(c, ()))
            if t["scope"] == "district":                                                  # no change of police units in between
                assert not any(t["from_year"] < y <= t["to_year"] for y in breaks.get(d["code"], ()))
        compared = sum((d["summary"][name] or {}).get("from_year") == m["from_year"] for d in app_data["districts"].values())
        assert compared > (550 if name == "long" else 650), name                          # over the window's own years
    for d in app_data["districts"].values():
        s = d["summary"]
        if s["rank"]:
            assert 1 <= s["rank"]["rank"] <= s["rank"]["of"] and s["rank"]["year"] == d["latest_year"]
        if s["top"]:
            assert d["latest"][s["top"]["category"]] == max(d["latest"].values())


def test_the_committed_summaries_and_table_are_what_the_export_computes_now(app_data):
    """A changed panel, flags file or rule without a re-export fails here (the watch list is checked against its report)."""
    rebased = pd.read_parquet(unit_panel.REBASED_PATH)
    units_data = json.loads(unit_panel.UNITS_PATH.read_text(encoding="utf-8"))
    units = {u["unit_id"]: [int(m) for m in u["members"]] for u in units_data["units"]}
    flags = export_app.panel_flags.read()
    doubt = export_app.panel_flags.doubtful_years(flags)
    pieces = pd.read_csv(unit_panel.PIECES_PATH)
    _parts, quiet = export_app.shared_rows(units_data, rebased)
    facts, trends = export_app.summaries(rebased, units, doubt=doubt, breaks=export_app.panel_flags.breaks(flags),
                                         area_breaks=export_app.panel_flags.breaks(flags, "area_unit_change"),
                                         crossing=export_app.crossing_years(pieces, units), quiet=quiet)
    now = json.loads(json.dumps({str(c): f for c, f in facts.items()}))
    assert {c: d["summary"] for c, d in app_data["districts"].items() if c in now} == now
    assert app_data["meta"]["trends"] == json.loads(json.dumps(trends["trends"]))
    table = export_app.dataset(rebased, *export_app.names(), doubt)
    committed = pd.read_csv(export_app.DATASET, keep_default_na=False)
    assert list(committed.columns) == list(table.columns) and len(committed) == len(table)
    for c in (*export_app.CORE_CATEGORIES, "total"):
        assert np.allclose(committed[c].astype(float), table[c].astype(float), atol=1e-9), c
    assert (committed[["district_code", "year", "how_counted", "in_doubt"]].astype(str).values
            == table[["district_code", "year", "how_counted", "in_doubt"]].astype(str).values).all()
    assert np.allclose(committed[list(export_app.CORE_CATEGORIES)].sum(axis=1), committed["total"], atol=1e-6)   # a row adds up


def test_the_app_lists_the_doubtful_years_of_the_flags_file(app_data):
    flags = export_app.panel_flags.read()
    doubtful = flags[flags["doubtful"] == 1]
    m = app_data["meta"]["doubt"]
    assert m["share"] == export_app.panel_flags.DOUBT_SHARE
    assert m["district_years"] == len(doubtful[doubtful["rule"].isin(["spike", "collapse"])].drop_duplicates(["district_code", "year"]))
    gone = doubtful[doubtful["rule"] == "missing_year"]
    assert sorted((g["code"], g["year"]) for g in m["missing"]) == sorted(zip(gone["district_code"], gone["year"])) and len(gone) > 0
    for g in m["missing"]:                                                            # each one says so on its own page
        notes = app_data["districts"][str(g["code"])]["notes"]
        assert any(f"no row for this district in {g['year']}" in n for n in notes), g
    assert sum(g["districts"] for g in m["repeated"]) == (doubtful["rule"] == "repeated_year").sum()
    assert [(g["name"], g["year"]) for g in m["zero"]] == [("Karaikal", y) for y in range(2018, 2023)]
    assert [(g["name"], g["year"]) for g in m["incomplete"]] == [("Thrissur", 2022)]
    assert m["unit_changes"] > 0 and m["unit_share"] == export_app.panel_flags.UNIT_SHARE
    thrissur = app_data["districts"]["566"]
    assert thrissur["summary"]["recent"] is None and any("is incomplete" in n for n in thrissur["notes"])
    assert all(v["later"] + v["none"] > 0 for v in m["changed"].values())


def test_the_site_quotes_the_numbers_of_the_reports(app_data):
    """Every number on the "How it was built" page (frontend/src/content/story.js) and the data page, against its source."""
    root = export_app.ROOT
    src = root / "frontend" / "src"
    story = (src / "content" / "story.js").read_text(encoding="utf-8")
    pages = story + (src / "pages" / "About.jsx").read_text(encoding="utf-8") + (src / "pages" / "Data.jsx").read_text(encoding="utf-8")
    r = json.loads((root / "evals" / "reports" / "2026-12-02.json").read_text(encoding="utf-8"))
    nb, h, esc, cov = r["notebook_coverage"], r["hallucination"], r["escalation"]["all"], r["coverage"]["all"]
    assert f"{nb['pipeline_share']:.1%} of {nb['units']:,}" in pages and f"{nb['share']:.1%}" in pages
    assert f"{h['resolver_names_outside']} of {h['resolver_names']}" in story and f"{h['resolver_answers']} answers" in story
    assert f"{esc['needed_review']} → {esc['with_cut']}" in story and f"−{round(100 * (1 - esc['with_cut'] / esc['needed_review']))}%" in story
    assert f"{esc['wrong_accepted']} errors" in story and f"from {esc['needed_review']} to {esc['with_cut']}" in story
    assert f"{cov['share']:.1%}" in story and f"{cov['records']:,} records" in story
    e = app_data["meta"]["evidence"]
    up = lambda x: int(x * 100 + 0.5)                                       # noqa: E731 - half up, as the site's pct() rounds
    assert f"{up(e['precision_at_10'])}%" in story and f"{up(e['size_only'])}% by size alone" in story
    assert f"{up(e['simple_rule'])}% for the one-line rule" in story and f"{up(e['simple_rule'])}% against {up(e['precision_at_10'])}% right" in story
    assert f"tests on {e['test_years'][0]}–{e['test_years'][-1]}" in story and f"{round(e['chance'] * 100)}% by guessing" in story
    f = json.loads((root / "evals" / "reports" / "2026-11-01_frameworks.json").read_text(encoding="utf-8"))
    lines, pooled = f["static"]["control_code_lines"], f["pooled"]
    assert pooled["A"]["precision"] == pooled["B"]["precision"] and f"Same {round(pooled['A']['precision'] * 100)}%" in story
    assert f"same {f['names']} names" in story and f"{lines['B']} lines of control code instead of {lines['A']}" in story
    assert f"{f['static']['footprint']['count']} more packages" in story
    baseline = (root / "ml" / "reports" / "2026-09-13_era_a_baseline.md").read_text(encoding="utf-8")
    assert "| xgboost | 0.061 |" in baseline and "scored 0.06" in story and "R² 0.88" in (root / "README.md").read_text(encoding="utf-8")
    assert "R² 0.88" in story
    for path in re.findall(r'"((?:evals|ml)/reports/[^"]+\.md)"', story):
        assert (root / path).exists(), path


def test_the_link_preview_image_is_1200_by_630():
    head = (export_app.ROOT / "frontend" / "public" / "og.png").read_bytes()[:24]
    assert head[:8] == b"\x89PNG\r\n\x1a\n" and (int.from_bytes(head[16:20]), int.from_bytes(head[20:24])) == (1200, 630)
    html = (export_app.ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
    assert '/og.png"' in html and 'content="1200"' in html and 'content="630"' in html


def test_every_map_shape_is_wound_the_way_d3_draws_it():
    from shapely.geometry import shape
    geo = json.loads(export_app.MAP_OUT.read_text(encoding="utf-8"))
    for f in geo["features"]:
        g = shape(f["geometry"])
        for p in getattr(g, "geoms", [g]):
            assert not p.exterior.is_ccw and all(r.is_ccw for r in p.interiors), f["properties"]["code"]
