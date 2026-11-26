"""District-year flags (agents.flags): the validator's marks as facts about a district and a year, a year missing from
the files, a year that is a copy of the one before, and which of them no percentage may rest on."""
import pandas as pd

from agents import flags
from agents.schemas import CORE_CATEGORIES

YEARS = list(range(2017, 2023))


def unit(first_id, code, circle, state=9, vary=True, **series):
    """One police unit's records for 2017-2022 in the 2017+ file: ``series`` gives a category's six yearly counts.
    ``vary`` adds 1, 2, ... 6 dowry deaths, so that no year is an exact copy of the one before unless a test wants it."""
    rows = []
    for i, year in enumerate(YEARS):
        counts = {c: 0 for c in CORE_CATEGORIES}
        counts["dowry_deaths"] = i + 1 if vary else 0
        counts.update({c: values[i] for c, values in series.items()})
        rows.append({"id": first_id + i, "era": "2017_plus", "state": "S", "district": "D", "registration_circle": circle,
                     "state_code": state, "district_code": code, "year": year, **counts})
    return rows


def panels(records: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The observed totals per district and year, and the district-years the re-based panel has (here: the same)."""
    observed = records.assign(total=records[list(CORE_CATEGORIES)].sum(axis=1)).groupby(["district_code", "year"], as_index=False)["total"].sum()
    return observed, observed[["district_code", "year"]]


def test_a_flag_puts_a_year_in_doubt_only_when_enough_of_the_districts_total_is_in_question():
    records = pd.DataFrame(
        unit(0, 1, "city", cruelty_by_husband=[600] * 5 + [0], kidnapping_abduction=[400] * 6)       # its largest offence filed as 0
        + unit(10, 2, "main", rape=[1000] * 6) + unit(20, 2, "grp", assault_on_women=[60] * 5 + [3])   # a small unit's odd year
        + unit(30, 3, "a", rape=[300] * 6, kidnapping_abduction=[5] * 5 + [80]))                       # one offence at 16 times its usual
    f = flags.compute(records, *panels(records)).set_index("district_code")
    assert list(f.columns) == [c for c in flags.COLUMNS if c != "district_code"] and len(f) == 3
    one, two, three = f.loc[1], f.loc[2], f.loc[3]
    assert (one["year"], one["rule"], one["category"], one["value"], one["usual"]) == (2022, "collapse", "cruelty_by_husband", 0, 600)
    assert one["doubtful"] == 1                                    # 600 missing of the 406 filed + 600 = 60% in question
    assert (two["rule"], two["value"], two["usual"], two["doubtful"]) == ("collapse", 3, 60, 0)      # 57 of 1,015 + 57 = 5%: flagged, not doubtful
    assert (three["rule"], three["value"], three["usual"], three["doubtful"]) == ("spike", 80, 5, 1)  # 75 of 386 = 19%
    assert one["message"] == "police unit city: 0 in 2022 vs a median of 600 over the unit's other years"
    assert flags.doubtful_years(f.reset_index()) == {1: {2022}, 3: {2022}}
    stricter = flags.mark_doubtful(f.reset_index().drop(columns="doubtful"), {(1, 2022): 406.0, (2, 2022): 1015.0, (3, 2022): 386.0}, 0.05)
    assert stricter["doubtful"].tolist() == [1, 1, 1]              # the share is a setting: at 5% the small unit's year counts too


def test_two_flags_in_one_district_year_are_judged_together():
    records = pd.DataFrame(unit(0, 1, "north", rape=[600] * 6, assault_on_women=[60] * 5 + [2])       # 58 short
                           + unit(10, 1, "south", rape=[400] * 6, insult_to_modesty=[70] * 5 + [4]))  # 66 short
    f = flags.compute(records, *panels(records))
    assert len(f) == 2 and f["doubtful"].tolist() == [1, 1]        # 124 of 1,018 + 124 = 11%; neither alone reaches 10%


def test_a_year_with_no_row_and_a_year_copied_from_the_one_before_are_flagged_whole():
    plain = lambda start, code, circle, n: unit(start, code, circle, state=19, vary=False,                                       # noqa: E731
                                                rape=[n, n + 3, n + 3, n + 9, n + 11, n + 14])                                   # 2019 = 2018
    records = pd.DataFrame(plain(0, 5, "a", 40) + plain(10, 5, "b", 20) + plain(20, 6, "c", 30) + plain(30, 7, "tiny", 1)
                           + unit(40, 8, "other state", state=20, rape=[50, 51, 52, 53, 54, 55]))
    observed, rebased = panels(records)
    rebased = rebased[~((rebased["district_code"] == 6) & (rebased["year"] == 2021))]                  # district 6 has no 2021 row
    f = flags.compute(records, observed, rebased)
    copies = f[f["rule"] == "repeated_year"]
    assert copies[["district_code", "year"]].values.tolist() == [[5, 2019], [6, 2019], [7, 2019]]      # the whole state, its small unit too
    assert copies["message"].iloc[0] == "3 of the state's 3 police units with 10+ cases file exactly their 2018 numbers"
    gone = f[f["rule"] == "missing_year"]
    assert gone[["district_code", "year"]].values.tolist() == [[6, 2021]] and gone["value"].isna().all()
    assert (f["doubtful"] == 1).all() and flags.doubtful_years(f) == {5: {2019}, 6: {2019, 2021}, 7: {2019}}


def test_a_state_with_too_few_busy_units_is_never_called_a_copy():
    same = [5, 5, 5, 5, 5, 5]
    records = pd.DataFrame(unit(0, 1, "a", vary=False, rape=same) + unit(10, 2, "b", vary=False, rape=same)
                           + unit(20, 3, "c", vary=False, rape=[30] * 6))
    assert flags.repeated_years(records).empty                     # one unit with 10+ cases: small numbers repeat by chance


def test_the_file_reads_back_as_it_was_written_and_a_missing_file_is_an_empty_table(tmp_path):
    f = pd.DataFrame([{"district_code": 6, "year": 2021, "rule": "missing_year", "category": "", "value": None, "usual": None,
                       "doubtful": 1, "message": "no row"},
                      {"district_code": 1, "year": 2022, "rule": "collapse", "category": "rape", "value": 0.0, "usual": 52.5,
                       "doubtful": 0, "message": "police unit x: 0 in 2022"}])[flags.COLUMNS]
    f.to_csv(tmp_path / "flags.csv", index=False, float_format="%.10g", lineterminator="\n")
    back = flags.read(tmp_path / "flags.csv")
    assert back["category"].tolist() == ["", "rape"] and back["usual"].tolist()[1] == 52.5 and back["value"].isna().tolist() == [True, False]
    assert flags.doubtful_years(back) == {6: {2021}}
    none = flags.read(tmp_path / "absent.csv")
    assert list(none.columns) == flags.COLUMNS and none.empty and flags.doubtful_years(none) == {}


def records_of(rows):
    """(district code, circle, year, rape count) -> records in the 2017+ file's shape."""
    out = []
    for i, (code, circle, year, n) in enumerate(rows):
        counts = {c: 0 for c in CORE_CATEGORIES}
        counts["rape"] = n
        out.append({"id": i, "era": "2017_plus", "state": "S", "district": "D", "registration_circle": circle, "state_code": 9,
                    "district_code": code, "year": year, **counts})
    return pd.DataFrame(out)


FLAT = {(9, y): 1000.0 for y in YEARS}                                         # the state's total does not change


def test_a_year_of_zeros_in_a_district_that_usually_files_is_a_missing_year():
    observed = pd.DataFrame({"district_code": [5] * 6 + [6] * 6, "year": YEARS * 2,
                             "total": [12, 15, 0, 14, 0, 18] + [1, 0, 2, 0, 1, 0]})
    z = flags.zero_years(observed)
    assert z[["district_code", "year"]].values.tolist() == [[5, 2019], [5, 2021]] and z["usual"].tolist() == [14.0, 14.0]
    assert "every count is 0" in z["message"].iloc[0]                            # district 6 is small: its zeros are real zeros


def test_police_units_that_change_with_the_total_break_a_district_and_a_rename_does_not():
    rows = [(1, "old", y, 100) for y in (2017, 2018)] + [(1, "north", y, 90) for y in (2019, 2020)] + [(1, "south", y, 90) for y in (2019, 2020)]
    rows += [(2, "a", y, 200) for y in (2017, 2018)] + [(2, "a renamed", y, 400) for y in (2019, 2020)]          # one for one: a rename
    rows += [(3, "city", y, 300) for y in (2017, 2018)] + [(3, "rural", y, 200) for y in (2017, 2018, 2019, 2020)]   # city stops in 2019
    f = flags.unit_changes(records_of(rows), FLAT, {1: 9, 2: 9, 3: 9}, {"d1": [1], "d2": [2], "d3": [3]}, {})
    got = {(r.district_code, r.year): r.rule for r in f.itertuples()}
    assert got == {(1, 2019): "unit_change", (3, 2019): "unit_missing"}
    one = f[f["district_code"] == 1].iloc[0]
    assert (one["usual"], one["value"]) == (100, 180) and one["message"].startswith("police units old (100 cases in 2018) do not file in 2019")
    assert flags.unit_changes(records_of(rows), FLAT, {1: 9, 3: 9}, {"d1": [1], "d3": [3]}, {1: {2019}, 3: {2019}}).empty   # explained


def test_a_unit_that_moves_between_two_districts_of_one_area_breaks_each_district_but_not_the_area():
    rows = [(1, "x", y, 100) for y in YEARS] + [(1, "moving", y, 80) for y in (2017, 2018)]
    rows += [(2, "y", y, 100) for y in YEARS] + [(2, "moving", y, 80) for y in (2019, 2020, 2021, 2022)]
    groups = {"d1": [1], "d2": [2], "su_1": [1, 2]}
    f = flags.unit_changes(records_of(rows), FLAT, {1: 9, 2: 9}, groups, {})
    assert {(r.district_code, r.year, r.rule) for r in f.itertuples()} == {(1, 2019, "unit_change"), (2, 2019, "unit_change")}


def test_the_lineage_breaks_a_row_that_covers_a_district_only_in_part_and_only_for_some_years():
    edges = pd.DataFrame([{"parent_code": 1, "child_code": 2, "kind": "split", "year": 2022},             # 2 files a part before 2022
                          {"parent_code": 3, "child_code": 4, "kind": "reported_together", "year": 2020},  # part of 3 in 4's row from 2020
                          {"parent_code": 5, "child_code": 6, "kind": "reported_together", "year": 2017},  # in every year: no change
                          {"parent_code": 7, "child_code": 8, "kind": "split", "year": 2019}])             # 8 never filed before: plain split
    filed = {1: set(YEARS), 2: set(YEARS), 3: set(YEARS), 4: set(YEARS), 5: set(YEARS), 6: set(YEARS), 7: set(YEARS), 8: {2019, 2020}}
    parts = flags.partial_edges(edges, filed, YEARS)
    assert [(p["member"], p["holder"], p["year"]) for p in parts] == [(2, 1, 2022), (3, 4, 2020)]
    b = flags.lineage_breaks(edges, filed, YEARS, {1: "su_a", 2: "su_a", 3: "su_b", 4: "su_c", 9: "su_b", 10: "su_c"})
    district = {(r.district_code, r.year) for r in b.itertuples() if r.rule == "unit_change"}
    area = {(r.district_code, r.year) for r in b.itertuples() if r.rule == "area_unit_change"}
    assert district == {(1, 2022), (2, 2022), (3, 2020), (4, 2020)}
    assert area == {(3, 2020), (9, 2020), (4, 2020), (10, 2020)}                  # 1 and 2 share an area: nothing crosses it
    assert set(b["doubtful"] if "doubtful" in b else []) <= {0}
