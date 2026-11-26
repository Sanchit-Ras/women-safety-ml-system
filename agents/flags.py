"""District-years the files themselves give reason to doubt: ``data/panel_flags.csv``, rebuilt on every build.

The validator marks records, and until this module nothing downstream read the marks: a year in which NCRB's file
has 0 for a district's largest offence was still the start of a percentage on the site. Here the marks become facts
about a district and a year, which is what the site compares, next to two rules that need the whole panel:

  spike / collapse   the validator's rule, unchanged (a count more than ten times, or less than a tenth of, that
                     police unit's usual): one line per record and category, with the count and the unit's usual
  missing_year       the district has numbers in other years and none in this one (Gaya 2015): the row is simply
                     absent from NCRB's file, and no lineage fact says it was counted inside another district
  repeated_year      nearly every police unit of the state files exactly the seven numbers of the year before
                     (West Bengal 2019): the year is a copy, not a count

``doubtful = 1`` marks a district-year no percentage should be worked out from: every missing or repeated year, and
a spike or collapse year when the cases in question are at least DOUBT_SHARE of the district's total that year. The
cases in question are the distance between the count and the unit's usual; for a collapse they are also added to
the total first, because they are missing from it (0 filed against a usual 600, in a year whose total is 1,000,
puts 600 of 1,600 in question). DOUBT_SHARE is the smallest step of the site's colour scale: less than that cannot move a district
from one colour to the next, so a small unit's odd year does not blank a large district.

A flag never changes a count, and this file is derived: it is rewritten from the records on every build, and the
gate fails when the committed copy differs from a rebuild.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from agents import validator
from agents.schemas import CORE_CATEGORIES

ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / "data" / "panel_flags.csv"
COLUMNS = ["district_code", "year", "rule", "category", "value", "usual", "doubtful", "message"]
COUNT_RULES = ("spike", "collapse")
WHOLE_YEAR_RULES = ("missing_year", "repeated_year")
DOUBT_SHARE = 0.10            # of the district's total that year; see the note above
REPEAT_MIN_CASES = 10         # a unit with fewer cases can file the same small numbers twice by chance
REPEAT_MIN_UNITS = 3
REPEAT_SHARE = 0.9            # of the state's units with REPEAT_MIN_CASES: this many identical rows is a copy


def count_flags(records: pd.DataFrame) -> pd.DataFrame:
    """The validator's spikes and collapses, one row per record and category, for records placed on a district."""
    by_id = records.set_index("id")
    rows = []
    for record_id, found in validator.spikes(records).items():
        r = by_id.loc[record_id]
        if pd.isna(r["district_code"]):
            continue                                              # a state's unallocated bucket: no district to flag
        unit = r["registration_circle"] if isinstance(r["registration_circle"], str) and r["registration_circle"].strip() else r["district"]
        for v in found:
            rows.append({"district_code": int(r["district_code"]), "year": int(r["year"]), "rule": v["rule"], "category": v["field"],
                         "value": float(v["value"]), "usual": float(v["usual"]), "message": f"police unit {unit}: {v['message']}"})
    return pd.DataFrame(rows, columns=[c for c in COLUMNS if c != "doubtful"])


def missing_years(rebased: pd.DataFrame) -> pd.DataFrame:
    """A district with a row in other years of the re-based panel and none in this one. Re-basing already gave
    every district the years it was counted inside another, so what is left is absent from the files."""
    d = rebased[rebased["district_code"].notna()]
    years = sorted(int(y) for y in d["year"].unique())
    rows = []
    for code, g in d.groupby("district_code"):
        have = {int(y) for y in g["year"]}
        for y in years:
            if y not in have:
                rows.append({"district_code": int(code), "year": y, "rule": "missing_year", "category": "", "value": None, "usual": None,
                             "message": "no row in the file for this year, and no lineage fact places it inside another district"})
    return pd.DataFrame(rows, columns=[c for c in COLUMNS if c != "doubtful"])


def repeated_years(records: pd.DataFrame) -> pd.DataFrame:
    """A state and year in which at least REPEAT_SHARE of the police units with REPEAT_MIN_CASES file exactly the seven
    numbers they filed the year before. Every district of that state is flagged for that year."""
    cats = list(CORE_CATEGORIES)
    units = records.assign(unit=validator.unit_key(records)).groupby(["state_code", "unit", "year"])[cats].sum()
    rows = []
    for state, g in units.groupby(level="state_code"):
        by_year = {int(y): gy.droplevel(["state_code", "year"]) for y, gy in g.groupby(level="year")}
        for y in sorted(by_year):
            if y - 1 not in by_year:
                continue
            now, before = by_year[y], by_year[y - 1]
            busy = now.index[now.sum(axis=1) >= REPEAT_MIN_CASES].intersection(before.index)
            if len(busy) < REPEAT_MIN_UNITS:
                continue
            same = int((now.loc[busy].to_numpy() == before.loc[busy].to_numpy()).all(axis=1).sum())
            if same < REPEAT_SHARE * len(busy):
                continue
            here = records[(records["state_code"] == state) & (records["year"] == y) & records["district_code"].notna()]
            for code in sorted({int(c) for c in here["district_code"]}):
                rows.append({"district_code": code, "year": y, "rule": "repeated_year", "category": "", "value": None, "usual": None,
                             "message": f"{same} of the state's {len(busy)} police units with {REPEAT_MIN_CASES}+ cases file exactly their {y - 1} numbers"})
    return pd.DataFrame(rows, columns=[c for c in COLUMNS if c != "doubtful"])


def mark_doubtful(flags: pd.DataFrame, totals: dict[tuple[int, int], float], doubt_share: float = DOUBT_SHARE) -> pd.DataFrame:
    """Add ``doubtful`` (0/1), the same for every row of a district-year; ``totals`` is the district's filed total per
    (district code, year). See the module note for the arithmetic."""
    flags = flags.copy()
    if flags.empty:
        return flags.assign(doubtful=pd.Series(dtype=int))[COLUMNS]
    gap = (flags["value"] - flags["usual"]).abs().where(flags["rule"].isin(COUNT_RULES), 0.0)
    flags["_short"] = gap.where(flags["rule"] == "collapse", 0.0)
    flags["_gap"] = gap
    by = flags.groupby(["district_code", "year"])
    short, in_question = by["_short"].transform("sum"), by["_gap"].transform("sum")
    whole = by["rule"].transform(lambda s: s.isin(WHOLE_YEAR_RULES).any()).astype(bool)
    total = pd.Series([float(totals.get((int(c), int(y)), 0.0)) for c, y in zip(flags["district_code"], flags["year"])], index=flags.index)
    share = in_question / (total + short).clip(lower=1.0)
    flags["doubtful"] = (whole | (share >= doubt_share)).astype(int)
    return flags[COLUMNS]


def compute(records: pd.DataFrame, observed: pd.DataFrame, rebased: pd.DataFrame) -> pd.DataFrame:
    parts = [f for f in (count_flags(records), missing_years(rebased), repeated_years(records)) if len(f)]
    flags = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=[c for c in COLUMNS if c != "doubtful"])
    for c in ("value", "usual"):                                  # empty for a whole-year rule
        flags[c] = pd.to_numeric(flags[c], errors="coerce")
    filed = observed[observed["district_code"].notna()]
    totals = {(int(c), int(y)): float(t) for c, y, t in zip(filed["district_code"], filed["year"], filed["total"])}
    flags = mark_doubtful(flags, totals)
    return flags.sort_values(["district_code", "year", "rule", "category", "message"], kind="stable").reset_index(drop=True)


def build_flags(conn, path: Path | None = None) -> dict:
    """The orchestrator's step, after the panels: records + panel_observed + panel_rebased -> the flags file."""
    def table(name: str, columns: list[str]) -> pd.DataFrame:
        return pd.DataFrame([tuple(r) for r in conn.execute(f"SELECT {', '.join(columns)} FROM {name}")], columns=columns)

    observed = table("panel_observed", ["district_code", "year", "total"])
    rebased = table("panel_rebased", ["district_code", "year"])
    flags = compute(validator.load_records(conn), observed, rebased)
    path = Path(path or PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    flags.to_csv(path, index=False, float_format="%.10g", lineterminator="\n")
    years = flags.drop_duplicates(["district_code", "year"])
    return {"rows": int(len(flags)), "by_rule": {k: int(v) for k, v in flags["rule"].value_counts().sort_index().items()},
            "district_years": int(len(years)), "doubtful_district_years": int(years["doubtful"].sum()) if len(years) else 0,
            "file": str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)}


def read(path: Path = PATH) -> pd.DataFrame:
    """The flags file; an empty table when there is none (a panel built before this step existed)."""
    if not Path(path).exists():
        return pd.DataFrame(columns=COLUMNS)
    return pd.read_csv(path, keep_default_na=False, na_values={"value": [""], "usual": [""]})


def doubtful_years(flags: pd.DataFrame) -> dict[int, set[int]]:
    """District code -> the years no percentage should be worked out from."""
    out: dict[int, set[int]] = {}
    for code, year in flags.loc[flags["doubtful"].astype(int) == 1, ["district_code", "year"]].drop_duplicates().itertuples(index=False):
        out.setdefault(int(code), set()).add(int(year))
    return out
