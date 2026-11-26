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
  zero_year          every count is 0 in a district that usually files at least ZERO_MIN cases (Karaikal 2018-22):
                     a missing year written as zeros
  unit_missing       a police unit that carried at least UNIT_SHARE of the district's cases has no row this year, nothing
                     replaces it, and the total falls by at least that share beyond the state's change (Thrissur 2022,
                     without its city police)

Two more rules mark where a district's row changes what it covers, so that the years before and after are not
compared (``doubtful = 0``: the numbers are as filed, the comparison is what fails):

  unit_change        police units appear or disappear in the district's rows (a one-for-one rename does not count)
                     carrying at least UNIT_SHARE of its cases, and the total moves by at least that share beyond the
                     state's change (a Delhi-wide women's unit filed under New Delhi from 2014; Siliguri's
                     commissionerate, which covers parts of two districts, under Darjeeling from 2012). Years a
                     verified lineage edge already explains are not tested. The lineage adds its own: an edge whose
                     district is counted elsewhere in some of its years (it files a row of its own, or it is map-only)
                     means the holder's row covers a part of it only for those years, so both change at the edge's
                     year (the Rachakonda commissionerate under Yadadri Bhuvanagiri from 2017).
  area_unit_change   the same tests over an area (a stable unit: districts whose past cannot be separated), written for
                     every member; a lineage edge inside the area does not break it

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

import json

from agents import validator
from agents.loaders import NAME_KEYED_ERAS
from agents.schemas import CORE_CATEGORIES
from data_ingestion.normalize import norm

ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / "data" / "panel_flags.csv"
COLUMNS = ["district_code", "year", "rule", "category", "value", "usual", "doubtful", "message"]
COUNT_RULES = ("spike", "collapse")
WHOLE_YEAR_RULES = ("missing_year", "repeated_year", "zero_year", "unit_missing")
BREAK_RULES = ("unit_change", "area_unit_change")
ZERO_MIN = 10                 # a district that usually files this many cases does not file none
UNIT_SHARE = 0.25             # of the district's (or area's) larger total of the two years; see the note above
UNIT_MIN_CASES = 30
SPLIT, JOIN = "split", "reported_together"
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
    flags["doubtful"] = ((whole | (share >= doubt_share)) & ~flags["rule"].isin(BREAK_RULES)).astype(int)
    return flags[COLUMNS]


def zero_years(observed: pd.DataFrame) -> pd.DataFrame:
    """A district-year whose seven counts are all 0 while the district's other years have a median of ZERO_MIN or more."""
    rows = []
    d = observed[observed["district_code"].notna()]
    for code, g in d.groupby("district_code"):
        totals = g.set_index("year")["total"].astype(float)
        for year, total in totals.items():
            others = totals.drop(year)
            if total == 0 and len(others) >= 3 and others.median() >= ZERO_MIN:
                rows.append({"district_code": int(code), "year": int(year), "rule": "zero_year", "category": "", "value": 0.0,
                             "usual": float(others.median()),
                             "message": f"every count is 0, against a median of {others.median():g} cases in the district's other years"})
    return pd.DataFrame(rows, columns=[c for c in COLUMNS if c != "doubtful"])


def _active(kind: str, year: int, y: int) -> bool:
    return y < year if kind == SPLIT else y >= year


def partial_edges(edges: pd.DataFrame, filed: dict[int, set[int]], years: list[int]) -> list[dict]:
    """The verified edges that put a district in a holder's row only in part, or only for some years, while the district
    is also counted elsewhere (it files a row of its own in one of the edge's years, or it is map-only): each as
    member, holder, kind, year, and whether the member files. ``edges``: parent_code, child_code, kind, year (split: the
    child sits in the parent's row before the year; reported_together: the parent sits in the child's row from it)."""
    out = []
    for e in edges.itertuples(index=False):
        if pd.isna(e.year):
            continue
        t, kind = int(e.year), e.kind
        member, holder = (int(e.child_code), int(e.parent_code)) if kind == SPLIT else (int(e.parent_code), int(e.child_code))
        active = [y for y in years if _active(kind, t, y)]
        own = filed.get(member, set())
        if (not own or any(y in own for y in active)) and 0 < len(active) < len(years):
            out.append({"member": member, "holder": holder, "kind": kind, "year": t, "files": bool(own)})
    return out


def lineage_breaks(edges: pd.DataFrame, filed: dict[int, set[int]], years: list[int], area_of: dict[int, str]) -> pd.DataFrame:
    """Breaks the verified lineage implies: an edge whose district is counted elsewhere in some of the edge's years
    (partial_edges) changes, at the edge's year, what the holder's row covers, and what the district's own row covers
    when it files."""
    rows = []
    for pe in partial_edges(edges, filed, years):
        t, kind, member, holder, own = pe["year"], pe["kind"], pe["member"], pe["holder"], pe["files"]
        what = (f"until {t - 1} part of district {member}'s land is in district {holder}'s row" if kind == SPLIT
                else f"from {t} part of district {member}'s land is in district {holder}'s row")
        for code in (member, holder) if own else (holder,):
            rows.append({"district_code": code, "year": t, "rule": "unit_change", "category": "", "value": None, "usual": None,
                         "message": f"lineage ({kind} {t}): {what}"})
        a, b = area_of.get(member), area_of.get(holder)
        if a is not None and b is not None and a != b:
            for code in sorted(c for c, u in area_of.items() if u in (a, b)):
                rows.append({"district_code": code, "year": t, "rule": "area_unit_change", "category": "", "value": None,
                             "usual": None, "message": f"lineage ({kind} {t}): the edge between districts {holder} and {member} "
                                                       "crosses the area's border"})
    return pd.DataFrame(rows, columns=[c for c in COLUMNS if c != "doubtful"])


def unit_changes(records: pd.DataFrame, state_totals: dict[tuple[int, int], float], state_of: dict[int, int],
                 groups: dict[str, list[int]], explained: dict[int, set[int]]) -> pd.DataFrame:
    """Police units that appear or disappear in a district's rows, or an area's, while its total moves away from its
    state's change. ``groups``: 'd<code>' -> [code] for districts, unit id -> members for areas; ``explained``: the
    district-years a verified lineage edge already accounts for."""
    rec = records[records["district_code"].notna()].copy()
    rec["district_code"] = rec["district_code"].astype(int)
    named = [c if isinstance(c, str) and c.strip() else d for c, d in zip(rec["registration_circle"], rec["district"])]
    rec["unit"] = [f"{code}|{norm(n)}" for code, n in zip(rec["district_code"], named)]     # the state's name plays no part
    rec["family"] = ["name" if e in NAME_KEYED_ERAS else "code" for e in rec["era"]]        # keys compare within a family only
    rec["total"] = rec[list(CORE_CATEGORIES)].sum(axis=1)
    # every unit name that first files in a year under some district, by state: a unit that stops in one district and
    # starts in another the same year has moved, it is not missing
    first_seen: dict[tuple[int, int], set[str]] = {}
    for code, g in rec.groupby("district_code"):
        seen: set[str] = set()
        for y in sorted(g["year"].unique()):
            now = set(g.loc[g["year"] == y, "unit"])
            if seen:
                first_seen.setdefault((state_of.get(int(code)), int(y)), set()).update(k.split("|", 1)[1] for k in now - seen)
            seen = now
    rows = []
    for gid, members in groups.items():
        g = rec[rec["district_code"].isin(members)]
        if g.empty:
            continue
        largest = int(g.groupby("district_code")["total"].sum().idxmax())
        state = state_of.get(largest)
        by_year = {int(y): gy.groupby("unit")["total"].sum().to_dict() for y, gy in g.groupby("year")}
        family = {int(y): set(gy["family"]) for y, gy in g.groupby("year")}
        for y in sorted(by_year):
            if y - 1 not in by_year or family[y] != family[y - 1] or any(y in explained.get(m, ()) for m in members):
                continue
            before, now = by_year[y - 1], by_year[y]
            stopped, started = [k for k in before if k not in now], [k for k in now if k not in before]
            if len(stopped) == 1 and len(started) == 1:
                continue                                                  # a rename: the same unit under a new spelling
            out_cases, in_cases = sum(before[k] for k in stopped), sum(now[k] for k in started)
            t0, t1 = float(sum(before.values())), float(sum(now.values()))
            base = max(t0, t1)
            s0, s1 = state_totals.get((state, y - 1)), state_totals.get((state, y))
            beyond = t1 - (s1 / s0 if s0 and s1 else 1.0) * t0
            moved = max(out_cases, in_cases)
            if min(moved, abs(beyond)) < max(UNIT_SHARE * base, UNIT_MIN_CASES):
                continue
            names = lambda ks: ", ".join(sorted(k.split("|", 1)[1] for k in ks)) or "none"          # noqa: E731
            moved_away = {k.split("|", 1)[1] for k in stopped} & first_seen.get((state, y), set())
            missing = gid.startswith("d") and in_cases < 0.1 * out_cases and beyond < 0 and not moved_away
            rule = "unit_missing" if missing else "unit_change" if gid.startswith("d") else "area_unit_change"
            message = (f"police units {names(stopped)} ({out_cases:,.0f} cases in {y - 1}) do not file in {y}; units "
                       f"{names(started)} first file ({in_cases:,.0f}); the {'district' if gid.startswith('d') else 'area'}'s "
                       f"total goes {t0:,.0f} -> {t1:,.0f}, {beyond:+,.0f} beyond its state's change")
            for code in members:
                rows.append({"district_code": int(code), "year": y, "rule": rule, "category": "", "value": t1,
                             "usual": t0, "message": message})
    return pd.DataFrame(rows, columns=[c for c in COLUMNS if c != "doubtful"])


def compute(records: pd.DataFrame, observed: pd.DataFrame, rebased: pd.DataFrame, edges: pd.DataFrame | None = None,
            units: list[dict] | None = None) -> pd.DataFrame:
    """Every flag. ``rebased`` needs district_code and year (and state_code and total for the police-unit rules);
    ``edges`` the verified split and reported_together edges; ``units`` the stable units."""
    edges = edges if edges is not None else pd.DataFrame(columns=["parent_code", "child_code", "kind", "year"])
    parts = [count_flags(records), missing_years(rebased), repeated_years(records), zero_years(observed)]
    if {"state_code", "total"} <= set(rebased.columns) and len(rebased):
        filed_obs = observed[observed["district_code"].notna()]
        filed = {int(c): {int(y) for y in g["year"]} for c, g in filed_obs.groupby("district_code")}
        years = sorted(int(y) for y in rebased["year"].unique())
        area_of = {int(m): u["unit_id"] for u in (units or []) if len(u["members"]) > 1 for m in u["members"]}
        explained: dict[int, set[int]] = {}
        for e in edges.itertuples(index=False):
            if not pd.isna(e.year):
                for c in (int(e.parent_code), int(e.child_code)):
                    explained.setdefault(c, set()).add(int(e.year))
        d = rebased[rebased["district_code"].notna()]
        state_of = {int(c): int(s) for c, s in zip(d["district_code"], d["state_code"])}
        state_totals = {(int(s), int(y)): float(t) for (s, y), t in rebased.groupby(["state_code", "year"])["total"].sum().items()}
        groups = {f"d{c}": [c] for c in sorted(filed)}
        groups.update({u["unit_id"]: [int(m) for m in u["members"]] for u in (units or []) if len(u["members"]) > 1})
        parts += [lineage_breaks(edges, filed, years, area_of), unit_changes(records, state_totals, state_of, groups, explained)]
    parts = [f for f in parts if len(f)]
    flags = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=[c for c in COLUMNS if c != "doubtful"])
    for c in ("value", "usual"):                                  # empty for a whole-year rule
        flags[c] = pd.to_numeric(flags[c], errors="coerce")
    filed = observed[observed["district_code"].notna()]
    totals = {(int(c), int(y)): float(t) for c, y, t in zip(filed["district_code"], filed["year"], filed["total"])}
    flags = mark_doubtful(flags, totals)
    return flags.sort_values(["district_code", "year", "rule", "category", "message"], kind="stable").reset_index(drop=True)


def build_flags(conn, path: Path | None = None, units_path: Path | None = None) -> dict:
    """The orchestrator's step, after the panels and re-basing: records + panel_observed + panel_rebased + the verified
    lineage + the stable units (``units_path``, as re-basing wrote them) -> the flags file."""
    def table(sql: str, columns: list[str]) -> pd.DataFrame:
        return pd.DataFrame([tuple(r) for r in conn.execute(sql)], columns=columns)

    observed = table("SELECT district_code, year, total FROM panel_observed", ["district_code", "year", "total"])
    rebased = table("SELECT state_code, district_code, year, total FROM panel_rebased", ["state_code", "district_code", "year", "total"])
    edges = table("SELECT parent_code, child_code, kind, year FROM district_lineage WHERE verified = 1 AND kind IN (?, ?)"
                  .replace("?, ?", f"'{SPLIT}', '{JOIN}'"), ["parent_code", "child_code", "kind", "year"])
    units = json.loads(Path(units_path).read_text(encoding="utf-8"))["units"] if units_path and Path(units_path).exists() else []
    flags = compute(validator.load_records(conn), observed, rebased, edges, units)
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


def breaks(flags: pd.DataFrame, rule: str = "unit_change") -> dict[int, set[int]]:
    """District code -> the years its rows change what they cover (``unit_change``), or its area's do
    (``area_unit_change``): no comparison spans such a year at that scope."""
    out: dict[int, set[int]] = {}
    for code, year in flags.loc[flags["rule"] == rule, ["district_code", "year"]].drop_duplicates().itertuples(index=False):
        out.setdefault(int(code), set()).add(int(year))
    return out


def doubtful_years(flags: pd.DataFrame) -> dict[int, set[int]]:
    """District code -> the years no percentage should be worked out from."""
    out: dict[int, set[int]] = {}
    for code, year in flags.loc[flags["doubtful"].astype(int) == 1, ["district_code", "year"]].drop_duplicates().itertuples(index=False):
        out.setdefault(int(code), set()).add(int(year))
    return out
