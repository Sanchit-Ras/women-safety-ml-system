"""Batch scoring for the live app. Run once whenever the data or the bake-off changes; the API only reads the result.

Writes four files, all committed:
  backend/artifacts/app_data.json      every district's measured numbers, plain-language summary and notes, the watch
                                       list for the year after the data, and the model card the app shows (copied from
                                       the latest bake-off report)
  frontend/public/districts.geojson    today's district map, simplified for the browser, one shape per LGD code
  frontend/public/data/district_crimes_against_women.csv
                                       the re-based panel as one plain table, for anyone to download
  frontend/public/snapshot.json        the API's own answers, saved once, so the site draws at once instead of waiting
                                       for the free server to wake up (backend/tests check it still equals the API)

The summary: how a district's reported cases changed over all the years and since 2017 (WINDOWS), each beside its
state's and India's change over the same years, its rank in its state, and its most common offence. Worked out here,
once, so the API and the site only display it. No percentage rests on a year the files give reason to doubt
(data/panel_flags.csv, written by agents.flags): a comparison starts from the next good year, or is not made, and the
district's notes say which year and why.

The watch list: the ranking method the bake-off's contest chose (every single model and the one-line rule "fell the
most last year", within size groups, on the validation years) is trained on every usable window, then scores each
stable unit's window for the next year. Units with fewer than bakeoff.RANK_MIN_CASES cases are not ranked. The top
WATCH_SHARE of each size group are on the list; a district's status is its unit's, because a unit is the smallest group
whose past is real. Why batch and not per request: the data changes once a year, and the API then needs no model.

    python -m ml.export_app
"""
from __future__ import annotations

import json
import re
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
from shapely.geometry import MultiPolygon, Polygon, mapping, shape
from shapely.geometry.polygon import orient
from shapely.ops import unary_union

from agents import flags as panel_flags
from agents.schemas import CORE_CATEGORIES
from ml import bakeoff
from ml import panel as unit_panel

ROOT = Path(__file__).resolve().parents[1]
APP_DATA = ROOT / "backend" / "artifacts" / "app_data.json"
MAP_OUT = ROOT / "frontend" / "public" / "districts.geojson"
DATASET = ROOT / "frontend" / "public" / "data" / "district_crimes_against_women.csv"
REGISTRY = ROOT / "data" / "registry.json"
REFERENCE = ROOT / "data" / "reference" / "ncrb_published_national.csv"     # NCRB's own national figures
LGD = ROOT / "data" / "lgd_districts.csv"
WATCH_SHARE = 0.10
# The comparisons each district gets: name -> (first year, None for the data's first; the bounds between the map's
# colour bands). "long" spans all 22 years, in which India's total rose 218%, so its bands are wider. "recent" starts in
# 2017, when NCRB's district file began to carry today's district codes: almost every district has numbers as filed in
# every year since, and the window starts after the 2013 change in the law.
WINDOWS = {"long": (None, (-0.10, 0.50, 1.50, 3.00)), "recent": (2017, (-0.10, 0.10, 0.50))}
MIN_CASES = 30            # below this many cases in the first year, a percentage turns on a handful of cases
FEW_CASES = "too few cases"
MAP_TOLERANCE = 0.01      # degrees (about 1 km): enough detail for a country-wide map
MAP_GRID = 0.001          # coordinates snapped to 3 decimals
CATEGORY_LABELS = {"rape": "Rape", "kidnapping_abduction": "Kidnapping and abduction", "dowry_deaths": "Dowry deaths",
                   "assault_on_women": "Assault on women (outraging modesty)", "insult_to_modesty": "Insult to the modesty of women",
                   "cruelty_by_husband": "Cruelty by husband or relatives", "importation_of_girls": "Importation of girls"}


def latest_bakeoff(reports_dir: Path = bakeoff.REPORTS) -> tuple[Path, dict]:
    files = sorted(reports_dir.glob("*_bakeoff.json"))
    if not files:
        raise FileNotFoundError(f"no bake-off report in {reports_dir}: run python -m ml.bakeoff first")
    return files[-1], json.loads(files[-1].read_text(encoding="utf-8"))


def score_next(panel: pd.DataFrame, neighbours: dict[str, list[str]], ranker: str, settings: dict, groups: int = 1,
               share: float = WATCH_SHARE, min_cases: int = bakeoff.RANK_MIN_CASES) -> tuple[pd.DataFrame, dict, list[str]]:
    """Train ``ranker`` (bakeoff.rank_scores; the classifier labels the top tenth within ``groups`` size groups) on every
    usable labelled window of a unit with at least ``min_cases`` cases, and score each such unit's window for the year
    after the data. Units are split into the same number of size groups by their latest year's cases; the top ``share``
    of each group (at least one) are watched. Returns the scored rows, each with its group, its rank in the group and
    the group's size range, the training facts, and the units left out for having too few cases."""
    rows = bakeoff.usable(bakeoff.windows(panel, neighbours, include_next=True))
    train = rows[rows["y"].notna() & (rows["count_prev"] >= min_cases)].reset_index(drop=True)
    every_next = rows[rows["y"].isna()].reset_index(drop=True)
    nxt = every_next[every_next["count_prev"] >= min_cases].reset_index(drop=True)
    small = sorted(set(every_next["unit_id"]) - set(nxt["unit_id"]))
    nxt = nxt.assign(score=bakeoff.rank_scores(ranker, train, nxt, settings, groups), group=bakeoff.size_groups(nxt, groups) + 1)
    nxt = nxt.sort_values(["score", "unit_id"], ascending=[False, True], kind="stable").reset_index(drop=True)
    nxt["rank"] = nxt.groupby("group").cumcount() + 1
    size = nxt.groupby("group")["unit_id"].transform("size")
    nxt["group_size"] = size
    nxt["watch"] = nxt["rank"] <= np.maximum(1, np.ceil(share * size))
    nxt["group_min"] = nxt.groupby("group")["count_prev"].transform("min")
    nxt["group_max"] = nxt.groupby("group")["count_prev"].transform("max")
    facts = {"trained_windows": int(len(train)), "trained_label_years": [int(train["label_year"].min()), int(train["label_year"].max())],
             "units_scored": int(len(nxt)), "units_watched": int(nxt["watch"].sum()), "size_groups": int(groups),
             "units_too_few_cases": len(small), "min_cases": int(min_cases)}
    cols = ["unit_id", "label_year", "score", "group", "rank", "group_size", "group_min", "group_max", "watch", "count_prev", "lag_1"]
    return nxt[cols], facts, small


def names() -> tuple[dict[int, dict], dict[int, str]]:
    """District code -> name and state code, and state code -> name: the registry's spelling where it has one (the
    names the pipeline uses), the LGD list for districts that are only on the map."""
    reg = json.loads(REGISTRY.read_text(encoding="utf-8"))
    states = {int(s["state_code"]): s["name"] for s in reg["states"]}
    dists = {int(d["district_code"]): {"name": d["name"], "state_code": int(d["state_code"])} for d in reg["districts"]}
    for r in pd.read_csv(LGD).itertuples(index=False):
        code = int(r.district_code)
        if code and code not in dists:
            dists[code] = {"name": r.name, "state_code": int(r.state_code)}
        states.setdefault(int(r.state_code), str(r.state_name).title())
    return dists, states


FILED, ADJUSTED, ESTIMATED = 0, 1, 2      # the third value of a series point: how that year's number came about
HOW_COUNTED = {FILED: "filed", ADJUSTED: "adjusted", ESTIMATED: "estimated"}


def kind_of(basis: str) -> int:
    return FILED if basis == "observed" else ADJUSTED if basis == "remainder" else ESTIMATED


def change_of(before: float, after: float) -> float | None:
    return None if not before else round((after - before) / before, 4)


def band_labels(bounds: tuple[float, ...]) -> list[str]:
    """(-0.1, 0.1, 0.5) -> ['down more than 10%', '-10% to +10%', '+10% to +50%', 'up 50% or more']: each band's name
    says its range, so an answer from the API reads on its own."""
    sign = lambda x: f"{x:+.0%}"                                                              # noqa: E731
    return [f"down more than {abs(bounds[0]):.0%}", *(f"{sign(a)} to {sign(b)}" for a, b in zip(bounds, bounds[1:])),
            f"up {bounds[-1]:.0%} or more"]


def band_of(change: float | None, from_total: float, bounds: tuple[float, ...], min_cases: int = MIN_CASES) -> str:
    """The band a change falls in, by its range; FEW_CASES when the first year had too few cases for a fair percentage."""
    if change is None or from_total < min_cases:
        return FEW_CASES
    labels = band_labels(bounds)
    return next((label for label, below in zip(labels, bounds) if change < below), labels[-1])


def summaries(rebased: pd.DataFrame, units: dict[str, list[int]], windows: dict = WINDOWS,
              min_cases: int = MIN_CASES, doubt: dict[int, set[int]] | None = None, breaks: dict[int, set[int]] | None = None,
              area_breaks: dict[int, set[int]] | None = None, crossing: dict[str, set[int]] | None = None,
              quiet: set[int] | None = None) -> tuple[dict[int, dict], dict]:
    """The plain-language facts the site shows for each district with numbers:
      one per window (WINDOWS: all the years, and since 2017)
             reported cases in the window's first and in the latest year, and the change, beside its state's and
             India's change over the same years. Its own numbers when both years are as filed; otherwise those of its
             unit (the districts whose past cannot be separated: their combined numbers are real in every year), scope
             'area'; otherwise its own numbers from the first later year it was counted as it is today, beside its
             state's and India's change over those same, shorter years. None when there is no such pair of years.
             ``doubt`` (district code -> years, from agents.flags) names the years no percentage may rest on: such a
             year is skipped as a district's own first or last year, and an area is not used when any member's first
             or last year is in doubt. ``breaks`` (district -> years its rows change what they cover: police units, or
             a lineage edge that covers it only in part) are never spanned at district scope: such a comparison starts
             at the last break instead. ``area_breaks`` are the same for an area, and ``crossing`` (unit id -> years in
             which an estimated piece crosses the area's border) keeps an area out of a year whose total is not what
             its members filed. 'begins' says why a comparison starts where it does: 'window' (the window's own first
             year), 'borders' (the first year counted with today's borders), 'doubt' (the window's first year was
             filed, but is in doubt) or 'units' (its police units changed in between).
      rank   its place in its state by reported cases in the latest year: counts, not rates; None when that year is in
             doubt or the district is in ``quiet`` (its latest row holds part of another district, or part of it is
             counted under another)
      top    its most common offence in the latest year as a share of its cases, beside the same share for its state;
             None when rank is
    A state's change rests on at least ``min_cases`` cases in its first year, or is None.
    Also returns each window's settings with India's and each state's change, and India's total in every year (the
    site's first chart)."""
    first_year, end = int(rebased["year"].min()), int(rebased["year"].max())
    starts = {name: start or first_year for name, (start, _bounds) in windows.items()}
    state_rows = {int(s): rows for s, rows in rebased.groupby("state_code")}

    def totals(rows: pd.DataFrame, since: int) -> tuple[float, float]:
        return tuple(float(rows.loc[rows["year"] == y, "total"].sum()) for y in (since, end))

    def fair(before: float, after: float) -> float | None:
        return change_of(before, after) if before >= min_cases else None

    def trend(rows: pd.DataFrame, since: int) -> dict:
        before, after = totals(rows, since)
        return {"from_total": round(before, 1), "to_total": round(after, 1), "change": fair(before, after)}

    india = {name: trend(rebased, s) for name, s in starts.items()}
    states = {name: {st: trend(rows, s) for st, rows in state_rows.items()} for name, s in starts.items()}
    dist = rebased[rebased["district_code"].notna()].assign(district_code=lambda d: d["district_code"].astype(int),
                                                           kind=lambda d: d["share_basis"].map(kind_of))
    at = {int(y): rows.set_index("district_code") for y, rows in dist.groupby("year")}
    last = at[end]
    state_last = rebased[rebased["year"] == end].groupby("state_code")[[*CORE_CATEGORIES, "total"]].sum()
    unit_of = {m: u for u, ms in units.items() for m in ms}

    doubt, breaks, area_breaks, crossing, quiet = doubt or {}, breaks or {}, area_breaks or {}, crossing or {}, quiet or set()

    def spans(years: set[int], since: int) -> bool:
        return any(since < y <= end for y in years)

    def compare(name: str, code: int, rows: pd.DataFrame, state: int, members: list[int]) -> dict | None:
        start, bounds = starts[name], windows[name][1]
        first = at[start]
        as_filed = set(rows.loc[rows["kind"] == FILED, "year"])
        filed = as_filed - doubt.get(code, set())                               # the years a percentage may rest on
        cut = max((y for y in breaks.get(code, ()) if start < y <= end), default=None)   # its rows changed what they cover
        later = sorted(y for y in filed if start < y < end and (cut is None or y >= cut))
        since, begins = start, "window"
        if {start, end} <= filed and cut is None:
            scope = "district"
            before, after = float(first.at[code, "total"]), float(last.at[code, "total"])
        elif (len(members) > 1 and first.index.isin(members).any() and last.index.isin(members).any()
              and not any(y in doubt.get(m, ()) for m in members for y in (start, end))
              and not any(spans(area_breaks.get(m, set()), start) for m in members)
              and not crossing.get(unit_of.get(code), set()) & {start, end}):
            scope = "area"
            before, after = (float(f.loc[f.index.isin(members), "total"].sum()) for f in (first, last))
        elif end in filed and later:
            scope, since = "district", later[0]
            begins = "borders" if start not in as_filed else "doubt" if start in doubt.get(code, ()) else "units"
            before, after = totals(rows, since)
        else:
            return None
        change = change_of(before, after)
        return {"scope": scope, "from_year": since, "to_year": end, "begins": begins, "from_total": round(before, 1),
                "to_total": round(after, 1), "change": change, "band": band_of(change, before, bounds, min_cases),
                "state_change": states[name][state]["change"] if since == start else fair(*totals(state_rows[state], since)),
                "india_change": india[name]["change"] if since == start else fair(*totals(rebased, since))}

    out = {}
    for code, rows in dist.groupby("district_code"):
        state = int(rows["state_code"].iloc[-1])
        members = units.get(unit_of.get(code), [code])
        facts = {name: compare(name, code, rows, state, members) for name in windows}
        rank = top = None
        if code in last.index and end not in doubt.get(code, ()) and code not in quiet:
            peers = last[last["state_code"] == state]
            rank = {"year": end, "rank": int((peers["total"] > last.at[code, "total"]).sum()) + 1, "of": int(len(peers))}
            row = last.loc[code]
            if row["total"] > 0:
                cat = max(CORE_CATEGORIES, key=lambda c: row[c])          # the first of equals, in the categories' order
                s = state_last.loc[state]
                top = {"category": cat, "share": round(float(row[cat] / row["total"]), 4),
                       "state_share": round(float(s[cat] / s["total"]), 4) if s["total"] else None}
        out[int(code)] = {**facts, "rank": rank, "top": top}
    per_year = rebased.groupby("year")["total"].sum()
    meta = {"trends": {name: {"from_year": starts[name], "to_year": end, "min_cases": min_cases, "few_cases": FEW_CASES,
                              "bands": [{"label": label, "below": below} for label, below in
                                        zip(band_labels(bounds), [*bounds, None])],
                              "india": india[name], "states": {str(s): v for s, v in sorted(states[name].items())}}
                       for name, (_start, bounds) in windows.items()},
            "india_series": [[int(y), round(float(t), 1), FILED] for y, t in per_year.items()]}
    return out, meta


def dataset(rebased: pd.DataFrame, dist_names: dict[int, dict], state_names: dict[int, str],
            doubt: dict[int, set[int]] | None = None) -> pd.DataFrame:
    """The re-based panel as one plain table to download: a row per district and year, the seven offence categories
    that exist in every year's files, their total, how that year's numbers came about, and whether the files give
    reason to doubt them (``doubt``, from agents.flags: a filed or adjusted row answers for its own district, an
    estimated row for the district whose row it is a share of). Rows of reporting units that belong to no district
    (a few state-level units before 2016) are left out."""
    d = rebased[rebased["district_code"].notna()]
    codes, states = d["district_code"].astype(int), d["state_code"].astype(int)
    rests_on = d["holder_code"].fillna(d["district_code"]).astype(int) if "holder_code" in d.columns else codes
    in_doubt = ["yes" if int(y) in (doubt or {}).get(int(c), ()) else "no" for c, y in zip(rests_on, d["year"])]
    out = pd.DataFrame({"state_code": states, "state": states.map(lambda c: state_names.get(c, str(c))),
                        "district_code": codes, "district": codes.map(lambda c: dist_names.get(c, {}).get("name", str(c))),
                        "year": d["year"].astype(int), **{c: d[c].round(1) for c in CORE_CATEGORIES},
                        "total": d[list(CORE_CATEGORIES)].round(1).sum(axis=1).round(1),                 # adds up its own columns
                        "how_counted": d["share_basis"].map(lambda b: HOW_COUNTED[kind_of(b)]), "in_doubt": in_doubt})
    return out.sort_values(["state", "district", "district_code", "year"], kind="stable").reset_index(drop=True)


def crossing_years(pieces: pd.DataFrame | None, units: dict[str, list[int]]) -> dict[str, set[int]]:
    """Unit id -> the years in which an estimated piece moves between one of its members and a district outside it:
    in those years the area's total is not what its members filed (data/rebased_pieces.csv)."""
    out: dict[str, set[int]] = {}
    if pieces is None or not len(pieces):
        return out
    for uid, members in units.items():
        if len(members) < 2:
            continue
        inside_m, inside_h = pieces["member_code"].isin(members), pieces["holder_code"].isin(members)
        cross = pieces[(inside_m != inside_h) & (pieces["amount"] > 0)]
        out[uid] = {int(y) for y in cross["year"]}
    return out


def write_snapshot() -> Path:
    """The API's own answers for every page of the site, asked in process and saved as one static file. The backend
    decides the shape (backend/app/snapshot.py); its tests fail if the committed file no longer equals the API."""
    sys.path.insert(0, str(ROOT / "backend"))
    from app import snapshot                                                   # the backend's package, imported only here
    snapshot.write()
    return snapshot.PATH


def doubt_note(rows: pd.DataFrame, year: int, who: str = "this district") -> str:
    """One doubtful district-year in plain words, from its lines of the flags file (agents.flags)."""
    rules = set(rows["rule"])
    if "missing_year" in rules:
        return f"NCRB's file has no row for {who} in {year}, so there is no number for that year."
    if "repeated_year" in rules:
        return (f"NCRB's file repeats the {year - 1} numbers in {year} for every district of the state, so {year} is a copy, "
                "not a count of its own.")
    if "zero_year" in rules:
        usual = float(rows.loc[rows["rule"] == "zero_year", "usual"].iloc[0])
        return (f"NCRB's file has every count at 0 for {who} in {year}, against about {usual:,.0f} cases in its other years, so "
                f"{year} is treated as missing.")
    if "unit_missing" in rules:
        r = rows[rows["rule"] == "unit_missing"].iloc[0]
        units = UNIT_NAMES.search(r["message"])
        named = f" ({units.group(1)}, {units.group(2)} cases the year before)" if units else ""
        return (f"In {year} NCRB's file has no row for one of {'its' if who == 'this district' else who + chr(39) + 's'} police "
                f"units{named}, so the {year} total ({r['value']:,.0f}, against {r['usual']:,.0f} in {year - 1}) is incomplete. "
                "No change is worked out from that year.")
    counts = rows[rows["rule"].isin(panel_flags.COUNT_RULES)].assign(gap=lambda d: (d["value"] - d["usual"]).abs())
    parts = [f"{CATEGORY_LABELS[r.category].lower()} is {r.value:,.0f} against about {r.usual:,.0f} in the same police unit's other years"
             for r in counts.sort_values(["gap", "category"], ascending=[False, True], kind="stable").head(2).itertuples()]
    where = f"NCRB's file for {year}" if who == "this district" else f"NCRB's file for {who} in {year}"
    return f"In {where}, {' and '.join(parts)}. No change is worked out from that year."


def doubt_notes(code: int, others: list[int], plain: dict, facts: dict, flag_rows: dict, doubt: dict[int, set[int]],
                starts: dict[str, int], end: int, nm) -> list[str]:
    """The notes a district carries because of doubtful years. In full: every missing or repeated year of its own, and
    each first or last year of a comparison, its own or a unit member's, that changed that comparison (``plain`` is the
    district's summary worked out without the flags, ``facts`` with them). Its other doubtful years in one line, so a
    reader of the chart knows which points to distrust."""
    own = doubt.get(code, set())
    whole = {y for y in own if set(flag_rows[(code, y)]["rule"]) & set(panel_flags.WHOLE_YEAR_RULES)}
    full = [(code, y) for y in sorted(whole)]
    for name, start in starts.items():
        if plain.get(name) == facts.get(name):
            continue
        full += [(code, y) for y in (start, end) if y in own]
        full += [(m, y) for m in others for y in (start, end) if y in doubt.get(m, ())]
    full = list(dict.fromkeys(full))
    notes = [doubt_note(flag_rows[(m, y)], y, "this district" if m == code else nm(m)) for m, y in full]
    rest = sorted(own - whole - {y for m, y in full if m == code})
    if rest:
        notes.append(f"{'Other years' if len(full) > len(whole) else 'Years'} with a count more than ten times, or less than a tenth of, "
                     f"the police unit's usual in NCRB's file: {', '.join(map(str, rest))}. No change is worked out from "
                     f"{'them' if len(rest) > 1 else 'that year'} either.")
    return notes


UNIT_NAMES = re.compile(r"police units (.+?) \(([\d,]+) cases in \d+\) do not file in \d+; units (.+?) first file")


def unit_note(row, year: int, area: bool = False, others: str = "") -> str:
    """A police-unit change from the flags file (agents.flags, rule unit_change or area_unit_change) in plain words."""
    m = UNIT_NAMES.search(row["message"])
    what = f" ({m.group(1)} stopped, {m.group(3)} began)" if m else ""
    whose = f"its area's ({others})" if area else "its"
    return (f"In {year} the police units NCRB files for {'this area' if area else 'it'} changed{what}, and {whose} total went "
            f"from {row['usual']:,.0f} to {row['value']:,.0f}, far from its state's change that year; years before {year} are not "
            f"compared with later ones{' even together' if area else ''}.")


def shared_rows(units_data: dict, rebased: pd.DataFrame) -> tuple[list[dict], set[int]]:
    """The lineage edges that cover a district only in part while it files a row of its own (agents.flags.partial_edges),
    and the districts whose latest row is affected: it holds part of another district, or part of it is held elsewhere."""
    d = rebased[rebased["district_code"].notna()]
    filed = {int(c): {int(y) for y, b in zip(g["year"], g["share_basis"]) if kind_of(b) != ESTIMATED}
             for c, g in d.groupby("district_code")}
    years = sorted(int(y) for y in rebased["year"].unique())
    edges = pd.DataFrame(units_data["meta"].get("edges", []), columns=["parent_code", "child_code", "kind", "year"])
    parts = [pe for pe in panel_flags.partial_edges(edges, filed, years) if pe["files"]]
    end = years[-1] if years else 0
    quiet = {c for pe in parts if pe["kind"] == panel_flags.JOIN and pe["year"] <= end and end in filed.get(pe["member"], ())
             for c in (pe["member"], pe["holder"])}
    return parts, quiet


def shared_notes(code: int, parts: list[dict], first_year: int, nm) -> list[str]:
    """Plain words for each lineage edge that covers this district, or a district in its row, only in part."""
    notes = []
    for pe in parts:
        t, member, holder = pe["year"], pe["member"], pe["holder"]
        if pe["kind"] == panel_flags.JOIN:
            since = f"From {t}" if t > first_year else "In every year"
            if code == holder:
                notes.append(f"{since} its numbers also hold part of {nm(member)}: one police unit covers parts of both and NCRB files it "
                             f"here" + (f", so its numbers from {t} are compared with earlier years only together with {nm(member)}."
                                        if t > first_year else "."))
            elif code == member:
                notes.append(f"{since} part of it is counted under {nm(holder)}: one police unit covers parts of both and NCRB files it "
                             f"there" + (f", so its numbers from {t} are compared with earlier years only together with {nm(holder)}."
                                         if t > first_year else "."))
        else:
            if code == member:
                notes.append(f"Until {t - 1} NCRB's row for it held only part of today's district (the rest was counted under "
                             f"{nm(holder)}), so those years are compared with later ones only together with {nm(holder)}.")
            elif code == holder:
                notes.append(f"Until {t - 1} its numbers also held part of today's {nm(member)}, so those years are compared with "
                             f"later ones only together with {nm(member)}.")
    return notes


def build(rebased: pd.DataFrame, units_data: dict, scored: pd.DataFrame, dist_names: dict[int, dict], state_names: dict[int, str],
          map_codes: set[int], pieces: pd.DataFrame | None = None, facts: dict[int, dict] | None = None,
          flags: pd.DataFrame | None = None, plain: dict[int, dict] | None = None, small: list[str] | None = None) -> dict[str, dict]:
    """One entry per district on today's map that the data or the lineage knows: measured numbers, summary, status
    and notes. A series point is [year, total, kind]: kind 0 = as filed, 1 = adjusted (the filed row minus the parts
    that are today's districts carved out of it), 2 = estimated (a share of the row of the district it was part of).
    ``flags`` is the flags file and ``plain`` the summaries worked out without it: together they tell which doubtful
    years changed a district's comparisons, and the notes say so."""
    gave = {}
    if pieces is not None and len(pieces):
        gave = pieces.groupby("holder_code")["member_code"].agg(lambda s: sorted({int(x) for x in s})).to_dict()
        took = pieces.groupby("member_code")["holder_code"].agg(lambda s: sorted({int(x) for x in s})).to_dict()
    else:
        took = {}
    units = {u["unit_id"]: [int(m) for m in u["members"]] for u in units_data["units"]}
    unit_of = {m: u for u, ms in units.items() for m in ms}
    map_only = {int(n["code"]): n for n in units_data["meta"].get("map_only", [])}
    by_unit = {r.unit_id: r for r in scored.itertuples(index=False)}
    dist = rebased[rebased["district_code"].notna()].copy()
    dist["district_code"] = dist["district_code"].astype(int)
    state_now = dist.drop_duplicates("district_code").set_index("district_code")["state_code"].astype(int).to_dict()
    nm = lambda c: dist_names.get(c, {}).get("name", str(c))                                   # noqa: E731
    flags = flags if flags is not None else pd.DataFrame(columns=panel_flags.COLUMNS)
    doubt = panel_flags.doubtful_years(flags)
    parts, _quiet = shared_rows(units_data, rebased)
    police = flags[flags["message"].astype(str).str.startswith("police units")]
    unit_rows = {(int(c), int(y)): g for (c, y), g in police[police["rule"] == "unit_change"].groupby(["district_code", "year"])}
    area_rows = {(int(c), int(y)): g for (c, y), g in police[police["rule"] == "area_unit_change"].groupby(["district_code", "year"])}
    flag_rows = {(int(c), int(y)): g for (c, y), g in flags[flags["doubtful"].astype(int) == 1].groupby(["district_code", "year"])}
    first_year, end = (int(dist["year"].min()), int(dist["year"].max())) if len(dist) else (0, 0)
    starts = {name: start or first_year for name, (start, _bounds) in WINDOWS.items()}
    empty = {**{name: None for name in WINDOWS}, "rank": None, "top": None}
    out = {}
    for code in sorted((set(dist["district_code"]) | set(map_only)) & map_codes):
        rows = dist[dist["district_code"] == code].sort_values("year")
        unit = unit_of.get(code)
        others = [m for m in units.get(unit, []) if m != code]
        state_code = state_now.get(code, dist_names.get(code, {}).get("state_code"))
        notes = []
        if code in map_only:
            holders = sorted({h for h, _y in map_only[code]["inside_from"]} | {h for h, _y in map_only[code]["inside_before"]})
            notes.append(f"Has no row of its own in the NCRB files: its crimes are counted under {', '.join(nm(h) for h in holders)}.")
        if others:
            notes.append(f"Assessed together with {', '.join(nm(m) for m in others)}: their past cannot be separated, so they share one status.")
        kinds = [kind_of(b) for b in rows["share_basis"]]
        est = [y for y, k in zip(rows["year"], kinds) if k == ESTIMATED]
        adj = [y for y, k in zip(rows["year"], kinds) if k == ADJUSTED]
        if est:
            src = ", ".join(nm(h) for h in took.get(code, [])) or "the district it was part of"
            notes.append(f"{len(est)} of its {len(rows)} years ({min(est)}-{max(est)}) are estimated as a share of {src}, which it was "
                         "part of then; they are drawn hollow on the chart.")
        if adj:
            kids = ", ".join(nm(m) for m in gave.get(code, [])) or "districts carved out of it later"
            notes.append(f"{len(adj)} of its {len(rows)} years ({min(adj)}-{max(adj)}) are its filed numbers minus the part that is "
                         f"today's {kids}; they are drawn lighter on the chart.")
        summary = (facts or {}).get(code, empty)
        held = [n for n in map_only.values() for h, _y in n["inside_from"] if h == code]
        if held:
            notes.append(f"Its numbers include {', '.join(n['name'] for n in held)}, which {'has' if len(held) == 1 else 'have'} no "
                         "row of its own in the NCRB files.")
        notes += shared_notes(code, parts, first_year, nm)
        for (c, y), g in unit_rows.items():
            if c == code:
                notes.append(unit_note(g.iloc[0], y))
        for (c, y), g in area_rows.items():
            if c == code and not g["message"].iloc[0].startswith("lineage"):
                notes.append(unit_note(g.iloc[0], y, area=True, others=", ".join(nm(m) for m in units.get(unit, []))))
        notes += doubt_notes(code, others, (plain or facts or {}).get(code, empty), summary, flag_rows, doubt, starts, end, nm)
        s = by_unit.get(unit)
        if s is not None:
            status, score = ("watch" if s.watch else "no_signal"), round(float(s.score), 4)
            peer = {"group": int(s.group), "groups": int(scored["group"].max()), "rank": int(s.rank), "size": int(s.group_size),
                    "min_cases": round(float(s.group_min)), "max_cases": round(float(s.group_max)), "cases": round(float(s.count_prev))}
        else:
            status, score, peer = "not_scored", None, None
            if unit in set(small or ()):
                notes.append(f"Not ranked for the watch list: {'its area' if others else 'it'} had fewer than "
                             f"{bakeoff.RANK_MIN_CASES} cases last year, too few for a fair comparison of growth.")
            elif code not in map_only:
                notes.append("Not scored: its unit lacks six recent years of comparable, mostly filed numbers.")
        latest = rows.iloc[-1] if len(rows) else None
        out[str(code)] = {
            "code": code, "name": nm(code), "state_code": state_code, "state": state_names.get(state_code, str(state_code)),
            "unit_id": unit, "unit_members": sorted(units.get(unit, [code])), "status": status, "score": score, "peer": peer,
            "summary": summary,
            "in_files": code not in map_only,
            "latest_year": int(latest["year"]) if latest is not None else None,
            "latest_total": round(float(latest["total"]), 1) if latest is not None else None,
            "latest": {c: round(float(latest[c]), 1) for c in CORE_CATEGORIES} if latest is not None else None,
            "series": [[int(r.year), round(float(r.total), 1), kind_of(r.share_basis)] for r in rows.itertuples(index=False)],
            "notes": notes}
    return out


def doubt_meta(flags: pd.DataFrame, plain: dict[int, dict], facts: dict[int, dict], dist_names: dict[int, dict],
               state_names: dict[int, str]) -> dict:
    """What the Data page says about doubtful years: the rule's share, how many district-years it marks, the
    district-years missing from the files, the copied state-years, and how many comparisons it changed (started
    later, or not made) in each window."""
    doubtful = flags[flags["doubtful"].astype(int) == 1] if len(flags) else flags

    def place(c) -> dict:
        d = dist_names.get(int(c), {})
        return {"code": int(c), "name": d.get("name", str(c)), "state": state_names.get(d.get("state_code"), "")}

    missing = [{**place(r.district_code), "year": int(r.year)} for r in doubtful[doubtful["rule"] == "missing_year"].itertuples()]
    copies: dict[tuple[str, int], int] = {}
    for r in doubtful[doubtful["rule"] == "repeated_year"].itertuples():
        key = (place(r.district_code)["state"], int(r.year))
        copies[key] = copies.get(key, 0) + 1
    changed = {}
    for name in WINDOWS:
        after = [facts.get(c, {}).get(name) for c in plain if plain[c][name] != facts.get(c, {}).get(name)]
        changed[name] = {"later": sum(a is not None for a in after), "none": sum(a is None for a in after)}
    counted = doubtful[doubtful["rule"].isin(panel_flags.COUNT_RULES)].drop_duplicates(["district_code", "year"])
    listed = lambda rule: sorted(({**place(r.district_code), "year": int(r.year)}                        # noqa: E731
                                  for r in doubtful[doubtful["rule"] == rule].itertuples()), key=lambda g: (g["year"], g["name"]))
    police = flags[(flags["rule"] == "unit_change") & flags["message"].astype(str).str.startswith("police units")] if len(flags) else flags
    return {"share": panel_flags.DOUBT_SHARE, "district_years": int(len(counted)),
            "missing": sorted(missing, key=lambda g: (g["year"], g["name"])),
            "zero": listed("zero_year"), "incomplete": listed("unit_missing"),
            "unit_share": panel_flags.UNIT_SHARE, "unit_changes": int(len(police.drop_duplicates(["district_code", "year"]))),
            "repeated": [{"state": s, "year": y, "districts": n} for (s, y), n in sorted(copies.items(), key=lambda kv: (kv[0][1], kv[0][0]))],
            "changed": changed}


def ncrb_total(path: Path = REFERENCE) -> dict | None:
    """NCRB's own published total of all crimes against women for the latest year it gives: the site shows it beside the
    seven-offence total, which counts fewer offences."""
    if not Path(path).exists():
        return None
    ref = pd.read_csv(path)
    tot = ref[ref["category"] == "total"].sort_values("year")
    if tot.empty:
        return None
    last = tot.iloc[-1]
    return {"year": int(last["year"]), "cases": int(last["cases"]), "source": str(last["source"])}


def change_statement(point: str, mae: float, best: str, base_mae: float, ci: list[float] | None) -> str:
    """What the bake-off says about forecasting the size of next year's change, in words that follow its numbers."""
    names = {"zero": "assuming no change", "persistence": "repeating last year's change", "window_mean": "the recent average change",
             "state_trend": "the state's last change"}
    base = names.get(best, best)
    if ci and ci[1] < 0:
        return (f"The size of next year's change can be forecast only a little better than by {base}: the best method by the rule "
                f"({point}) was off by {mae:.1f} percentage points on average, against {base_mae:.1f}, a real but small gain "
                f"(95% interval {ci[0]:+.1f} to {ci[1]:+.1f} points). An error of {mae:.0f} points is too large for one district, "
                "so the app shows no forecast percentage.")
    return (f"No method forecast the size of next year's change clearly better than {base}: the rule's choice ({point}) was off "
            f"by {mae:.1f} percentage points on average, against {base_mae:.1f}"
            + (f", a difference within the noise ({ci[0]:+.1f} to {ci[1]:+.1f})" if ci else "") + ". So the app shows no forecast percentage.")


def model_card(report_path: Path, report: dict, facts: dict, watch_year: int, data_years: list[int]) -> dict:
    rec = report["ranking_recommended"]
    g = report["size_groups"]
    gt = g["test"]
    t = report["scores"]["test"]
    best = report["best_baseline"]
    point = report["recommended"]
    ci = report["mae_diff_vs_best_baseline_ci95"].get(point)
    return {
        "generated": date.today().isoformat(), "data_years": data_years, "watch_year": watch_year, "watch_share": WATCH_SHARE,
        "model": {"name": bakeoff.RANKER_NAMES.get(rec, rec), "ranker": rec, "setting": report["chosen"].get(rec, "no settings"),
                  "features": 1 if rec == "fell_most" else len(report["features"]), **facts},
        "evidence": {"report": f"ml/reports/{report_path.stem}.md", "test_years": report["test_years"], "size_groups": g["chosen"],
                     "precision_at_10": round(gt["model"], 3), "ci95": [round(x, 3) for x in gt["ci95"]], "chance": 0.1,
                     "size_only": round(max(gt["smallest_first"], gt["largest_first"]), 3),
                     "simple_rule": None if gt.get("simple_rule") is None else round(gt["simple_rule"], 3),
                     "contenders": {n: round(r["precision"], 3) for n, r in g.get("rankers", {}).items()},
                     "fell_last_year": round(gt["flagged_fell_last_year"], 3), "min_cases": g.get("min_cases"),
                     "by_group": [{"group": b["group"], "min_cases": round(b["min_cases"]), "max_cases": round(b["max_cases"]),
                                   "precision": None if b["precision"] is None else round(b["precision"], 3),
                                   "size_only": None if b.get("size_only") is None else round(b["size_only"], 3)} for b in g["by_group"]]},
        "size_of_change": {"best_baseline": best, "baseline_mae": round(t[best]["mae"], 1), "model": point,
                           "model_mae": round(t[point]["mae"], 1),
                           "statement": change_statement(point, t[point]["mae"], best, t[best]["mae"], ci)},
        "limitations": ["The watch list measures growth compared with districts of similar size, not how unsafe a place is: a "
                        "district with few cases can be on it while a district with thousands of cases is not.",
                        "A nationwide shock such as the 2020 lockdown cannot be foreseen from any district's history.",
                        "Counts are crimes reported to the police; a rise can mean more reporting as well as more crime."],
        "categories": CATEGORY_LABELS}


def clockwise(geom):
    """Outer rings clockwise, holes anticlockwise: the winding d3-geo needs. With the other winding a spherical
    projection reads a district as the whole globe minus the district and paints the map over."""
    if isinstance(geom, Polygon):
        return orient(geom, sign=-1.0)
    if isinstance(geom, MultiPolygon):
        return MultiPolygon([orient(p, sign=-1.0) for p in geom.geoms])
    return MultiPolygon([orient(p, sign=-1.0) for p in getattr(geom, "geoms", []) if isinstance(p, Polygon)])


def simplify_map(src: Path = unit_panel.MAP_PATH, tolerance: float = MAP_TOLERANCE, grid: float = MAP_GRID,
                 dist_names: dict[int, dict] | None = None) -> dict:
    """Today's districts, one feature per LGD code (parts merged), simplified, snapped to a grid and wound clockwise
    for the browser."""
    data = json.loads(Path(src).read_text(encoding="utf-8"))
    parts: dict[int, list] = {}
    for f in data["features"]:
        code = f["properties"].get("dist_lgd")
        if code in (None, 0) or f.get("geometry") is None:
            continue
        geom = shape(f["geometry"])
        parts.setdefault(int(code), []).append(geom if geom.is_valid else geom.buffer(0))
    features = []
    for code in sorted(parts):
        geom = clockwise(shapely.set_precision(unary_union(parts[code]).simplify(tolerance, preserve_topology=True), grid))
        if geom.is_empty:
            continue
        name = (dist_names or {}).get(code, {}).get("name")
        features.append({"type": "Feature", "properties": {"code": code, **({"name": name} if name else {})}, "geometry": mapping(geom)})
    return {"type": "FeatureCollection", "features": features}


def main() -> None:
    report_path, report = latest_bakeoff()
    panel, neighbours = unit_panel.build()
    scored, facts, small = score_next(panel, neighbours, report["ranking_recommended"], bakeoff.settings_of(report["chosen"]),
                                      groups=report["size_groups"]["chosen"])
    rebased = pd.read_parquet(unit_panel.REBASED_PATH)
    units_data = json.loads(unit_panel.UNITS_PATH.read_text(encoding="utf-8"))
    dist_names, state_names = names()
    geo = simplify_map(dist_names=dist_names)
    map_codes = {f["properties"]["code"] for f in geo["features"]}
    pieces = pd.read_csv(unit_panel.PIECES_PATH) if unit_panel.PIECES_PATH.exists() else None
    units = {u["unit_id"]: [int(m) for m in u["members"]] for u in units_data["units"]}
    flags = panel_flags.read()
    doubt = panel_flags.doubtful_years(flags)
    _parts, quiet = shared_rows(units_data, rebased)
    plain, _ = summaries(rebased, units)                                       # as they would be without the flags
    district_facts, trends = summaries(rebased, units, doubt=doubt, breaks=panel_flags.breaks(flags),
                                       area_breaks=panel_flags.breaks(flags, "area_unit_change"),
                                       crossing=crossing_years(pieces, units), quiet=quiet)
    districts = build(rebased, units_data, scored, dist_names, state_names, map_codes, pieces, district_facts, flags, plain, small)
    table = dataset(rebased, dist_names, state_names, doubt)
    years = [int(rebased["year"].min()), int(rebased["year"].max())]
    watch_year = int(scored["label_year"].iloc[0]) if len(scored) else years[1] + 1
    meta = {**model_card(report_path, report, facts, watch_year, years), **trends,
            "doubt": doubt_meta(flags, plain, district_facts, dist_names, state_names),
            "ncrb_total": ncrb_total(),
            "dataset": {"path": f"/{DATASET.relative_to(ROOT / 'frontend' / 'public').as_posix()}", "rows": len(table),
                        "districts": int(table["district_code"].nunique()), "columns": list(table.columns)}}
    app = {"meta": meta,
           "states": {str(c): n for c, n in sorted(state_names.items()) if any(d["state_code"] == c for d in districts.values())},
           "districts": districts}
    APP_DATA.parent.mkdir(parents=True, exist_ok=True)
    APP_DATA.write_text(json.dumps(app, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    MAP_OUT.parent.mkdir(parents=True, exist_ok=True)
    MAP_OUT.write_text(json.dumps(geo, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    DATASET.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(DATASET, index=False, float_format="%.10g", encoding="utf-8", lineterminator="\n")
    snap = write_snapshot()
    watched = sorted((d for d in districts.values() if d["status"] == "watch"), key=lambda d: (-d["score"], d["name"]))
    print(f"{len(districts)} districts; {facts['units_scored']} units scored, {facts['units_watched']} watched "
          f"({len(watched)} districts) for {watch_year}; trained on {facts['trained_windows']:,} windows")
    for label, path in (("app data", APP_DATA), ("map", MAP_OUT), ("dataset", DATASET), ("snapshot", snap)):
        print(f"{label:<9}-> {path} ({path.stat().st_size / 1e6:.2f} MB)")
    print("top 10:", ", ".join(f"{d['name']} ({d['state']})" for d in watched[:10]))
    for name, w in trends["trends"].items():
        print(f"India {w['from_year']}-{w['to_year']} ({name}): {w['india']['from_total']:,.0f} -> {w['india']['to_total']:,.0f} "
              f"({w['india']['change']:+.1%})")
    print("doubtful years:", {k: v for k, v in meta["doubt"].items() if k not in ("missing", "repeated")},
          "| missing:", ", ".join(f"{g['name']} {g['year']}" for g in meta["doubt"]["missing"]),
          "| repeated:", ", ".join(f"{g['state']} {g['year']}" for g in meta["doubt"]["repeated"]))


if __name__ == "__main__":
    main()
