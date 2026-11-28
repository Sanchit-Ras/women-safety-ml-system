"""Rules a record must satisfy beyond what the schema already enforces.

The schema guarantees the cheap facts (counts >= 0, total = sum of parts, year in range, codes that
exist). This module checks what needs context, and writes the outcome to ``records.validation_status``:

* ``resolved``      a record must point at a district, or be sent to the state's unallocated bucket by a
                    verified unit-map row (railway police, a crime cell). NULL with no mapping stays
                    ``pending``: it is not wrong, it is undecided.
* ``year_in_era``   2001-2014 / 2016 / 2017-2022; a year outside its era's range is a file defect.
* ``duplicate_key`` two records for the same unit and year (the J&K railways 2010 pair). Both are kept,
                    both are flagged; the panel sums them.
* ``spike``         a category count at least SPIKE_MIN and more than SPIKE_FACTOR times the unit's median
                    for that category over its other years. Flag only: a real crime wave looks the same as
                    a typo, so a human decides.
* ``collapse``      the mirror image: a count below a tenth of a median that is itself at least SPIKE_MIN
                    (a district reporting 1 kidnapping after years of 140). A missing value coded as zero
                    looks exactly like this.

A unit is followed across files where it can be recognised: by its name in the two files without codes
(2001-2014 and the 2015 workbook), by its district code and circle in the 2016 and 2017+ files. So the single
year of the 2015 file and of the 2016 file is checked against the unit's other years too.

Flags never change a count. A flagged record is ``escalated`` (kept, visible in the queue); an unflagged,
resolved record is ``valid``. Records the loader already escalated (an empty count cell) stay escalated.
Escalations are keyed by the raw row (era, source_file, source_row), so a rebuild queues nothing twice.
A rebuild also keeps the queue true to the data: an open entry whose record now passes every rule (or whose
row no longer makes a record) is resolved with a note saying so, never deleted; a record still flagged has its
entry's reasons replaced by this run's, so the queue never shows a median an older build computed.
``agents.flags`` turns the spike and collapse marks into facts about a district and a year, which is what
the site compares.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from agents import store
from agents.loaders import NAME_KEYED_ERAS, UNALLOCATED_KINDS
from agents.schemas import CORE_CATEGORIES
from data_ingestion.normalize import norm, norm_state

SPIKE_FACTOR = 10
SPIKE_MIN = 50
MIN_YEARS_FOR_SPIKE = 4                  # a median over fewer years says little


def era_years(conn) -> dict[str, tuple[int, int]]:
    """Each era's year range, from the eras table (one source of truth, seeded by the store)."""
    return {r["era"]: (int(r["first_year"]), int(r["last_year"])) for r in conn.execute("SELECT era, first_year, last_year FROM eras")}


def load_records(conn, era: str | None = None) -> pd.DataFrame:
    """Every record with its source row and its seven counts: what the rules below, and agents.flags, read."""
    sql = ("SELECT r.id, r.raw_row_id, r.era, r.state, r.district, r.registration_circle, r.state_code, r.district_code, "
           "r.year, r.validation_status, w.source_file, w.source_row, " + ", ".join(f"r.{c}" for c in CORE_CATEGORIES)
           + " FROM records r JOIN raw_rows w ON w.id = r.raw_row_id")
    params: tuple = ()
    if era:
        sql, params = sql + " WHERE r.era = ?", (era,)
    return pd.DataFrame([dict(r) for r in conn.execute(sql, params)])


def unit_key(df: pd.DataFrame) -> pd.Series:
    """What 'the same reporting unit' means, across files: the normalised (state, unit) name in the two files
    without codes (2001-14 and the 2015 workbook), the (district code, circle) pair in the 2016+ files. The era
    is not in the key, so a unit's year in a one-year file joins its years in the neighbouring file."""
    keys = []
    for era, state, district, code, circle in zip(df["era"], df["state"], df["district"], df["district_code"],
                                                  df["registration_circle"]):
        if era in NAME_KEYED_ERAS:
            keys.append(f"name|{norm_state(state)}|{norm(district)}")
        else:
            keys.append(f"code|{'' if pd.isna(code) else int(code)}|{norm(circle or '')}")
    return pd.Series(keys, index=df.index, dtype=object)


def spikes(df: pd.DataFrame) -> dict[int, list[dict]]:
    """Leave-one-out median per unit and category. A point more than SPIKE_FACTOR times its unit's median
    over the other years is a spike; a point below a tenth of a median that is itself at least SPIKE_MIN is
    a collapse. Both are flags for a human: a wave, a reform, a typo and a missing value all look like this."""
    found: dict[int, list[dict]] = {}
    for _, g in df.groupby(unit_key(df)):
        if len(g) < MIN_YEARS_FOR_SPIKE:
            continue
        ids, years = g["id"].to_numpy(), g["year"].to_numpy()
        for cat in CORE_CATEGORIES:
            values = g[cat].to_numpy(dtype=float)
            if values.max() < SPIKE_MIN:                    # no count can be a spike and no median can reach SPIKE_MIN
                continue
            for pos, v in enumerate(values):
                median = float(np.median(np.delete(values, pos)))
                rule = ("spike" if v >= SPIKE_MIN and v > SPIKE_FACTOR * max(median, 1.0)
                        else "collapse" if median >= SPIKE_MIN and v * SPIKE_FACTOR < median else None)
                if rule:                                    # value and usual: the two numbers, for anything that reads the flag
                    found.setdefault(int(ids[pos]), []).append(
                        {"rule": rule, "field": cat, "value": int(v), "usual": median,
                         "message": f"{int(v)} in {int(years[pos])} vs a median of {median:g} over the unit's other years"})
    return found


def validate(conn, era: str | None = None) -> dict:
    df = load_records(conn, era)
    if df.empty:
        return {"records": 0}
    violations: dict[int, list[dict]] = {}

    def add(record_id: int, v: dict) -> None:
        violations.setdefault(int(record_id), []).append(v)

    # resolved: NULL district is fine only when a verified mapping says the unit has no district
    bucket = {(r["era"], r["state"], r["unit"]) for r in conn.execute(
        "SELECT era, state, unit FROM unit_map WHERE verified = 1 AND district_code IS NULL AND kind IN "
        "(" + ", ".join("?" * len(UNALLOCATED_KINDS)) + ")", UNALLOCATED_KINDS)}
    unresolved = df["district_code"].isna()
    for idx in df.index[unresolved]:
        r = df.loc[idx]
        unit = r["district"] if r["era"] in NAME_KEYED_ERAS else (r["registration_circle"] or "")   # the 2016+ files key by circle
        if (r["era"], norm_state(r["state"]), norm(unit)) not in bucket:
            add(r["id"], {"rule": "unresolved", "field": "district_code", "message": "no district and no verified bucket"})

    # year inside the era
    ranges = era_years(conn)
    for idx in df.index:
        lo, hi = ranges[df.at[idx, "era"]]
        if not lo <= df.at[idx, "year"] <= hi:
            add(df.at[idx, "id"], {"rule": "year_in_era", "field": "year", "message": f"{df.at[idx, 'year']} is outside {lo}-{hi}"})

    # duplicates: same unit, same year
    dup = pd.Series([f"{k}|{y}" for k, y in zip(unit_key(df), df["year"])], index=df.index).duplicated(keep=False)
    for idx in df.index[dup]:
        add(df.at[idx, "id"], {"rule": "duplicate_key", "field": "year", "message": "another record has the same unit and year; both kept, the panel sums them"})

    for record_id, found in spikes(df).items():
        for v in found:
            add(record_id, v)

    # outcome per record
    by_rule: dict[str, int] = {}
    queued = 0
    status: dict[int, str] = {}
    flagged: dict[str, list[dict]] = {}          # this run's reasons, under the queue's spelling of each record's ref
    for idx in df.index:
        rid, current = int(df.at[idx, "id"]), df.at[idx, "validation_status"]
        found = violations.get(rid, [])
        for v in found:
            by_rule[v["rule"]] = by_rule.get(v["rule"], 0) + 1
        if any(v["rule"] == "unresolved" for v in found):
            status[rid] = "pending"
        elif found or current == "escalated":
            status[rid] = "escalated"
        else:
            status[rid] = "valid"
        if found:
            ref = {"era": df.at[idx, "era"], "source_file": df.at[idx, "source_file"], "source_row": int(df.at[idx, "source_row"]),
                   "state": df.at[idx, "state"], "district": df.at[idx, "district"], "year": int(df.at[idx, "year"])}
            queued += store.add_escalation(conn, kind="record", ref=ref, violations=found)
            flagged[store.escalation_key(ref)] = found
    with conn:
        conn.executemany("UPDATE records SET validation_status = ? WHERE id = ?", [(s, rid) for rid, s in status.items()])
    closed, updated = _sync_queue(conn, df, status, flagged)
    counts = pd.Series(status).value_counts().to_dict()
    return {"records": int(len(df)), "valid": int(counts.get("valid", 0)), "escalated": int(counts.get("escalated", 0)),
            "pending": int(counts.get("pending", 0)), "violations_by_rule": by_rule, "escalations_queued": int(queued),
            "escalations_closed": closed, "escalations_updated": updated}


PASSED_NOTE = "closed by a rebuild: the record now passes every rule"
GONE_NOTE = "closed by a rebuild: this row no longer makes a record"


def _sync_queue(conn, df: pd.DataFrame, status: dict[int, str], flagged: dict[str, list[dict]]) -> tuple[int, int]:
    """Keep the open record entries of the eras just checked true to this run. An entry whose record now passes, or
    whose row no longer makes a record, is resolved with a note (the row stays, so the queue keeps its history). A
    record still flagged gets this run's reasons on its entry. Entries of eras not checked in this run are left alone,
    and so are the loader's entries for empty count cells: their records stay escalated, and their reasons are the
    loader's, which this module does not compute. Returns (closed, updated)."""
    outcome = {(era, f, int(row)): status[int(rid)]
               for era, f, row, rid in zip(df["era"], df["source_file"], df["source_row"], df["id"])}
    eras = set(df["era"])
    closed = updated = 0
    with conn:
        for eid, ref_json, violations_json in conn.execute(
                "SELECT id, ref_json, violations_json FROM escalations WHERE kind = 'record' AND status = 'open'").fetchall():
            ref = json.loads(ref_json)
            if ref.get("era") not in eras or "source_file" not in ref or "source_row" not in ref:
                continue
            now = outcome.get((ref["era"], ref["source_file"], int(ref["source_row"])))
            if now is None or now == "valid":
                conn.execute("UPDATE escalations SET status = 'resolved', resolution = ?, resolved_at = datetime('now') WHERE id = ?",
                             (GONE_NOTE if now is None else PASSED_NOTE, eid))
                closed += 1
            elif ref_json in flagged and json.loads(violations_json) != flagged[ref_json]:
                conn.execute("UPDATE escalations SET violations_json = ? WHERE id = ?", (json.dumps(flagged[ref_json]), eid))
                updated += 1
    return closed, updated
