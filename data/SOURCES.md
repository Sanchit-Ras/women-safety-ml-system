# Data sources and lineage

All crime data below is district-level *Crime Against Women* statistics published by
India's National Crime Records Bureau (NCRB) in its annual *Crime in India* reports,
as redistributed in CSV form by the India Data Portal
(<https://ckandev.indiadataportal.com/dataset/crime-statistics>). We did not
transcribe any of it ourselves; the ingestion layer's job is to *harmonize* these
files, not to create them.

| File | Years | Rows | Schema era | Notes |
|---|---|---|---|---|
| `raw/crimes_against_women_2001-2014.csv` | 2001–2014 | 10,677 | **Era A** — 7 categories | Reporting unit is the police district / railway unit, not the administrative district. Includes `TOTAL` rows per state that must be dropped. State names are spelled inconsistently across years. |
| `raw/ncrb_district_wise_crimes_against_women_2015.xlsx` | 2015 | 815 district rows | **Era 2015** — 60 heads | NCRB's own workbook, *Crime in India 2015 → Additional Tables → District Wise Reports*: <https://www.ncrb.gov.in/uploads/2022/July/11/custom/crime-in-india/5-District-wise-Crimes-committed-against-Women_2015.xlsx> (279,426 bytes, sha256 `f0c049c0c0521888…`, downloaded 2026-10-04). One data sheet (three more are empty), header in row 2, `State: <name>` marker rows, `Total District(s)` rows per state, totals and their parts side by side (`Kidnapping & Abduction_Total` + five parts). No LGD codes: units are police districts, resolved like Era A. |
| `raw/districtwise-crime-against-women-2016.csv` | 2016 | 817 | **Era B** — 19 categories | Adds `state_code`, `district_code`, `registration_circles`. |
| `raw/districtwise-crime-against-women-2017-onwards.csv` | 2017–2022 | 5,322 | **Era C** — 42 categories | Same key columns as Era B; categories split by victim age (above/below 18) and add POCSO / cyber offences. |
| `raw/india_district.geojson` | — | 594 features | — | Old (pre-2014) administrative boundaries (`NAME_1` = state, `NAME_2` = district). Kept for area-overlap checks between old and current districts; no longer the map. |
| `raw/LGD_Districts.geojson` (not committed: 93 MB) | — | 785 features | — | Current district boundaries from [bharatlas](https://bharatlas.com/view/lgd_districts), LGD 2024 snapshot, CC0-1.0 / CC-BY-4.0. Every feature carries the LGD codes (`dist_lgd`, `state_lgd`), so the map joins by code. All 754 codes in our files are present; the 30 extra districts were created after 2022. Re-download: `curl -L -o data/raw/LGD_Districts.geojson https://pub-0429b8e3b5a946e69ea007df844a6f1c.r2.dev/admin/districts/LGD_Districts.geojson`. A simplified copy for the map will be committed later. |
| `reference/ncrb_published_national.csv` | 2015–2022 | 47 figures | — | NCRB's own published national totals per crime head (MoSPI *Women and Men in India 2020* tables 6.1–6.2, plus news reports of Crime in India 2020–2022). The fidelity check adds our district rows up and compares them with these. |
| `column_fixes.csv` | 2018–2022 | 5 rows | — | **Known defect in the source file:** from 2018 the five "below 18" columns of the 2017+ file are rotated by one position (values sit under the neighbouring header). Found by the fidelity check, proven to the case against NCRB's published rape, assault, insult, attempt and kidnapping figures. The raw file is never edited; loaders apply these verified moves at load time. |

## Known gaps and caveats (stated up front, on purpose)

- **2015 comes from a different shape of file.** The India Data Portal has no 2015 district file; NCRB
  publishes it as an Excel workbook (row above). Its district rows add up to slightly less than the
  published national figures (rape 34,637 vs 34,651; kidnapping 59,081 vs 59,283; cruelty 113,256 vs
  113,403; assault and insult exact). The workbook has no row for Gaya (Bihar), and the shortfall has
  Gaya's shape: 202 kidnappings and 147 cruelty cases, no assault or insult (Gaya filed 174 and 198
  in 2014, 249 and 201 in 2016, and 0 and 2 assault or insult cases in those years). The missing row is the
  likely cause; an earlier version of this note blamed "a few state-level reporting units" without
  evidence. Within the fidelity tolerance for every core head.
- **Years the files give reason to doubt (`panel_flags.csv`, rebuilt on every build).** Three rules,
  none of which changes a count. (1) A police unit's count for one offence is more than ten times, or
  less than a tenth of, that unit's usual over its other years: 413 such counts (Bareilly's cruelty
  cases read 0, 42, 355, 640, 891, 1,155 from 2017 to 2022; Ranchi's total is 201 in 2016, 49 in 2017
  and 420 in 2018). A unit is followed across files, so the 2015 and 2016 files are checked too.
  (2) A district has no row at all in one year: Nicobars 2007, West Karbi Anglong 2014, Gaya 2015,
  Amroha 2022. (3) A year is a copy of the year before: West Bengal 2019, where 32 of the state's 34
  police units with ten or more cases file exactly their 2018 numbers. A district-year is marked
  doubtful when it is missing or copied, or when the cases in question are at least 10% of the
  district's total that year (10% is the smallest step of the site's colour scale): 358 district-years.
  The site works out no percentage from a doubtful year: a comparison starts from the next good
  year, or is not made, and the district's page says which year and why.
- **Three schemas.** The category set changed in 2016 and again in 2017. A verified crosswalk
  maps every era down to the seven categories that exist in all three. Finer-grained columns are
  preserved but excluded from the modelled total, with one reviewed exception (next point).
- **Child victims and the POCSO Act (decision of 2026-11-26).** Until the Protection of Children
  from Sexual Offences Act (in force November 2012), rape, sexual assault and sexual harassment
  of a girl were registered under IPC 376, 354 and 509, so they are inside the 2001 numbers. The
  2017–2022 file has two places for such a case: the "below 18" column of the IPC head, or one
  of three POCSO heads for girl victims (`child_rape`, `sexual_assault_of_children`,
  `child_sexual_harassment`). Each year the police register more of these cases under POCSO
  alone: the three IPC "below 18" columns fall from 18,640 cases in 2017 to 3,431 in 2022 while
  the three POCSO heads rise from 30,574 to 60,521. A series of IPC heads only would therefore
  lose child victims year after year (it showed India +16.6% from 2017 to 2022; NCRB's own total
  for all crimes against women rose 23.7%). The three POCSO heads are counted under rape, assault
  and insult (`core_category` in `crosswalk.csv`); the series now shows +24.0% for 2017–2022 and
  +217.8% for 2001–2022 (it was +171.5%). Their `category` stays `pocso_act`, so NCRB's own heads
  still reconcile. **What this leaves:** the 2001–2014, 2015 and 2016 files have no POCSO columns,
  so cases registered under POCSO alone from late 2012 to 2016 are in no file we have. Those years
  are low by an amount the files cannot show, and the series steps up at 2017 (rape 2016→2017:
  +28.2% with the POCSO head, −16.4% without; all seven: +6.8% with, −2.9% without). Comparing
  2001 with 2022, or 2017 with 2022, is like for like; a change across 2016→2017 is not.
- **Unit of analysis.** NCRB counts by *police reporting unit* (`registration_circles` in Eras B/C;
  the `DISTRICT` column in Era A, which also contains entries like `guntakal rly.` and `grp`).
  The GeoJSON is administrative districts. Units must be aggregated to districts before joining.
- **Police units filed under the wrong district (corrections of 2026-11-26).** Each is a row of
  `unit_map.csv` with its evidence. Outer North (Delhi, from 2019) was filed under New Delhi's
  code: its cases came from North West's units, which fell by 924 when it first filed 800. Kanpur
  Outer (2021) was filed under Kanpur Dehat: it is the rural police of Kanpur Nagar. The Navi Mumbai
  commissionerate was filed under Mumbai Suburban in every year: it polices Navi Mumbai (Thane) and
  Panvel and Uran (Raigad), so it goes to Thane, and Mumbai Suburban, whose crimes are in the Mumbai
  commissionerate's row, has no row of its own. "Bengaluru District" (from 2014) was filed under
  Bengaluru Urban: it is the Bengaluru Rural district police. SPUWAC, Delhi's women's police unit,
  was filed under New Delhi, where it was more than half of New Delhi's cases in some years: it
  belongs to no district and goes to Delhi's state-level bucket. Two of these (Navi Mumbai and
  Bengaluru District) had reached the 2001-2014 file through the name-to-code list, which takes
  NCRB's newer files as given: the only lookup errors found among the 879 lookups.
- **One police unit, two districts.** Some units cover parts of two districts and are filed under one:
  the Rachakonda commissionerate under Yadadri Bhuvanagiri (2017-22), Mira-Bhayandar Vasai-Virar
  under Thane (Thane and Palghar, 2020-22), Avadi under Thiruvallur and Tambaram under Chengalpattu
  (both take part of Chennai, 2022). These are `reported_together` rows of `lineage.csv` whose
  district still files; the districts are compared together across the change, and neither on
  its own. Where NCRB's row for a new district held only its city police before the district was
  formed (Vijayawada city under NTR, Tirupati Urban under Tirupati, until 2021), the split is dated
  when the district was formed (2022) and the years before are compared only together.
- **Wrong state in the 2017 rows.** NCRB files 13 Uttarakhand district rows under Uttar Pradesh and 2
  Karaikal rows under Lakshadweep in 2017. A row takes its district's state when that state already
  existed that year; rows filed under the state they belonged to then (Telangana's under Andhra
  Pradesh before 2014, Ladakh's under Jammu and Kashmir before 2020) stay as filed.
- **District boundaries changed.** Telangana was carved out of Andhra Pradesh in 2014 and many
  districts were split or renamed between 2014 and 2017 (e.g. `Y.S.R.` = `Cuddapah`,
  `Ananthapuramu` = `Anantapur`). Resolving these is the resolver module's job.
- **Zero-count years.** 204 district-years in Era A report zero crimes in total; a percentage
  change from zero is undefined and is treated as missing, not as 0 or infinity.

## Regenerating the profile

`python -m data_ingestion.profile` reads every file above and writes `data/PROFILE.md` with
row counts, unit counts per year, and cross-era name overlap. Re-run it whenever a raw file changes.
