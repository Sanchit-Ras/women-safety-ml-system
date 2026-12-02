// Every number the "How it was built" page quotes, in one place. tests/test_export_app.py checks each one against the
// report it comes from, so the page cannot drift from the evidence.
const EVAL = "evals/reports/2026-12-02.md";

export const RESULTS = [
  { value: "98.4%", what: "of 989 messy old place names placed on today's districts", vs: "rule-based matching: 56.6%", report: EVAL },
  { value: "0 of 66", what: "names the model answered got a district outside the allowed list (76 answers: 10 names were asked twice)", vs: "a guard rejects any that would", report: EVAL },
  { value: "142 → 55", what: "names a person would check with measured thresholds on the model's confidence and the fuzzy-match score, replayed on the names already checked in all four files", vs: "−61%, at a measured cost of 2 errors", report: EVAL },
  { value: "99.5%", what: "of 17,140 records from 4 file formats placed on a district", vs: "the whole dataset is rebuilt and checked on every push", report: EVAL },
  { value: "23%", what: "of next-year watch-list flags were right in tests on 2019–2022", vs: "10% by guessing, 13% by size alone, 22% for the one-line rule 'fell the most last year'", report: "ml/reports/2026-11-26_bakeoff.md" },
  { value: "Same 92%", what: "accuracy from LangGraph as from the hand-built loop, with identical answers on the same 66 names", vs: "but 35 lines of control code instead of 14", report: "evals/reports/2026-11-01_frameworks.md" },
];

export const STEPS = [
  { title: "Extract", text: "Four NCRB file formats (2001–2014, 2015, 2016, 2017–2022) are read into one table. A reviewed crosswalk maps each era's columns onto the seven offence categories that exist in all of them. From 2017, sexual offences against girls registered under the child-protection law (POCSO) are counted under rape, assault and insult, where the same acts were registered before that law." },
  { title: "Resolve", text: "Rules, fuzzy matching and the old district map place most old place names. Gemini places the rest inside guards: an allowed-list check, one repair call, and a confidence threshold above which no person needs to check." },
  { title: "Re-base", text: "Every split and rename is recorded as reviewable data. A new district's past is estimated from its share of its parent's crimes and marked as estimated, so all 22 years sit on today's map and no total changes." },
  { title: "Serve", text: "A batch job writes every district's numbers and summary. FastAPI serves them to programs; this site loads a static copy of the same answers, so it opens at once." },
];

export const STORIES = [
  {
    title: "The model is trusted only where it earned it",
    text: "Gemini's confidence was compared with how often it was actually right: at 0.90 or more it was right 51 times in 52. Replayed on the names a person had already checked, a threshold there and one on the fuzzy-match score would cut the names to check from 142 to 55 across all four files, and the 2 errors they would let through are written down.",
    link: EVAL,
  },
  {
    title: "A great score that was wrong",
    text: "The original model reported R² 0.88. Its column filter also picked the year-on-year difference columns, so in 52.6% of its training windows the answer was simply the difference of two of its inputs: rebuilt exactly, those windows score 0.85 and the clean ones below zero. Trained only on the past and tested on the next year, it scored 0.06. Every later result uses that honest set-up.",
    link: "ml/reports/2026-09-13_era_a_baseline.md",
  },
  {
    title: "A hidden bias in the watch list",
    text: "Ranking districts by growth mostly picked tiny ones (1 case to 3 is +200%). Now districts with fewer than 30 cases are not ranked, each is compared only with districts of similar size, and the method is chosen on earlier years in a contest that includes a one-line rule: rank districts by how much their cases fell last year. In tests that rule came close to the chosen model (22% against 23% right), and two thirds of the districts the model flags had just fallen, so the list is described for what it is.",
    link: "ml/reports/2026-10-31_bakeoff.md",
  },
  {
    title: "A popular framework, measured instead of assumed",
    text: "The same model step was rebuilt with LangGraph and run live on the same answer key: the same answers, but 35 lines of control code instead of 14, and 21 more packages. LangChain's connector also ignored the temperature setting, with only a console warning. The hand-built loop stays.",
    link: "evals/reports/2026-11-01_frameworks.md",
  },
];

export const LIMITS = [
  "Counts, not rates: without population figures the site cannot say where crime is highest per person.",
  "These are crimes reported to the police: a rise can mean more reporting as well as more crime.",
  "A district created after 2001 has estimated numbers for the years before it existed; every chart marks them.",
  "In 2013 the law widened what counts as rape and sexual harassment, so part of the rise after it is a change in what is counted.",
  "The district files list cases registered under the child-protection law (POCSO) only from 2017, so 2013 to 2016 leave some of them out and the count steps up in 2017.",
  "The watch list is experimental: in tests, about one flag in four or five was right, little more than a one-line rule.",
];
