# Human relabelling: plan, fixed before any label was collected

Written on 2026-11-21. The git commit that adds this file, the pages and
`scripts/relabel_analyze.py` comes before any human label.

## Why

All 420 Ego-EXTRA and 417 WTaG moments in the paper were labelled S, B
or F by one labeller, the AI assistant that wrote the code. A first
human check of 60 furniture moments showed only fair agreement. Two
people now label every moment, independently, and the paper's numbers
are recomputed from their labels. The AI labels become a preliminary
set; the paper reports how well they agree with the humans.

## Protocol

- Moments: all 420 (Ego-EXTRA) and all 417 (WTaG), the same moments as
  in the paper. Each dataset is split at random (seed 2026) into 6
  batches of about 70.
- View: the same 4 frames the first labeller saw (the 2 s that end at the
  moment, 0.5 s apart).
- Blind: the page shows no first label, no kind of moment (speech onset
  or random second), no recording name and no original id. The moments
  of a batch appear in random order.
- Training: a guide with the three label definitions and 2 picture
  examples per label, then 6 practice moments with feedback. The guide
  and practice pictures are other seconds of the same recordings, at
  least 10 s from every moment of the sample (`study/label/examples.json`,
  chosen by looking at 120 random candidates, `scripts/relabel_examples.py`).
- Labellers: volunteers (friends of the author), who do not know the
  hypothesis. Each batch is labelled by two different people who work
  alone. One person may label several batches.

## Analysis (`scripts/relabel_analyze.py`)

- Per batch, the first two complete results from two different people
  are labeller h1 and h2. Agreed label = both chose the same label.
- Agreement: Cohen's kappa with a 95% interval (5,000 resamples of
  moments) for h1 vs h2, AI vs h1, AI vs h2, on three label sets: S/B/F,
  S vs not S, S or B vs F.
- The paper's onset analysis (share of S, and of S or B, at speech
  onsets vs random seconds; ratio with a bootstrap interval) is redone
  with each label set: AI, h1, h2, agreed.
- **Primary result: the agreed labels.** h1 and h2 are reported next to
  it, because keeping only agreed moments drops the unclear ones and may
  favour clear cases. A conclusion in the paper needs the same direction
  with h1 and with h2.
- Ego-EXTRA is reported for both scenarios together and for furniture
  assembly alone (as in the paper); WTaG as a whole.
- The paper replaces its AI-label numbers with these, whatever they show.

## Amendments

- **2026-11-26** (before any agreement or onset number was computed; only
  the finishing times had been seen): two results of one labeller are
  not counted, egoextra-5 (70 moments in 42 s) and egoextra-6 (70 moments
  in 33 s). At under half a second per moment the four pictures cannot
  have been looked at. The two batches are given to other people. The
  runs are listed in `EXCLUDED_RUNS` in `scripts/relabel_analyze.py`, and
  the paper reports the exclusion.
- **2026-11-26, later the same day** (still before any agreement was
  computed): the same labeller's third result, egoextra-4 (70 moments in
  2.6 min), is not counted either. It was done straight before the two
  results above, so it is not trusted. The batch goes to another person.
- **2026-12-09** (still before any agreement or onset number was
  computed; only answer times had been seen): the two exclusions above
  are replaced by one rule that applies to every result. A result is not
  counted if its median time per moment is under 1 s, because at that
  speed the four pictures cannot be looked at. The rule excludes the
  three results already excluded (medians 0.23 to 0.41 s) and one more:
  wtag-2 by another labeller (median 0.98 s; 37 of 70 moments under 1 s).
  The next fastest result has a median of 1.36 s. The excluded batches go
  to other labellers. The script reports which runs the rule excludes,
  and the paper reports the rule and the excluded runs.
- **2026-12-09, after the rule above was committed:** the first agreement
  and onset numbers were computed on that day, with 7 of 12 batches
  labelled by two people. From here on the rules are frozen. Any later
  change to them would be made after seeing results, and the paper would
  say so.

- **2026-12-14, repeat of one batch:** the labeller whose wtag-2 result
  was excluded by the speed rule (median 0.98 s) repeated wtag-2 in the
  same browser and emailed the result (median 2.0 s, 5 of 70 labels
  changed). Under the existing rule that the later copy of a run is kept,
  the repeat replaces the first attempt. The author decided to count it
  after seeing the agreement numbers of 2026-12-09; the paper says so.
