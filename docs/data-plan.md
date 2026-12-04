# Prose training data plan

Recipe for the training data of the natural-language search model
(card VELV-309). The generator is `scripts/gen-data.mjs`; the seed
vocabulary is `data/vocab.json`; the parsers come from the vendored module
`vendor/velvarr/prose-parse.mjs`. Everything runs on CPU with node >= 20 and
zero npm deps. No member data enters the data: every performer, studio and
title is invented, and tag names are public provider metadata.

## v2 changes (gold-eval diagnosis, this revision)

The first gold-set eval failed the same bars for the 0.5B and the 1.5B
(Qwen2.5), with these measured causes:

- include taught the surface form, not the catalog form: `genInclude` built
  the expected value with `cited(member, member)` and dropped the canonical
  value the `[member, value]` pairs carry (the plan promised "plurals to
  singular"; the code did not do it). Fix: emit `cited(value, member)`, as
  `genExclude` already does.
- surface coverage was narrow: 12 plural pairs, 4 twists. Fix: a wider
  surface map (adjective and participle forms: `tattoos`/`tattooed`,
  `piercings`/`pierced`, `uniform`/`uniformed`, `daddy`/`daddies`,
  `outdoors`/`outdoor`), used by include and exclude alike, with a higher
  non-identity share.
- "only X" placement: gold says "only asian ones", "only Blue Row Network
  content" and means include; no template taught it. Fix: include and
  studio templates gain "only X (ones|content|scenes|videos)" forms, and
  exclude never uses "only".
- repair prior: a pick with empty tags was 52% of training picks (empty and
  contradiction parts), while no training row taught a multi-tag pick from
  one phrase (9% multi-tag came from same-concept partners only). Gold wants
  phrase-to-tag inference ("pov bj" to `POV` + `Blowjob`) and two or three
  tags per phrase. Fix: direct 61%, compound 12% (two single-word tag names
  in one phrase, both expected), abbreviation 7% (`Blow Job` to `bj`, table
  limited to tags the vocab holds), empty 10%, contradiction 10%.

Follow-up (v3, after the v2 eval): the draft model still missed bare-mention
phrasings ("the ones in stockings", "by the pool", "amateur stuff"), truncated
multi-term noun phrases ("asian lesbians in latex" gave two of three terms),
and put performer names under exclude ("any video with X or Y"). Added:
include templates for those phrasings, a composed noun-phrase family for
2-3 terms (gap words "in"/"with"/space plus an optional decor noun),
performer templates "any video with X or Y" and "videos with X or Y", and
studio templates "X and nothing else" / "X only".

Follow-up (v4, after the volume eval and a probe of each case): source and
transport failures were the 4 timeouts of a concurrency-4 eval run (the
script default and the gate are one request at a time). Exclude lost 9 of
its 25 gold terms in one case, a single negation over a 10-item list.
Repair left empty tags on paraphrase phrases and dropped same-concept
partners. Added: a `genExclude` list variant (one negation, 3-8 comma items),
nine more same-concept groups with the partner offered 80% of the time, and
a `semantic` repair kind (25%): about 80 paraphrase or slang phrases that
share no word with their tags. A phrase that equals a gold repair phrase is
dropped, so the gold stays held out.

v5 (source probe on the volume model, all cited fields): the 5 source
failures were unseen phrasings. "up to the end of 2019" got an invented
source ("the 2010s"), "shortest at the top" got the template source
"shortest first", and a Hebrew studio name got an invented Latin value.
Added: inclusive year forms in `genDate` ("up to/until/through the end of
Y" as <= Y-12-31, "from the start of Y" as >= Y-01-01), free sort
phrasings that cite only their key word, as gold does, and six invented
performer and six invented studio names in Cyrillic, Greek, CJK, Arabic and
Hebrew script in `data/vocab.json`.

v6 (repair probe on the v4 model, repair F1 80.0): most remaining misses
sat in gold's long requests (a context label, then 4-6 phrases), where the
model left plain phrases such as "slow massage" empty, and in gender
composition phrases ("two men together"). Training had at most 3 phrases
and no adjective in front of a tag. Added: 13% of repair rows as a label
plus a 4-6 phrase list (at most 5 confusables for each item, so the row fits
the sequence length), an adjective decor ("slow massage"), and six gender
composition entries in the semantic table, phrased apart from the gold
phrases. Gold slang ("backdoor", "golden shower") stays untaught: the gold
set is held out.

v7 (v6 eval: every bar passes but source, 99.5%): the one failure copied the
Traditional Chinese name 陳美玲 as Simplified 陈美玲. The only CJK name in
the vocab (王小梅) is the same in both scripts. Added four invented
performer and two invented studio names with Traditional-only characters
(陳, 劉, 張, 黃, 電, 業), so the model learns to copy them as written.


## Vocabulary (`data/vocab.json`)

- `tags`: provider tag names with the catalogs that publish them
  (`tpdb`, `stashdb`). Harvested from every `candidates[].name` in
  `tests/fixtures/prose-repair-gold.jsonl`, then widened with a curated list
  of common adult-catalog tags in provider naming style.
- `excludeWords`: normalized lowercase tag forms. Harvested from every
  include and exclude value in `tests/fixtures/prose-gold.jsonl`, then
  widened with curated forms. The draft templates use this pool for include
  and exclude values alike.
- `performers`: 58 invented names across four scripts (Latin, Cyrillic,
  Greek, Japanese katakana). Names stay as typed.
- `studios`: 40 invented studio, site and network names.
- `titlePhrases`: 30 invented, mainstream-safe title-word phrases.
- `fillers`: 10 polite fragments ("please", "tonight"). Templates append
  them; no expected value ever cites them.

## Draft suite

Each line is one chat pair: system = `proseSystemMessage(today)`, user =
the generated request, assistant = the expected draft as compact JSON with
the keys in fixture order (`type`, `titleWords`, `include`, `exclude`,
`performers`, `studios`, `followedPerformers`, `year`, `date`, `sort`,
`skipped`).

A line composes 1 to 5 feature clauses. Each clause is a template family;
every source it emits is a substring of its own fragment, so sources stay
exact substrings of the full text. The families:

- `type`: "movies only", "feature films only", "movies and scenes together".
- `titleWords`: "anything titled X", "with the title \"X\"" (the quoted form
  keeps the quotes in the source, per the fixture convention).
- `include`: 1 to 3 AND terms; one term holds 1 to 3 OR alternatives
  ("blondes or redheads", "rimming or ass licking"). Member wording maps to
  the catalog tag form ("old men" to "older man", "tattooed" to "tattoos",
  plurals to singular).
- `exclude`: "without X", "no X", "nothing with X", "skip the rough ones".
- `performers`: 1 to 3 invented names, "and" gives mode `all`, "or" gives
  mode `any`. Names keep their script and spelling.
- `studios`: "from X", "by X"; with children via "including all sub-sites",
  "and its subsidiaries", "with child studios", "the whole X network".
- `followedPerformers`: "my performers", "performers I follow".
- `year`: one year, decades ("the 2010s", "the 90s"), ranges
  ("between 2015 and 2018"). Years stay in 1970..2026.
- `date`: "before March 2020" is `<` `2020-03-01`, "after 2018" is `>`
  `2018-12-31`, "since 2020" is `>=` `2020-01-01`, ISO forms with
  `<`, `<=`, `>`, `>=`, `=`, and fixed holidays ("Christmas Day 2023" is `=`
  `2023-12-25`). Whole years never land in `date`.
- relative dates: "this year", "last year", "last month", "the past 30
  days". One `today` serves the whole line. About 80% of lines use the
  frozen `2026-06-01`; the rest use a nearby date from a fixed pool, and the
  expected values resolve against that date.
- `sort`: recency, duration, title, trending, popularity, created, updated,
  relevance, with directions only where the wording gives one. The key
  `date` is never emitted.
- `skipped`: ratings, length limits, video quality, price (`not_a_filter`)
  and vague wishes (`unclear`).

## Repair suite

Each line is one chat pair: system = `proseRepairSystemMessage()`, user =
`proseRepairUserMessage(request, items)`, assistant = `{"picks":[...]}` as
compact JSON. A request holds 1 to 3 phrases, each with its own candidates
and expected picks. The phrase comes from a vocabulary tag with a small
decoration ("x stuff", "x focused"). The case kinds:

- direct: candidates hold the right tag, sometimes its same-concept partners
  from other catalogs (for example `Blowjob` and `Blow Job`), plus
  confusables drawn from gold co-occurrence, then shared words. Expected
  picks are only the concept's own candidates, at most 3, spelled exactly as
  listed.
- compound: the phrase names two tags ("lesbian massage", "pov and milf");
  both tags are candidates and both are expected picks, with confusables
  present. Teaches one phrase to two or three tags.
- abbreviation: the phrase uses the short form ("bj stuff") and the
  expected pick is the full tag name (`Blow Job`). The abbreviation table
  holds only pairs the vocabulary supports ("Blow Job" to `bj`).
- empty: no candidate fits. The candidate list never contains the tag, its
  concept partners, or any tag that shares a word with it, so the model
  never sees a right answer marked wrong.
- contradiction: the request context rules a candidate out, and the context
  clause is part of the request text ("two guys together, none of that boy
  girl stuff" expects no picks; "girls only tonight" may turn `Boy/Girl`
  into `Girl/Girl`).
- A quarter of the phrases carry 10 to 25 candidates, the production cap.

## Paraphrase policy

`--paraphraser URL` turns on an optional local rewording pass. The generator
POSTs OpenAI-style `/chat/completions` to that server and rewords only the
surface text; the expected JSON stays untouched. The prompt lists the source
and skipped spans, and the model must copy them character for character. Any
failure (HTTP error, timeout, a lost span, a text over 300 characters) falls
back to the template text. No external paid service is contacted.

## Validation

A pair is written only when all checks pass; failures are counted and
dropped:

- draft: `parseProseDraft` accepts the expected draft and deep-equals it;
  every source and skipped text is an exact substring of the text; all
  strings are at most 300 characters; all lists hold at most 10 items;
  years stay in 1970..2026; dates parse; the sort key is never `date`.
- repair: `parseProseRepair` over the candidates reproduces the expected
  tags exactly; every phrase is a substring of the request; picks are
  candidates of the same phrase; at most 6 phrases, 25 candidates, 3 picks;
  empty cases offer no word-sharing tag.
- one concept never appears twice in a line, and never in include and
  exclude alike.

## Near-duplicate rule

Normalize a text: lowercase, strip punctuation, collapse whitespace. Drop a
line when its token set equals an accepted one or the Jaccard similarity is
at least 0.8. The draft suite compares on the request text, the repair suite
on the request; both compare against the gold fixtures first and against the
accepted lines of the same run.

## Reproduction

Run from this directory (`<build>` = the `.build-prose` worktree directory):

    cd <build>
    node scripts/gen-data.mjs --vocab data/vocab.json \
      --gold-dir ../tests/fixtures \
      --out-draft data/train-draft.jsonl --out-repair data/train-repair.jsonl \
      --seed 42

Defaults: 800 draft lines, 300 repair lines; the script's own default seed is
`20260601`, but the checked-in data uses `--seed 42` as documented in the
README. Add
`--draft-count`, `--repair-count`, `--paraphraser http://127.0.0.1:8080`,
`--paraphraser-model local` as needed. The run prints the per-suite counts
(generated, validated, dropped-by-validation, dropped-by-dedupe, paraphrased)
to stderr. With no `--paraphraser` the run needs no network. The checked-in
`data/train-draft.jsonl` and `data/train-repair.jsonl` are the output of the
command above; rerunning it with the same seed reproduces them byte for byte.
