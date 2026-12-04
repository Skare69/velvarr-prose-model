// Training-data generator for the prose natural-language search model
// (card VELV-309). Builds validated draft and repair chat pairs from the
// seed vocabulary and the conventions of tests/fixtures. Zero deps,
// node >= 20, CPU only, no network unless --paraphraser is given.
//
//   node scripts/gen-data.mjs --vocab data/vocab.json \
//     --gold-dir ../tests/fixtures \
//     --out-draft data/train-draft.jsonl --out-repair data/train-repair.jsonl \
//     [--draft-count 800] [--repair-count 300] [--seed 20260601] \
//     [--paraphraser http://127.0.0.1:8080] [--paraphraser-model local]
//
// Every written pair passes the vendored parsers, the fixture conventions
// (exact source substrings, year range, no "date" sort key, caps) and the
// near-duplicate rule (token sets equal or Jaccard >= 0.8 against the gold
// fixtures and the already-accepted lines).

import { readFileSync, writeFileSync } from "node:fs";
import {
  parseProseDraft,
  parseProseRepair,
  proseSystemMessage,
  proseRepairSystemMessage,
  proseRepairUserMessage,
} from "../vendor/velvarr/prose-parse.mjs";

// ---- CLI -----------------------------------------------------------------

function arg(name) {
  const argv = process.argv.slice(2);
  const i = argv.indexOf(`--${name}`);
  if (i >= 0 && argv[i + 1] !== undefined) return argv[i + 1];
  const eq = argv.find((a) => a.startsWith(`--${name}=`));
  if (eq !== undefined) return eq.slice(eq.indexOf("=") + 1);
  return undefined;
}

const vocabPath = arg("vocab");
const goldDir = arg("gold-dir");
const outDraft = arg("out-draft");
const outRepair = arg("out-repair");
const draftCount = Number(arg("draft-count") ?? 800);
const repairCount = Number(arg("repair-count") ?? 300);
const seed = Number(arg("seed") ?? 20260601);
const paraphraserUrl = arg("paraphraser");
const paraphraserModel = arg("paraphraser-model") ?? "local";

for (const [name, value] of [
  ["--vocab", vocabPath],
  ["--gold-dir", goldDir],
  ["--out-draft", outDraft],
  ["--out-repair", outRepair],
])
  if (!value) {
    console.error(`gen-data: ${name} is required`);
    process.exit(2);
  }

// ---- deterministic RNG ----------------------------------------------------

function mulberry32(a) {
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const rng = mulberry32(seed);
const int = (min, max) => min + Math.floor(rng() * (max - min + 1));
const pick = (list) => list[Math.floor(rng() * list.length)];
const chance = (p) => rng() < p;
function shuffle(list) {
  const out = [...list];
  for (let i = out.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [out[i], out[j]] = [out[j], out[i]];
  }
  return out;
}
/** Weighted pick without replacement: items are [weight, value] pairs. */
function pickWeighted(entries, n) {
  const pool = [...entries];
  const out = [];
  while (out.length < n && pool.length > 0) {
    let total = 0;
    for (const [w] of pool) total += w;
    let roll = rng() * total;
    let idx = 0;
    for (; idx < pool.length; idx++) {
      roll -= pool[idx][0];
      if (roll <= 0) break;
    }
    if (idx >= pool.length) idx = pool.length - 1;
    out.push(pool[idx][1]);
    pool.splice(idx, 1);
  }
  return out;
}

// ---- dedupe helpers --------------------------------------------------------

const fold = (s) => s.toLowerCase().replace(/\s+/g, " ").trim();
const tokenSet = (s) =>
  new Set(
    s
      .toLowerCase()
      // strip punctuation without a space, like verify-dataset.mjs and the
      // plan's "strip punctuation": "pantyhose-free" glues to one token
      .replace(/[^\p{L}\p{N}\s]/gu, "")
      .split(/\s+/)
      .filter(Boolean),
  );
const jaccard = (a, b) => {
  let inter = 0;
  for (const t of a) if (b.has(t)) inter++;
  return inter / (a.size + b.size - inter);
};
const isNearDup = (set, seen) => {
  for (const other of seen) {
    if (other.size === set.size) {
      let same = true;
      for (const t of set) if (!other.has(t)) { same = false; break; }
      if (same) return true;
    }
    if (jaccard(set, other) >= 0.8) return true;
  }
  return false;
};

// ---- shared vocab tables ---------------------------------------------------

const CONCEPT_GROUPS = [
  ["outdoor", "outdoors"],
  ["blowjob", "blow job"],
  ["deepthroat", "deep throat"],
  ["squirting", "squirt"],
  ["gangbang", "gang bang"],
  ["striptease", "strip tease"],
  ["rimming", "ass licking"],
  ["doggystyle", "doggy style"],
  // v4: more same-concept pairs from the vocab; gold expects both names
  ["stepsister", "step sister"],
  ["pussy licking", "cunnilingus"],
  ["pee", "peeing"],
  ["tattoo", "tattoos"],
  ["piercing", "piercings"],
  ["high heels", "heels"],
  ["big butt", "big ass"],
  ["big cock", "big dick"],
  ["sex toys", "toys"],
];
const conceptOf = (() => {
  const map = new Map();
  CONCEPT_GROUPS.forEach((group, id) => {
    for (const name of group) map.set(fold(name), id);
  });
  return (name) => map.get(fold(name)) ?? null;
})();
const groupMembers = (id) =>
  id === null ? [] : CONCEPT_GROUPS[id].map(fold);

// ---- load vocab and gold ---------------------------------------------------

const vocab = JSON.parse(readFileSync(vocabPath, "utf8"));
const TAGS = vocab.tags.map((t) => ({ ...t, key: fold(t.name) }));
const tagByKey = new Map(TAGS.map((t) => [t.key, t]));

const goldLines = (name) =>
  readFileSync(`${goldDir.replace(/\/+$/, "")}/${name}`, "utf8")
    .split("\n")
    .filter((l) => l.trim() !== "")
    .map((l) => JSON.parse(l));
const goldDraft = goldLines("prose-gold.jsonl");
const goldRepair = goldLines("prose-repair-gold.jsonl");

const goldDraftSets = goldDraft.map((l) => tokenSet(l.text));
const goldRepairSets = goldRepair.map((l) => tokenSet(l.request));

// Candidate confusability from the gold repair lines: tags listed next to
// each other are plausible confusions of the same family.
const coTags = new Map(); // tag key -> Map(other key -> count)
for (const line of goldRepair) {
  for (const item of line.items) {
    const keys = [...new Set(item.candidates.map((c) => fold(c.name)))].filter(
      (k) => tagByKey.has(k),
    );
    for (const a of keys)
      for (const b of keys) {
        if (a === b) continue;
        const m = coTags.get(a) ?? new Map();
        m.set(b, (m.get(b) ?? 0) + 1);
        coTags.set(a, m);
      }
  }
}

const STOP_WORDS = new Set(
  ("and are but for from get gets getting has her him his lot lots many more not " +
    "one some the their them they very who with without into stuff only that this")
    .split(" "),
);
const words = (s) =>
  fold(s)
    .split(/[^\p{L}\p{N}]+/u)
    .filter((w) => w.length >= 3 && !STOP_WORDS.has(w));

const shareWords = (a, b) => {
  const wa = new Set(words(a));
  return words(b).some((w) => wa.has(w));
};

/** Every tag key that shares a word with the given tag name: a model could
 * rightly pick these, so near-match cases must never offer them as wrong. */
function wordSharingKeys(tag) {
  const out = [];
  for (const t of TAGS) if (shareWords(t.name, tag.name)) out.push(t.key);
  return out;
}

/** Plausible confusable tags for one tag key: gold co-occurrence first, then
 * shared words, then distinct vocab tags. Excludes given keys. */
function confusablesOf(key, exclude, n) {
  const out = [];
  const seen = new Set([key, ...exclude]);
  const add = (k) => {
    if (seen.has(k) || out.length >= n) return;
    seen.add(k);
    out.push(k);
  };
  const co = [...(coTags.get(key) ?? new Map().entries())]
    .sort((a, b) => b[1] - a[1])
    .map(([k]) => k);
  for (const k of co) add(k);
  const own = new Set(words(tagByKey.get(key).name));
  for (const t of TAGS) {
    if (out.length >= n) break;
    if (seen.has(t.key)) continue;
    if (words(t.name).some((w) => own.has(w))) add(t.key);
  }
  for (const t of shuffle(TAGS)) {
    if (out.length >= n) break;
    add(t.key);
  }
  return out;
}

// ---- today ------------------------------------------------------------------

const FIXED_TODAY = "2026-06-01";
const TODAY_POOL = [
  "2026-05-15", "2026-06-20", "2026-04-03", "2026-07-11", "2025-12-28",
  "2026-01-10", "2026-03-22", "2026-08-30", "2026-02-14", "2025-11-05",
];
const pickToday = () => (chance(0.8) ? FIXED_TODAY : pick(TODAY_POOL));

const iso = (y, m, d) =>
  `${y}-${String(m).padStart(2, "0")}-${String(d).padStart(2, "0")}`;
const utc = (s) => {
  const [y, m, d] = s.split("-").map(Number);
  return Date.UTC(y, m - 1, d);
};
const addDays = (ms, n) => ms + n * 86400000;
const isoOfMs = (ms) => {
  const t = new Date(ms);
  return iso(t.getUTCFullYear(), t.getUTCMonth() + 1, t.getUTCDate());
};
const lastDay = (y, m) => new Date(Date.UTC(y, m, 0)).getUTCDate();
const MONTHS = [
  "January", "February", "March", "April", "May", "June",
  "July", "August", "September", "October", "November", "December",
];

// ---- draft generation --------------------------------------------------------

const DRAFT_KEYS = [
  "type", "titleWords", "include", "exclude", "performers", "studios",
  "followedPerformers", "year", "date", "sort", "skipped",
];
const emptyDraft = () => ({
  type: null,
  titleWords: null,
  include: [],
  exclude: [],
  performers: { mode: "all", names: [] },
  studios: { names: [], withChildren: null },
  followedPerformers: null,
  year: null,
  date: null,
  sort: null,
  skipped: [],
});

const cited = (value, source) => ({ value, source });

const WORD_POOL = vocab.excludeWords; // normalized tag forms for include/exclude
const PLURAL_MEMBER = new Map(
  [
    ["blonde", "blondes"], ["redhead", "redheads"], ["brunette", "brunettes"],
    ["latina", "latinas"], ["milf", "milfs"], ["cougar", "cougars"],
    ["twink", "twinks"], ["condom", "condoms"], ["nurse", "nurses"],
    ["maid", "maids"], ["amateur", "amateurs"], ["teen", "teens"],
    ["daddy", "daddies"], ["lesbian", "lesbians"], ["outdoors", "outdoor"],
    ["tattoos", "tattooed"], ["piercings", "pierced"], ["uniform", "uniformed"],
    ["threesome", "threesomes"],
  ].map(([v, m]) => [v, m]),
);
// Member-wording templates for include clauses; identity stays the majority
// so the frag reads naturally, the rest teach placement ("only asian ones"
// is an include, never an exclude).
const INCLUDE_TEMPLATES = [
  (f) => f,
  (f) => f,
  (f) => f,
  (f) => `only ${f}`,
  (f) => `only ${f} ones`,
  (f) => `${f} content`,
  (f) => `just ${f} videos`,
  (f) => `the ${f} ones`,
  (f) => `the ones in ${f}`,
  (f) => `by the ${f}`,
  (f) => `${f} stuff`,
];
// v3: several include terms in one noun phrase, the way gold composes them
// ("asian lesbians in latex", "amateur pool parties"); each member stays an
// exact substring of the composed frag.
const INCLUDE_GAPS = [" ", " in ", " with "];
const INCLUDE_DECOR = ["content", "parties", "scenes", "sessions", "ones", ""];
const TWISTS = [
  ["old men", "older man"],
  ["young guy", "twink"],
  ["young guys", "twink"],
  ["assfucked", "anal"],
];
// "X or Y" alternatives of ONE include term: [member words, normalized value].
const OR_GROUPS = [
  [["blondes", "blonde"], ["redheads", "redhead"]],
  [["brunette", "brunette"], ["black hair", "black hair"]],
  [["blondes", "blonde"], ["redheads", "redhead"], ["brunettes", "brunette"]],
  [["outdoor", "outdoors"], ["pool", "pool"]],
  [["anal", "anal"], ["double penetration", "double penetration"]],
  [["milf", "milf"], ["cougar", "cougar"]],
  [["lesbian", "lesbian"], ["solo", "solo"]],
  [["blowjob", "blowjob"], ["blow job", "blow job"]],
  [["squirting", "squirting"], ["squirt", "squirt"]],
  [["gangbang", "gangbang"], ["gang bang", "gang bang"]],
  [["rimming", "rimming"], ["ass licking", "ass licking"]],
  [["deepthroat", "deepthroat"], ["deep throat", "deep throat"]],
  [["striptease", "striptease"], ["strip tease", "strip tease"]],
  [["doggystyle", "doggystyle"], ["doggy style", "doggy style"]],
  [["tattooed", "tattoos"], ["pierced", "piercings"]],
];

// Each feature builder returns one clause: { frag, apply(draft, today) }.
// `frag` becomes part of the text; every source is a substring of frag.

const TYPE_VARIANTS = [
  ["movies only", "movie", "movies"],
  ["just the movies", "movie", "movies"],
  ["only movies", "movie", "movies"],
  ["feature films only", "movie", "feature films"],
  ["filter to movies", "movie", "movies"],
  ["movies", "movie", "movies"],
  ["scenes only", "scene", "scenes"],
  ["individual scenes", "scene", "scenes"],
  ["scene view only", "scene", "scene"],
  ["only scenes", "scene", "scenes"],
  ["scenes", "scene", "scenes"],
  ["movies and scenes together", "all", "movies and scenes"],
  ["both movies and scenes", "all", "movies and scenes"],
  ["movies as well as scenes", "all", "movies as well as scenes"],
  ["movies and scenes mixed", "all", "movies and scenes"],
];

const TITLE_TEMPLATES = [
  (p) => [`anything titled ${p}`, p],
  (p) => [`something called ${p}`, p],
  (p) => [`the one named ${p}`, p],
  (p) => [`titled ${p}`, p],
  (p) => [`whatever is called ${p}`, p],
  (p) => [`with the title "${p}"`, `"${p}"`],
];

function genType() {
  const [frag, value, source] = pick(TYPE_VARIANTS);
  return { frag, apply: (d) => { d.type = cited(value, source); } };
}

function genTitleWords() {
  const phrase = pick(vocab.titlePhrases);
  const [frag, source] = pick(TITLE_TEMPLATES)(phrase);
  return {
    frag,
    apply: (d) => { d.titleWords = cited(phrase, source); },
  };
}

function genInclude() {
  const terms = int(1, 3);
  const built = [];
  for (let t = 0; t < terms; t++) {
    let memberPairs;
    if (chance(0.35)) memberPairs = pick(OR_GROUPS);
    else {
      const value = pick(WORD_POOL);
      const member = chance(0.55) ? (PLURAL_MEMBER.get(value) ?? value) : value;
      memberPairs = [[member, value]];
    }
    built.push(memberPairs);
  }
  const frags = [];
  const apply = (d) => {
    for (const memberPairs of built) {
      // The expected value is the catalog form; the source stays the member
      // wording, an exact substring of the frag (v2: the old code emitted
      // cited(member, member), which taught the surface form as the value).
      const alts = memberPairs.map(([m, v]) => cited(v ?? m, m));
      d.include.push({ alternatives: alts });
    }
  };
  if (terms >= 2 && built.every((p) => p.length === 1) && chance(0.3)) {
    // gold style: the ones tagged "nurse" and "maid" (single-alternative
    // terms only: every alternative source must stay inside the frag)
    const flat = built.map((p) => p[0][0]);
    frags.push(`the ones tagged ${flat.map((m) => `"${m}"`).join(" and ")}`);
  } else if (terms >= 2 && built.every((p) => p.length === 1) && chance(0.25)) {
    // v3 gold style: terms juxtaposed in one noun phrase
    // ("asian lesbians in latex", "amateur pool parties")
    const members = built.map((p) => p[0][0]);
    let frag = members[0];
    for (let i = 1; i < members.length; i++)
      frag += pick(INCLUDE_GAPS) + members[i];
    const decor = pick(INCLUDE_DECOR);
    if (decor) frag += ` ${decor}`;
    frags.push(frag);
  } else {
    for (const memberPairs of built)
      frags.push(pick(INCLUDE_TEMPLATES)(memberPairs.map(([m]) => m).join(" or ")));
  }
  return { frag: frags.join(", "), apply };
}

const EXCLUDE_TEMPLATES = [
  (m) => `without ${m}`,
  (m) => `no ${m}`,
  (m) => `not into ${m}`,
  (m) => `nothing with ${m}`,
  (m) => `but not ${m}`,
  (m) => `exclude ${m}`,
  (m) => `minus ${m}`,
  (m) => `${m}-free`,
];
const EXCLUDE_PLURAL_OK = ["rough", "group", "solo", "anal", "toys"];

function genExclude() {
  if (chance(0.15)) {
    // v4 gold style: one negation over a long comma list ("without a, b, c")
    const vals = shuffle(WORD_POOL).slice(0, int(3, 8));
    const members = vals.map((v) => (chance(0.55) ? (PLURAL_MEMBER.get(v) ?? v) : v));
    const head = pick(["without", "no", "nothing with", "exclude"]);
    return {
      frag: `${head} ${members.join(", ")}`,
      apply: (d) => {
        vals.forEach((v, i) => d.exclude.push(cited(v, members[i])));
      },
    };
  }
  const n = int(1, 2);
  const frags = [];
  const values = [];
  for (let i = 0; i < n; i++) {
    let member, value;
    if (chance(0.15)) {
      const [m, v] = pick(TWISTS);
      member = m;
      value = v;
    } else {
      value = pick(WORD_POOL);
      member = chance(0.55) ? (PLURAL_MEMBER.get(value) ?? value) : value;
    }
    let frag;
    if (chance(0.1) && EXCLUDE_PLURAL_OK.includes(value))
      frag = `skip the ${member} ones`;
    else frag = pick(EXCLUDE_TEMPLATES)(member);
    frags.push(frag);
    values.push([value, member]);
  }
  return {
    frag: frags.join(", "),
    apply: (d) => {
      for (const [value, member] of values) d.exclude.push(cited(value, member));
    },
  };
}

function genPerformers() {
  const n = int(1, 3);
  const names = shuffle(vocab.performers).slice(0, n);
  const any = chance(0.4);
  const joined = (tmpl) => tmpl(names);
  const ALL = [
    (ns) => ns.join(" and "),
    (ns) => (ns.length === 2 ? `both ${ns[0]} and ${ns[1]}` : ns.join(", ").replace(/, ([^,]*)$/, " and $1")),
    (ns) => (ns.length === 2 ? `${ns[0]} and ${ns[1]} together` : `${ns.join(" and ")} together`),
    (ns) => `with ${ns.join(" and ")}`,
  ];
  const ANY = [
    (ns) => ns.join(" or "),
    (ns) => (ns.length === 2 ? `either ${ns[0]} or ${ns[1]}` : ns.join(" or ")),
    (ns) => (ns.length === 2 ? `${ns[0]} or ${ns[1]}, either works` : ns.join(" or ")),
    (ns) => `any video with ${ns.join(" or ")}`,
    (ns) => `videos with ${ns.join(" or ")}`,
  ];
  const frag =
    n === 1
      ? pick([
          `starring ${names[0]}`,
          `with ${names[0]}`,
          `featuring ${names[0]}`,
          `${names[0]} only`,
        ])
      : joined(pick(any ? ANY : ALL));
  return {
    frag,
    apply: (d) => {
      d.performers.mode = any ? "any" : "all";
      d.performers.names = names.map((nm) => cited(nm, nm));
    },
  };
}

function genStudios() {
  const n = int(1, 2);
  const names = shuffle(vocab.studios).slice(0, n);
  const WITH_CHILDREN = [
    (s) => [`${s} including all sub-sites`, `including all sub-sites`],
    (s) => [`${s} and its subsidiaries`, `and its subsidiaries`],
    (s) => [`${s} with child studios`, `with child studios`],
    (s) => [`${s} with its sub-sites`, `with its sub-sites`],
    (s) => [`${s} and their sub-sites`, `and their sub-sites`],
    (s) => [`${s}, child sites too`, `child sites too`],
    (s) => [`the whole ${s} network`, `the whole ${s} network`],
  ];
  let frag, wcSource = null;
  if (chance(0.5)) {
    const [f, src] = pick(WITH_CHILDREN)(names[0]);
    frag = f;
    wcSource = src;
  } else {
    frag = names.length === 1
      ? pick([`from ${names[0]}`, `by ${names[0]}`, `released by ${names[0]}`,
          `only ${names[0]} content`, `just ${names[0]} videos`,
          `${names[0]} and nothing else`, `${names[0]} only`])
      : `from ${names.join(" or ")}`;
  }
  return {
    frag,
    apply: (d) => {
      d.studios.names = names.map((nm) => cited(nm, nm));
      if (wcSource) d.studios.withChildren = { source: wcSource };
    },
  };
}

const FOLLOWED_VARIANTS = [
  ["performers I follow", "performers I follow"],
  ["my performers", "my performers"],
  ["from the performers I follow", "performers I follow"],
  ["my followed performers", "my followed performers"],
];

function genFollowed() {
  const [frag, source] = pick(FOLLOWED_VARIANTS);
  return {
    frag,
    apply: (d) => { d.followedPerformers = { source }; },
  };
}

function genYear() {
  const mode = pick(["single", "single", "decade", "decade", "range"]);
  let frag, source, from, to;
  if (mode === "single") {
    const y = int(1970, 2026);
    from = to = y;
    frag = pick([`from ${y}`, `released in ${y}`, `made in ${y}`]);
    source = `${y}`;
  } else if (mode === "decade") {
    const start = int(197, 201) * 10; // 1970..2010, so the decade ends by 2019
    from = start;
    to = start + 9;
    const two = chance(0.35) && start >= 1980 && start % 100 !== 0;
    const word = two ? `the ${start % 100}s` : `the ${start}s`;
    frag = chance(0.5) ? word : `from ${word}`;
    source = word;
  } else {
    const a = int(1970, 2024);
    const b = a + int(1, 6);
    from = a;
    to = Math.min(b, 2026);
    const fa = `${a}`;
    const fb = `${to}`;
    frag = pick([`between ${fa} and ${fb}`, `from ${fa} to ${fb}`, `released ${fa}-${fb}`]);
    source = frag;
  }
  return {
    frag,
    apply: (d) => { d.year = { from, to, source }; },
  };
}

function genDate(todayMs) {
  const kind = pick(["month", "yearword", "iso", "holiday", "relative"]);
  let frag, op, date, source;
  if (kind === "relative") {
    const todayIso = isoOfMs(todayMs);
    const y = Number(todayIso.slice(0, 4));
    const prev = new Date(todayMs);
    prev.setUTCDate(1);
    const py = prev.getUTCFullYear();
    const pm = prev.getUTCMonth(); // 0-based
    const rel = pick([
      { frag: "before " + MONTHS[pm] + " " + py, op: "<", date: iso(py, pm + 1, 1), source: "before " + MONTHS[pm] + " " + py },
      { frag: "since " + y, op: ">=", date: iso(y, 1, 1), source: "since " + y },
      { frag: "the past 30 days", op: ">=", date: isoOfMs(addDays(todayMs, -30)), source: "the past 30 days" },
      { frag: "from the past 30 days", op: ">=", date: isoOfMs(addDays(todayMs, -30)), source: "the past 30 days" },
    ]);
    ({ frag, op, date, source } = rel);
  } else if (kind === "month") {
    const y = int(1970, 2026);
    const m = int(1, 12);
    const month = MONTHS[m - 1];
    if (chance(0.5)) {
      frag = source = `before ${month} ${y}`;
      op = "<";
      date = iso(y, m, 1);
    } else {
      frag = source = `after ${month} ${y}`;
      op = ">";
      date = iso(y, m, lastDay(y, m));
    }
  } else if (kind === "yearword") {
    const y = int(1970, 2026);
    // v5: inclusive forms ("up to the end of 2019" is <= 2019-12-31)
    const form = pick([
      ["before", "<", 1], ["after", ">", 12], ["since", ">=", 1],
      ["up to the end of", "<=", 12], ["until the end of", "<=", 12],
      ["through the end of", "<=", 12], ["from the start of", ">=", 1],
    ]);
    frag = source = `${form[0]} ${y}`;
    op = form[1];
    date = form[2] === 1 ? iso(y, 1, 1) : iso(y, 12, 31);
  } else if (kind === "iso") {
    const y = int(1970, 2026);
    const m = int(1, 12);
    const dd = int(1, lastDay(y, m));
    const d = iso(y, m, dd);
    const form = pick([
      ["before", "<"], ["on or before", "<="], ["after", ">"],
      ["on or after", ">="], ["released on", "="], ["exactly", "="],
    ]);
    frag = source = `${form[0]} ${d}`;
    op = form[1];
    date = d;
  } else {
    const y = int(1970, 2026);
    const holiday = pick([
      ["for Christmas Day", "12-25"],
      ["on Halloween", "10-31"],
      ["for New Year's Day", "01-01"],
      ["for Valentine's Day", "02-14"],
    ]);
    frag = source = `${holiday[0]} ${y}`;
    op = "=";
    date = `${y}-${holiday[1]}`;
  }
  return {
    frag,
    apply: (d) => { d.date = { operation: op, date, source }; },
  };
}

// [frag, key, direction|null, sourceOverride?]
const SORT_VARIANTS = [
  ["newest first", "recency", "desc"],
  ["latest first", "recency", "desc"],
  ["oldest first", "recency", "asc"],
  ["sort by release date", "recency", null, "release date"],
  ["by release date", "recency", null, "release date"],
  ["longest first", "duration", "desc"],
  ["shortest first", "duration", "asc"],
  ["sort by duration", "duration", null, "duration"],
  ["titles A to Z", "title", "asc", "A to Z"],
  ["A to Z by title", "title", "asc", "A to Z"],
  ["Z to A", "title", "desc"],
  ["titles Z to A", "title", "desc", "Z to A"],
  ["trending now", "trending", null, "trending"],
  ["what is trending", "trending", null, "trending"],
  ["most popular first", "popularity", null],
  ["by popularity", "popularity", null, "popularity"],
  ["recently added to the catalog", "created", null, "recently added"],
  ["recently added", "created", null],
  ["recently updated", "updated", null],
  ["recently updated ones", "updated", null, "recently updated"],
  ["sort by relevance", "relevance", null, "relevance"],
  // v5: free phrasings cite only their key word, the way gold does
  ["shortest ones at the top", "duration", "asc", "shortest"],
  ["the shortest up top", "duration", "asc", "shortest"],
  ["longest at the top", "duration", "desc", "longest"],
  ["the newest ones up top", "recency", "desc", "newest"],
  ["oldest ones at the top", "recency", "asc", "oldest"],
  ["recent ones", "recency", "desc", "recent"],
  ["latest ones", "recency", "desc", "latest"],
  ["in alphabetical order", "title", "asc", "alphabetical order"],
  ["reverse alphabetical order", "title", "desc", "reverse alphabetical"],
];

function genSort() {
  const [frag, key, direction, override] = pick(SORT_VARIANTS);
  return {
    frag,
    apply: (d) => {
      d.sort = { key, direction, source: override ?? frag };
    },
  };
}

const SKIP_POOLS = [
  [
    "rated above 4 stars", "4 stars and up", "rated 4 stars or higher",
    "over 30 minutes", "longer than an hour", "under 10 minutes",
    "at least 20 minutes", "over an hour long", "4k only", "in 4k",
    "1080p only", "hd quality", "in hd", "free only", "under 10 dollars",
    "on sale", "free to watch",
  ].map((text) => [text, "not_a_filter"]),
  [
    "something good", "you know what I like", "the usual", "something special",
    "whatever fits",
  ].map((text) => [text, "unclear"]),
];

function genSkipped() {
  const n = int(1, 2);
  const picks = [];
  for (let i = 0; i < n; i++) {
    const pool = pick(SKIP_POOLS);
    const entry = pick(pool);
    if (!picks.some((p) => p[0] === entry[0])) picks.push(entry);
  }
  return {
    frag: picks.map((p) => p[0]).join(", "),
    apply: (d) => {
      for (const [text, reason] of picks) d.skipped.push({ text, reason });
    },
  };
}

const RELATIVE_WRAPPERS = [
  ["this year only", "this year"],
  ["this year", "this year"],
  ["from this year", "this year"],
  ["just last year", "last year"],
  ["last year's stuff", "last year"],
  ["released last month", "last month"],
  ["last month", "last month"],
];

function genRelativeYear(todayIso) {
  const [frag, source] = pick(RELATIVE_WRAPPERS);
  const y = Number(todayIso.slice(0, 4));
  const apply = (d) => {
    if (source === "this year") d.year = { from: y, to: y, source };
    else if (source === "last year") d.year = { from: y - 1, to: y - 1, source };
    else {
      const prev = new Date(utc(todayIso));
      prev.setUTCDate(1);
      prev.setUTCMonth(prev.getUTCMonth() - 1); // rolls back over New Year
      d.date = {
        operation: ">=",
        date: iso(prev.getUTCFullYear(), prev.getUTCMonth() + 1, 1),
        source,
      };
    }
  };
  return { frag, apply };
}

// Compose one draft line from 1..5 feature clauses.

const FEATURE_WEIGHTS = [
  [6, genType],
  [7, genTitleWords],
  [15, genInclude],
  [10, genExclude],
  [9, genPerformers],
  [7, genStudios],
  [4, genFollowed],
  [8, genYear],
  [9, (todayMs) => genDate(todayMs)],
  [10, genSort],
  [6, genSkipped],
  [5, null], // relative year/date, needs the chosen today first
];
const INTROS = ["show me", "I want", "looking for", "give me", "find me"];

function buildDraftLineOnce() {
  const dist = pick([
    1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 4, 4, 5,
  ]);
  const today = pickToday();
  const todayMs = utc(today);
  const builders = pickWeighted(FEATURE_WEIGHTS, dist).map((b) => b ?? (() => genRelativeYear(today)));
  const clauses = builders.map((b) => b(todayMs));
  const draft = emptyDraft();
  for (const clause of clauses) clause.apply(draft, today);
  // one concept must not appear twice, and never in include and exclude alike
  const seen = new Set();
  for (const term of draft.include)
    for (const alt of term.alternatives) {
      const key = fold(alt.value);
      if (seen.has(key)) return null;
      seen.add(key);
    }
  for (const x of draft.exclude) {
    const key = fold(x.value);
    if (seen.has(key)) return null;
    seen.add(key);
  }
  const frags = shuffle(clauses.map((c) => c.frag));
  let text = chance(0.25) ? `${pick(INTROS)} ` : "";
  text += frags.join(", ");
  if (chance(0.35)) {
    const filler = pick(vocab.fillers);
    if (!clauses.some((c) => c.frag === filler)) text += `, ${filler}`;
  }
  return { text, today, expected: draft };
}

function genDraftLine() {
  for (let tries = 0; tries < 8; tries++) {
    const line = buildDraftLineOnce();
    if (line !== null) return line;
  }
  return null;
}

// ---- draft validation --------------------------------------------------------

const ISO_RE = /^\d{4}-\d{2}-\d{2}$/;
function validISO(s) {
  if (!ISO_RE.test(s)) return false;
  const [y, m, d] = s.split("-").map(Number);
  return y >= 1 && m >= 1 && m <= 12 && d >= 1 && d <= lastDay(y, m);
}

function* stringsOf(value) {
  if (typeof value === "string") yield value;
  else if (Array.isArray(value)) for (const v of value) yield* stringsOf(v);
  else if (value !== null && typeof value === "object")
    for (const v of Object.values(value)) yield* stringsOf(v);
}

function collectSources(expected) {
  const spans = [];
  if (expected.type) spans.push(expected.type.source);
  if (expected.titleWords) spans.push(expected.titleWords.source);
  for (const term of expected.include)
    for (const alt of term.alternatives) spans.push(alt.source);
  for (const x of expected.exclude) spans.push(x.source);
  for (const n of expected.performers.names) spans.push(n.source);
  for (const s of expected.studios.names) spans.push(s.source);
  if (expected.studios.withChildren) spans.push(expected.studios.withChildren.source);
  if (expected.followedPerformers) spans.push(expected.followedPerformers.source);
  if (expected.year) spans.push(expected.year.source);
  if (expected.date) spans.push(expected.date.source);
  if (expected.sort) spans.push(expected.sort.source);
  for (const s of expected.skipped) spans.push(s.text);
  return spans;
}

function deepEq(a, b) {
  if (a === b) return true;
  if (Array.isArray(a) && Array.isArray(b)) {
    if (a.length !== b.length) return false;
    return a.every((v, i) => deepEq(v, b[i]));
  }
  if (a !== null && b !== null && typeof a === "object" && typeof b === "object") {
    const ka = Object.keys(a);
    const kb = Object.keys(b);
    if (ka.length !== kb.length) return false;
    return ka.every((k) => k in b && deepEq(a[k], b[k]));
  }
  return false;
}

function validateDraft(text, expected) {
  const problems = [];
  if (JSON.stringify(Object.keys(expected)) !== JSON.stringify(DRAFT_KEYS))
    problems.push("key order");
  if (text.length > 300) problems.push("text too long");
  for (const s of stringsOf(expected))
    if (s.length > 300) problems.push("string too long");
  if (expected.include.length > 10) problems.push("too many include terms");
  for (const term of expected.include)
    if (term.alternatives.length > 10) problems.push("too many alternatives");
  if (expected.exclude.length > 10) problems.push("too many excludes");
  if (expected.performers.names.length > 10) problems.push("too many performers");
  if (expected.studios.names.length > 10) problems.push("too many studios");
  if (expected.skipped.length > 10) problems.push("too many skipped");
  for (const span of collectSources(expected))
    if (!text.includes(span)) problems.push(`source not substring: ${JSON.stringify(span.slice(0, 40))}`);
  if (expected.year) {
    const { from, to } = expected.year;
    if (from < 1970 || to > 2026 || from > to) problems.push("year out of range");
  }
  if (expected.date && !validISO(expected.date.date)) problems.push("bad date");
  if (expected.sort && expected.sort.key === "date") problems.push('sort key "date"');
  const parsed = parseProseDraft(expected);
  if (!parsed.ok) problems.push(`parse: ${parsed.reason}`);
  else if (!deepEq(parsed.draft, expected)) problems.push("parse mismatch");
  return problems;
}

// ---- repair generation --------------------------------------------------------

const DECOR_ADJ = ["slow", "lazy", "quick", "gentle", "long"];
const PHRASE_DECOR = [
  (tl) => tl,
  (tl) => `${tl} stuff`,
  (tl) => `${tl} focused`,
  // v6: an adjective in front of the tag words ("slow massage")
  (tl) => `${pick(DECOR_ADJ)} ${tl}`,
];
// v6: gold's long requests are a context label and a list of 4-6 phrases
const LIST_LABELS = [
  "date night plan", "weekend wishlist", "tonight's lineup",
  "my list for later", "rainy day picks", "late night queue",
];
const REQUEST_TEMPLATES = [
  (p) => `need something with ${p} tonight`,
  (p) => `show me ${p} content`,
  (p) => `tonight I want ${p}`,
  (p) => `in the mood for ${p}`,
  (p) => `give me ${p} videos`,
  (p) => `looking for ${p} today`,
  (p) => `I really want ${p} right now`,
];
const MULTI_JOINS = [" and also ", " plus ", " and then "];

function tagEntry(key) {
  return tagByKey.get(key);
}

/** Direct case: candidates hold the right tag(s) plus confusables. */
function repairDirect() {
  const tag = pick(TAGS);
  const group = conceptOf(tag.name);
  const offered = [tag];
  const partners = group === null ? [] : CONCEPT_GROUPS[group].map(fold).filter((k) => k !== tag.key && tagByKey.has(k));
  if (partners.length > 0 && chance(0.8))
    offered.push(tagByKey.get(pick(partners)));
  const nConf = chance(0.25) ? int(10, 24) : int(3, 6);
  const confKeys = confusablesOf(
    tag.key,
    offered.map((t) => t.key),
    nConf,
  ).map((k) => tagByKey.get(k));
  let candidates = shuffle([...offered, ...confKeys]);
  const expectedTags = (group === null
    ? candidates.filter((c) => c.key === tag.key)
    : candidates.filter((c) => conceptOf(c.name) === group)
  )
    .slice(0, 3)
    .map((c) => c.name);
  // a near-match that shares a word with the phrase would be a right answer
  // the model could defend: never offer one that is not an expected pick
  const expectedKeys = new Set(expectedTags.map(fold));
  candidates = candidates.filter(
    (c) => !shareWords(c.name, tag.name) || expectedKeys.has(c.key),
  );
  if (candidates.length < 3) return null;
  const phrase = pick(PHRASE_DECOR)(fold(tag.name));
  const request = pick(REQUEST_TEMPLATES)(phrase);
  return {
    request,
    phrase,
    candidates,
    expectedTags,
    kind: "direct",
    sourceKey: tag.key,
  };
}

/** Empty case: no candidate fits, and none is the concept of the phrase. */
function repairEmpty() {
  const tag = pick(TAGS);
  const group = conceptOf(tag.name);
  const banned = new Set([tag.key, ...groupMembers(group), ...wordSharingKeys(tag)]);
  const nConf = chance(0.25) ? int(10, 24) : int(4, 7);
  const candidates = confusablesOf(tag.key, [...banned], nConf)
    .filter((k) => !banned.has(k))
    .map((k) => tagByKey.get(k));
  if (candidates.length < 3) return null;
  const phrase = pick(PHRASE_DECOR)(fold(tag.name));
  const request = pick(REQUEST_TEMPLATES)(phrase);
  return {
    request,
    phrase,
    candidates,
    expectedTags: [],
    kind: "empty",
    sourceKey: tag.key,
  };
}

/** Contradiction cases: the request context rules a candidate out. The
 * context clause is part of the request text. */
function repairContradiction() {
  const men = tagByKey.get(fold("Older Man"));
  const menWomen = tagByKey.get(fold("Older Man / Younger Woman"));
  const boyGirl = tagByKey.get(fold("Boy/Girl"));
  const girlGirl = tagByKey.get(fold("Girl/Girl"));
  const variants = [];
  if (men && menWomen)
    variants.push(() => {
      const phrase = "old men";
      const candidates = shuffle([
        men,
        menWomen,
        ...confusablesOf(men.key, [men.key, menWomen.key], int(2, 4)).map((k) => tagByKey.get(k)),
      ]);
      return {
        request: `two guys together, watching ${phrase}`,
        phrase,
        candidates,
        expectedTags: candidates.map((c) => c.name).filter((n) => n === men.name).slice(0, 3),
        kind: "contradiction",
        sourceKey: men.key,
      };
    });
  if (boyGirl)
    variants.push(() => {
      const phrase = "boy girl";
      const candidates = shuffle([
        boyGirl,
        ...confusablesOf(boyGirl.key, [boyGirl.key], int(3, 5)).map((k) => tagByKey.get(k)),
      ]);
      return {
        request: `two guys together tonight, none of that ${phrase} stuff`,
        phrase,
        candidates,
        expectedTags: [],
        kind: "contradiction",
        sourceKey: boyGirl.key,
      };
    });
  if (boyGirl && girlGirl)
    variants.push(() => {
      const phrase = "boy girl";
      const candidates = shuffle([
        boyGirl,
        girlGirl,
        ...confusablesOf(boyGirl.key, [boyGirl.key, girlGirl.key], int(2, 4)).map((k) => tagByKey.get(k)),
      ]);
      return {
        request: `girls only tonight, just women, not the ${phrase} kind`,
        phrase,
        candidates,
        expectedTags: candidates.map((c) => c.name).filter((n) => n === girlGirl.name).slice(0, 3),
        kind: "contradiction",
        sourceKey: girlGirl.key,
      };
    });
  if (variants.length === 0) return null;
  return pick(variants)();
}

/** Compound case: one phrase names two single-word tags; both candidates
 * are offered and both are expected picks, with confusables present. */
function repairCompound() {
  const pool = TAGS.filter((t) => !t.name.includes(" "));
  const first = pick(pool);
  const second = pick(pool.filter((t) => t.key !== first.key
    && conceptOf(first.name) !== conceptOf(t.name)
    && !shareWords(first.name, t.name)));
  if (!second) return null;
  const banned = new Set([
    first.key, second.key,
    ...groupMembers(conceptOf(first.name)), ...groupMembers(conceptOf(second.name)),
    ...wordSharingKeys(first).filter((k) => k !== second.key),
    ...wordSharingKeys(second).filter((k) => k !== first.key),
  ]);
  const candidates = shuffle([
    first, second,
    ...confusablesOf(pick([first.key, second.key]), [...banned], int(1, 3))
      .filter((k) => !banned.has(k)).map((k) => tagByKey.get(k)),
  ]);
  const phrase = pick(PHRASE_DECOR)(`${fold(first.name)} ${fold(second.name)}`);
  const request = pick(REQUEST_TEMPLATES)(phrase);
  return {
    request,
    phrase,
    candidates,
    expectedTags: [first.name, second.name],
    kind: "compound",
    sourceKey: `${first.key}+${second.key}`,
  };
}

const REPAIR_ABBREVS = [
  ["Blow Job", "bj"],
  ["Double Penetration", "dp"],
];

/** Abbreviation case: the phrase uses the short form, the expected pick is
 * the full tag name, with its same-concept partners and confusables around. */
function repairAbbrev() {
  const [tagName, short] = pick(REPAIR_ABBREVS);
  const tag = tagByKey.get(fold(tagName));
  if (!tag) return null;
  const partners = groupMembers(conceptOf(tag.name))
    .filter((k) => k !== tag.key)
    .map((k) => tagByKey.get(k))
    .filter(Boolean);
  const banned = new Set([tag.key, ...partners.map((p) => p.key)]);
  const candidates = shuffle([
    tag, ...partners,
    ...confusablesOf(tag.key, [...banned], int(2, 4))
      .filter((k) => !banned.has(k)).map((k) => tagByKey.get(k)),
  ]);
  const phrase = pick(PHRASE_DECOR)(short);
  const request = pick(REQUEST_TEMPLATES)(phrase);
  return {
    request,
    phrase,
    candidates,
    expectedTags: [tag.name],
    kind: "abbrev",
    sourceKey: tag.key,
  };
}

// v4: paraphrase and slang to tag inference ("rubdown" to Massage). Phrases
// that equal a gold repair phrase are dropped so the gold stays held out.
const GOLD_REPAIR_PHRASES = new Set(
  goldRepair.flatMap((l) => l.expected.map((e) => fold(e.phrase))),
);
const SEMANTIC = [
  ["butt stuff", ["Anal"]],
  ["taking it in the rear", ["Anal"]],
  ["finishing inside", ["Creampie"]],
  ["both holes at once", ["Double Penetration"]],
  ["dressing up as anime characters", ["Cosplay"]],
  ["hospital scrubs", ["Nurse"]],
  ["feather duster and apron", ["Maid", "French Maid"]],
  ["corner office fantasy", ["Office"]],
  ["her manager", ["Boss"]],
  ["candlelit and tender", ["Romantic"]],
  ["making out", ["Kissing"]],
  ["a long rubdown", ["Massage"]],
  ["full figured", ["BBW"]],
  ["thick booty", ["Big Butt", "Big Ass"]],
  ["huge rack", ["Big Tits"]],
  ["bendy", ["Flexible"]],
  ["downward dog", ["Yoga"]],
  ["after a workout", ["Gym"]],
  ["first person view", ["POV"]],
  ["oral on him", ["Blowjob", "Blow Job"]],
  ["all the way down her throat", ["Deepthroat", "Deep Throat"]],
  ["finish on her face", ["Facial"]],
  ["hand stuff", ["Handjob"]],
  ["two girls", ["Lesbian", "Girl/Girl"]],
  ["ladies together", ["Lesbian", "Girl/Girl"]],
  ["slippery body rub", ["Nuru Massage"]],
  ["under running water", ["Shower"]],
  ["stepmother", ["Step Mom"]],
  ["hot moms", ["MILF"]],
  ["in nature", ["Outdoor", "Outdoors"]],
  ["on the sand", ["Beach"]],
  ["poolside", ["Pool"]],
  ["money shot", ["Cumshot"]],
  ["sitting on his face", ["Facesitting"]],
  ["gushing", ["Squirting", "Squirt"]],
  ["watersports", ["Pee", "Peeing"]],
  ["going down on her", ["Pussy Licking", "Cunnilingus"]],
  ["all by herself", ["Solo"]],
  ["three people", ["Threesome"]],
  ["an orgy", ["Group Sex", "Group"]],
  ["touching herself", ["Masturbation"]],
  ["his stepsis", ["Stepsister", "Step Sister"]],
  ["real couples filming themselves", ["Amateur", "Homemade"]],
  ["tiny frame", ["Petite"]],
  ["university students", ["College"]],
  ["inked up", ["Tattoo", "Tattoos"]],
  ["married women", ["Wife"]],
  ["an affair", ["Cheating"]],
  ["stilettos", ["High Heels", "Heels"]],
  ["toe sucking", ["Foot Fetish", "Feet"]],
  ["no shoes on", ["Barefoot"]],
  ["thigh highs", ["Stockings"]],
  ["bubble bath", ["Bath"]],
  ["guy on guy", ["Boy/Boy"]],
  ["straight couple", ["Boy/Girl"]],
  ["an audition", ["Casting", "Casting Couch"]],
  ["bloopers", ["Behind The Scenes"]],
  ["grandpa type", ["Older Man"]],
  ["ripped bodies", ["Muscular"]],
  ["swallowing", ["Swallow"]],
  ["nylons", ["Pantyhose"]],
  ["pom poms", ["Cheerleader"]],
  // v6: gender composition, phrased apart from the gold phrases
  ["guys only", ["Boy/Boy"]],
  ["just men on screen", ["Boy/Boy"]],
  ["three guys together", ["Boy/Boy"]],
  ["women only", ["Lesbian", "Girl/Girl"]],
  ["just the girls", ["Lesbian", "Girl/Girl"]],
  ["no guys around", ["Lesbian", "Girl/Girl"]],
  ["watching his wife with another man", ["Cuckold"]],
  ["sexy underwear", ["Lingerie"]],
  ["rabbit toy", ["Vibrator"]],
  ["two guys one girl", ["MMF Threesome", "Threesome"]],
  ["two girls one guy", ["FFM Threesome", "Threesome"]],
  ["serving drinks", ["Waitress"]],
  ["pole dancing", ["Stripper"]],
  ["well hung", ["Big Cock", "Big Dick"]],
  ["golden hair", ["Blonde"]],
  ["ginger", ["Redhead"]],
  ["from behind", ["Doggy Style", "Doggystyle"]],
  ["unshaven", ["Hairy"]],
  ["virtual reality", ["VR"]],
  ["manhandled", ["Rough"]],
  ["spanish speaking girls", ["Latina"]],
  ["japanese girls", ["Asian"]],
  ["mixed race couple", ["Interracial"]],
  ["after class with her professor", ["Teacher"]],
  ["bubbling spa", ["Hot Tub", "Jacuzzi"]],
  ["older guy younger girl", ["Older Man / Younger Woman"]],
  ["older lady younger guy", ["Older Woman / Younger Man", "Cougar"]],
].filter(([p]) => !GOLD_REPAIR_PHRASES.has(fold(p)));

/** Semantic case: the phrase shares no word with its tags; every listed tag
 * that is offered is expected. Confusables never share a word with the
 * phrase or the expected tags. */
function repairSemantic() {
  const [phrase, names] = pick(SEMANTIC);
  let tags = names.map((n) => tagByKey.get(fold(n)));
  if (tags.some((t) => !t)) return null;
  const banned = new Set(
    tags.flatMap((t) => [t.key, ...groupMembers(conceptOf(t.name)), ...wordSharingKeys(t)]),
  );
  // sometimes offer only one of the listed tags: pick what is offered
  if (tags.length > 1 && chance(0.3)) tags = [pick(tags)];
  const conf = confusablesOf(tags[0].key, [...banned], chance(0.25) ? int(10, 20) : int(3, 6))
    .filter((k) => !banned.has(k))
    .map((k) => tagByKey.get(k))
    .filter((t) => !shareWords(t.name, phrase));
  const candidates = shuffle([...tags, ...conf]);
  if (candidates.length < 3) return null;
  return {
    request: pick(REQUEST_TEMPLATES)(phrase),
    phrase,
    candidates,
    expectedTags: tags.map((t) => t.name),
    kind: "semantic",
    sourceKey: tags[0].key,
  };
}

function genRepairCase() {
  const roll = rng();
  const parts = [];
  const n = roll < 0.5 ? 1 : roll < 0.75 ? 2 : roll < 0.87 ? 3 : int(4, 6);
  for (let i = 0; i < n; i++) {
    const kindRoll = rng();
    // v4 mix: the vol eval left empty tags on paraphrase phrases
    // ("rubdown", not "massage"); semantic teaches that inference.
    const part =
      kindRoll < 0.42 ? repairDirect()
      : kindRoll < 0.67 ? repairSemantic()
      : kindRoll < 0.75 ? repairCompound()
      : kindRoll < 0.80 ? repairAbbrev()
      : kindRoll < 0.90 ? repairEmpty()
      : repairContradiction();
    if (part === null) return null;
    parts.push(part);
  }
  // distinct phrases and distinct source tags in one request
  const seenPhrases = new Set();
  const seenTags = new Set();
  for (const p of parts) {
    if (seenPhrases.has(fold(p.phrase)) || seenTags.has(p.sourceKey)) return null;
    seenPhrases.add(fold(p.phrase));
    seenTags.add(p.sourceKey);
  }
  const long = n >= 4 && !parts.some((p) => p.kind === "contradiction");
  const request = long
    ? `${pick(LIST_LABELS)}: ${parts.slice(0, -1).map((p) => p.phrase).join(", ")}, and ${parts.at(-1).phrase}`
    : parts.map((p) => p.request).join(pick(MULTI_JOINS));
  const items = parts.map((p) => {
    // long lists keep each item short so the row fits the sequence length
    const keep = long
      ? [...p.candidates.filter((c) => p.expectedTags.includes(c.name)),
         ...p.candidates.filter((c) => !p.expectedTags.includes(c.name)).slice(0, 5)]
      : p.candidates;
    return {
      phrase: p.phrase,
      candidates: shuffle(keep).map((c) => ({ name: c.name, catalogs: c.catalogs })),
    };
  });
  const expected = parts.map((p) => ({ phrase: p.phrase, tags: p.expectedTags }));
  return { request, items, expected, parts };
}

function validateRepair(tc) {
  const problems = [];
  const { request, items, expected, parts } = tc;
  if (request.length > 300) problems.push("request too long");
  if (items.length > 6) problems.push("too many phrases");
  const seenPhrase = new Set();
  for (const [idx, item] of items.entries()) {
    if (!request.includes(item.phrase)) problems.push(`phrase not substring: ${item.phrase}`);
    if (seenPhrase.has(fold(item.phrase))) problems.push("duplicate phrase");
    seenPhrase.add(fold(item.phrase));
    if (item.candidates.length > 25) problems.push("too many candidates");
    const names = new Set();
    for (const c of item.candidates) {
      if (names.has(fold(c.name))) problems.push("duplicate candidate");
      names.add(fold(c.name));
      if (!c.catalogs.length || c.catalogs.some((x) => x !== "tpdb" && x !== "stashdb"))
        problems.push("bad catalogs");
    }
    const exp = expected[idx];
    if (exp.phrase !== item.phrase) problems.push("phrase order");
    if (exp.tags.length > 3) problems.push("too many picks");
    for (const t of exp.tags)
      if (!names.has(fold(t))) problems.push(`pick not a candidate: ${t}`);
    const part = parts[idx];
    if (exp.tags.length === 0 && part.kind === "empty") {
      const src = tagByKey.get(part.sourceKey);
      const banned = new Set([
        part.sourceKey,
        ...groupMembers(conceptOf(src.name)),
        ...wordSharingKeys(src),
      ]);
      for (const c of item.candidates)
        if (banned.has(fold(c.name))) problems.push("empty case offers the matching tag");
    }
  }
  const reply = { picks: expected.map((e) => ({ phrase: e.phrase, tags: e.tags })) };
  const parsed = parseProseRepair(reply, items);
  const wanted = Object.fromEntries(
    expected.filter((e) => e.tags.length > 0).map((e) => [e.phrase, e.tags]),
  );
  if (!deepEq(parsed, wanted)) problems.push("repair parse mismatch");
  return problems;
}

// ---- optional paraphraser ------------------------------------------------------

const PARAPHRASE_SYSTEM =
  "You reword short adult-content search requests in English. Keep the meaning and every filter word. " +
  "Copy the quoted phrases exactly, character for character. Answer only with the reworded request.";

function spansToKeep(expected) {
  return collectSources(expected);
}

async function paraphrase(text, keep) {
  if (!paraphraserUrl) return { text, paraphrased: false };
  const url = paraphraserUrl.endsWith("/chat/completions")
    ? paraphraserUrl
    : `${paraphraserUrl.replace(/\/+$/, "")}/chat/completions`;
  const quoted = keep.map((s) => `"${s}"`).join(", ");
  try {
    const res = await fetch(url, {
      method: "POST",
      headers: { "content-type": "application/json" },
      signal: AbortSignal.timeout(20000),
      body: JSON.stringify({
        model: paraphraserModel,
        temperature: 0.8,
        max_tokens: 400,
        messages: [
          { role: "system", content: `${PARAPHRASE_SYSTEM}\nPhrases to keep unchanged: ${quoted}` },
          { role: "user", content: text },
        ],
      }),
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    const content = data?.choices?.[0]?.message?.content;
    if (typeof content !== "string") throw new Error("no content");
    const reworded = content.trim().replace(/^"+|"+$/g, "").trim();
    if (reworded.length === 0 || reworded.length > 300) throw new Error("bad length");
    for (const span of keep) if (!reworded.includes(span)) throw new Error("lost a kept phrase");
    return { text: reworded, paraphrased: true };
  } catch {
    return { text, paraphrased: false };
  }
}

// ---- suites ----------------------------------------------------------------------

const stats = {
  draft: { written: 0, droppedValidation: 0, droppedDedupe: 0, paraphrased: 0 },
  repair: { written: 0, droppedValidation: 0, droppedDedupe: 0, paraphrased: 0 },
};

function draftPair(line) {
  return {
    kind: "draft",
    schema_name: "browse_filters",
    messages: [
      { role: "system", content: proseSystemMessage(line.today) },
      { role: "user", content: line.text },
      { role: "assistant", content: JSON.stringify(line.expected) },
    ],
  };
}

function repairPair(tc) {
  return {
    kind: "repair",
    schema_name: "tag_picks",
    messages: [
      { role: "system", content: proseRepairSystemMessage() },
      { role: "user", content: proseRepairUserMessage(tc.request, tc.items) },
      { role: "assistant", content: JSON.stringify({ picks: tc.expected }) },
    ],
  };
}

async function buildDraftSuite() {
  const out = [];
  const seen = [...goldDraftSets];
  const cap = draftCount * 60;
  let attempts = 0;
  while (out.length < draftCount && attempts < cap) {
    attempts++;
    const line = genDraftLine();
    if (line === null) {
      stats.draft.droppedValidation++;
      continue;
    }
    const keep = spansToKeep(line.expected);
    const p = await paraphrase(line.text, keep);
    if (p.paraphrased) stats.draft.paraphrased++;
    line.text = p.text;
    const set = tokenSet(line.text);
    if (isNearDup(set, seen)) {
      stats.draft.droppedDedupe++;
      continue;
    }
    const problems = validateDraft(line.text, line.expected);
    if (problems.length > 0) {
      stats.draft.droppedValidation++;
      continue;
    }
    seen.push(set);
    out.push(draftPair(line));
  }
  if (out.length < draftCount)
    console.error(`gen-data: draft suite reached attempt cap (${out.length}/${draftCount})`);
  return out;
}

async function buildRepairSuite() {
  const out = [];
  const seen = [...goldRepairSets];
  const cap = repairCount * 60;
  let attempts = 0;
  while (out.length < repairCount && attempts < cap) {
    attempts++;
    const tc = genRepairCase();
    if (tc === null) {
      stats.repair.droppedValidation++;
      continue;
    }
    const keep = tc.expected.map((e) => e.phrase);
    const p = await paraphrase(tc.request, keep);
    if (p.paraphrased) stats.repair.paraphrased++;
    tc.request = p.text;
    const set = tokenSet(tc.request);
    if (isNearDup(set, seen)) {
      stats.repair.droppedDedupe++;
      continue;
    }
    const problems = validateRepair(tc);
    if (problems.length > 0) {
      stats.repair.droppedValidation++;
      continue;
    }
    seen.push(set);
    out.push(repairPair(tc));
  }
  if (out.length < repairCount)
    console.error(`gen-data: repair suite reached attempt cap (${out.length}/${repairCount})`);
  return out;
}

// ---- main --------------------------------------------------------------------------

const draftPairs = await buildDraftSuite();
const repairPairs = await buildRepairSuite();

writeFileSync(
  outDraft,
  draftPairs.map((p) => JSON.stringify(p)).join("\n") + (draftPairs.length ? "\n" : ""),
);
writeFileSync(
  outRepair,
  repairPairs.map((p) => JSON.stringify(p)).join("\n") + (repairPairs.length ? "\n" : ""),
);

const s = stats;
console.error(
  `gen-data (seed ${seed})\n` +
  `draft: generated ${draftPairs.length}/${draftCount} (validated ${draftPairs.length}, ` +
  `dropped-by-validation ${s.draft.droppedValidation}, dropped-by-dedupe ${s.draft.droppedDedupe}, ` +
  `paraphrased ${s.draft.paraphrased})\n` +
  `repair: generated ${repairPairs.length}/${repairCount} (validated ${repairPairs.length}, ` +
  `dropped-by-validation ${s.repair.droppedValidation}, dropped-by-dedupe ${s.repair.droppedDedupe}, ` +
  `paraphrased ${s.repair.paraphrased})\n` +
  `wrote ${outDraft} and ${outRepair}`,
);
