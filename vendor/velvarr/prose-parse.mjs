// Vendored from Skare69/velvarr@5a606e3 - src/lib/prose-draft.ts,
// src/lib/prose-repair.ts (parsers, schemas, prompt builders).
// Pinned; re-vendor when the Velvarr contract changes.
//
// Self-contained ES module, node >= 20, zero npm deps. Exports exactly:
//   parseProseDraft(input) -> {ok:true,draft} | {ok:false,reason}
//   parseProseRepair(input, items) -> plain object phrase -> tags[]
//   PROSE_DRAFT_SCHEMA, PROSE_REPAIR_SCHEMA
//   proseSystemMessage(today), proseRepairSystemMessage(),
//   proseRepairUserMessage(request, items)
//   PROSE_TEXT_MAX, PROSE_LIST_CAP, REPAIR_PHRASES_MAX,
//   REPAIR_CANDIDATES_MAX, REPAIR_PICKS_MAX

/** Longest member text the route accepts (and the field allows). */
export const PROSE_TEXT_MAX = 300;

/** Every list in the draft holds at most this many items. */
export const PROSE_LIST_CAP = 10;

/** At most this many missed phrases go to one repair request. */
export const REPAIR_PHRASES_MAX = 6;
/** At most this many candidate tag names per phrase. */
export const REPAIR_CANDIDATES_MAX = 25;
/** At most this many picks per phrase are applied. */
export const REPAIR_PICKS_MAX = 3;

const SORT_KEYS = [
  "relevance",
  "recency",
  "duration",
  "title",
  "date",
  "trending",
  "popularity",
  "created",
  "updated",
];
const PROSE_TYPES = ["movie", "scene", "all"];
const PERFORMER_MODES = ["all", "any"];
const DATE_OPERATIONS = ["<", "<=", "=", ">=", ">"];
const DIRECTIONS = ["asc", "desc"];
const SKIP_REASONS = ["not_a_filter", "unclear"];

// ---- schemas ------------------------------------------------------------

const stringSchema = () => ({ type: "string" });

function enumSchema(values) {
  return { type: "string", enum: [...values] };
}

function objectSchema(properties) {
  return {
    type: "object",
    properties,
    required: Object.keys(properties),
    additionalProperties: false,
  };
}

function nullableSchema(schema) {
  return { anyOf: [{ type: "null" }, schema] };
}

function listSchema(items, minItems = 0) {
  return { type: "array", items, ...(minItems > 0 ? { minItems } : {}) };
}

function citedSchema(value = stringSchema()) {
  return objectSchema({ value, source: stringSchema() });
}

const sourceSchema = () => objectSchema({ source: stringSchema() });

const yearSchema = () => ({ type: "integer" });

export const PROSE_DRAFT_SCHEMA = objectSchema({
  type: nullableSchema(citedSchema(enumSchema(PROSE_TYPES))),
  titleWords: nullableSchema(citedSchema()),
  include: listSchema(objectSchema({ alternatives: listSchema(citedSchema(), 1) })),
  exclude: listSchema(citedSchema()),
  performers: objectSchema({
    mode: enumSchema(PERFORMER_MODES),
    names: listSchema(citedSchema()),
  }),
  studios: objectSchema({
    names: listSchema(citedSchema()),
    withChildren: nullableSchema(sourceSchema()),
  }),
  followedPerformers: nullableSchema(sourceSchema()),
  year: nullableSchema(
    objectSchema({ from: yearSchema(), to: yearSchema(), source: stringSchema() }),
  ),
  date: nullableSchema(
    objectSchema({
      operation: enumSchema(DATE_OPERATIONS),
      date: { type: "string", pattern: "^\\d{4}-\\d{2}-\\d{2}$" },
      source: stringSchema(),
    }),
  ),
  sort: nullableSchema(
    objectSchema({
      key: enumSchema(SORT_KEYS),
      direction: nullableSchema(enumSchema(DIRECTIONS)),
      source: stringSchema(),
    }),
  ),
  skipped: listSchema(
    objectSchema({ text: stringSchema(), reason: enumSchema(SKIP_REASONS) }),
  ),
});

// ---- draft system message -----------------------------------------------

export function proseSystemMessage(today) {
  return [
    "You turn a request for adult movies and scenes into browse filters. Answer only with JSON that matches the given schema.",
    "",
    "Rules:",
    "- Extract only what the request asks for. Never add a filter that the request does not ask for.",
    '- Every value has a "source": copy the exact words of the request that the value comes from, character for character. Do not translate, correct or reword the source.',
    '- When you normalize a value, the source still holds the words of the request. For example, a year range from "the 2010s" has the source "the 2010s".',
    "- Use null for a field that the request does not mention, and an empty list for a list that the request does not mention.",
    "",
    "Fields:",
    '- type: "movie" when the request asks only for movies, "scene" when it asks only for scenes, "all" when it asks for both movies and scenes. null when it names neither.',
    '- titleWords: words that the request wants to find in titles, for example the words after "titled" or "called".',
    '- include: short tag words that every result must have, such as looks, acts, settings or themes (for example "blonde", "lesbian", "outdoors"). Each item is one term, and every term must match. When the request joins words with "or", put them into one term as its alternatives.',
    '- Write each include and exclude value the way an adult catalog names its tags, not in the words of the request: a short, usual tag form (for example "old men" is "older man", "assfucked" is "anal", "young guy" is "twink"). When one concept has several usual tag names, give up to 3 of them as alternatives of one term. The source still copies the words of the request.',
    '- exclude: content words that no result may have, for example the words after "without", "no" or "not".',
    '- performers.names: performer names. performers.mode: "all" when the names are joined with "and" (every result has all of them), "any" when they are joined with "or" (a result has at least one).',
    "- studios.names: studio, site or network names. studios.withChildren: set when the request asks to include the child studios or sub-sites of the named studios.",
    '- followedPerformers: set when the request asks for performers that the member follows, for example "my performers" or "performers I follow".',
    '- year: one release year or a range of release years. One year has from equal to to. A decade is a range: "the 2010s" is 2010 to 2019, "the 90s" is 1990 to 1999.',
    '- date: a release date limit with an operation (<, <=, =, >=, >) and a date in YYYY-MM-DD form. Use it for a limit that is not a whole year or range of years, for example "before March 2020" is < 2020-03-01, "before 2015" is < 2015-01-01, "after 2018" is > 2018-12-31, "since 2020" is >= 2020-01-01.',
    "- A whole year or a range of whole years always goes into year, never into date.",
    "- sort: the order of the results. Set direction only when the request gives one, else null. The keys:",
    '  - recency: release date. Newest first is desc, oldest first is asc. "recent", "latest", "new" and "newest first" mean recency desc.',
    "  - date: the same release date order as recency. Use recency.",
    "  - duration: running time. Longest first is desc, shortest first is asc.",
    "  - title: alphabetical order of titles. A to Z is asc, Z to A is desc.",
    "  - trending: what is trending now.",
    "  - popularity: most popular first.",
    "  - created: recently added to the catalog.",
    "  - updated: recently updated in the catalog.",
    "  - relevance: best match. Its direction is always null.",
    '- skipped: each part of the request that you cannot put into a field. Copy its exact words into text. Use the reason "not_a_filter" for things that browse cannot filter, such as ratings, a length limit ("over 30 minutes"), video quality or price. Use "unclear" when you cannot tell what the words mean.',
    "",
    'Resolve relative dates and years ("this year", "last year", "last month", "the past 30 days") with today\'s date.',
    `Today's date is ${today}.`,
  ].join("\n");
}

// ---- draft reply parser --------------------------------------------------
// parseProseDraft: the reply is untrusted. Each reader throws DraftShapeError
// with a path; the entry point turns it into { ok: false, reason }.

class DraftShapeError extends Error {}

function fail(path, problem) {
  throw new DraftShapeError(`${path}: ${problem}`);
}

function readObject(value, path, keys) {
  if (typeof value !== "object" || value === null || Array.isArray(value))
    fail(path, "expected an object");
  for (const key of keys)
    if (!Object.hasOwn(value, key)) fail(path, `missing key "${key}"`);
  for (const key of Object.keys(value))
    if (!keys.includes(key)) fail(path, `unexpected key "${key.slice(0, 40)}"`);
  return value;
}

function readText(value, path) {
  if (typeof value !== "string") fail(path, "expected a string");
  if (value.length > PROSE_TEXT_MAX)
    fail(path, `longer than ${PROSE_TEXT_MAX} characters`);
  return value;
}

function readEnum(value, path, allowed) {
  if (!allowed.includes(value)) fail(path, `expected one of ${allowed.join(", ")}`);
  return value;
}

function readInteger(value, path) {
  if (typeof value !== "number" || !Number.isInteger(value))
    fail(path, "expected an integer");
  return value;
}

function readNullable(value, read) {
  return value === null ? null : read(value);
}

function readList(value, path, read, minItems = 0) {
  if (!Array.isArray(value)) fail(path, "expected a list");
  if (value.length < minItems || value.length > PROSE_LIST_CAP)
    fail(path, `expected ${minItems} to ${PROSE_LIST_CAP} items`);
  return value.map((item, i) => read(item, `${path}[${i}]`));
}

function readCited(value, path, readValue) {
  const o = readObject(value, path, ["value", "source"]);
  return {
    value: readValue(o.value, `${path}.value`),
    source: readText(o.source, `${path}.source`),
  };
}

const readCitedText = (value, path) => readCited(value, path, readText);

function readSource(value, path) {
  const o = readObject(value, path, ["source"]);
  return { source: readText(o.source, `${path}.source`) };
}

const DRAFT_KEYS = [
  "type",
  "titleWords",
  "include",
  "exclude",
  "performers",
  "studios",
  "followedPerformers",
  "year",
  "date",
  "sort",
  "skipped",
];

function readDraft(input) {
  const o = readObject(input, "draft", DRAFT_KEYS);
  const performers = readObject(o.performers, "performers", ["mode", "names"]);
  const studios = readObject(o.studios, "studios", ["names", "withChildren"]);
  return {
    type: readNullable(o.type, (v) =>
      readCited(v, "type", (s, p) => readEnum(s, p, PROSE_TYPES)),
    ),
    titleWords: readNullable(o.titleWords, (v) => readCitedText(v, "titleWords")),
    include: readList(o.include, "include", (item, path) => {
      const term = readObject(item, path, ["alternatives"]);
      return {
        alternatives: readList(
          term.alternatives,
          `${path}.alternatives`,
          readCitedText,
          1,
        ),
      };
    }),
    exclude: readList(o.exclude, "exclude", readCitedText),
    performers: {
      mode: readEnum(performers.mode, "performers.mode", PERFORMER_MODES),
      names: readList(performers.names, "performers.names", readCitedText),
    },
    studios: {
      names: readList(studios.names, "studios.names", readCitedText),
      withChildren: readNullable(studios.withChildren, (v) =>
        readSource(v, "studios.withChildren"),
      ),
    },
    followedPerformers: readNullable(o.followedPerformers, (v) =>
      readSource(v, "followedPerformers"),
    ),
    year: readNullable(o.year, (v) => {
      const year = readObject(v, "year", ["from", "to", "source"]);
      return {
        from: readInteger(year.from, "year.from"),
        to: readInteger(year.to, "year.to"),
        source: readText(year.source, "year.source"),
      };
    }),
    date: readNullable(o.date, (v) => {
      const date = readObject(v, "date", ["operation", "date", "source"]);
      return {
        operation: readEnum(date.operation, "date.operation", DATE_OPERATIONS),
        date: readText(date.date, "date.date"),
        source: readText(date.source, "date.source"),
      };
    }),
    sort: readNullable(o.sort, (v) => {
      const sort = readObject(v, "sort", ["key", "direction", "source"]);
      return {
        key: readEnum(sort.key, "sort.key", SORT_KEYS),
        direction: readNullable(sort.direction, (d) =>
          readEnum(d, "sort.direction", DIRECTIONS),
        ),
        source: readText(sort.source, "sort.source"),
      };
    }),
    skipped: readList(o.skipped, "skipped", (item, path) => {
      const skip = readObject(item, path, ["text", "reason"]);
      return {
        text: readText(skip.text, `${path}.text`),
        reason: readEnum(skip.reason, `${path}.reason`, SKIP_REASONS),
      };
    }),
  };
}

export function parseProseDraft(input) {
  try {
    return { ok: true, draft: readDraft(input) };
  } catch (err) {
    if (err instanceof DraftShapeError) return { ok: false, reason: err.message };
    throw err;
  }
}

// ---- repair ---------------------------------------------------------------

const CATALOG_LABEL = { tpdb: "TPDB", stashdb: "StashDB" };

export function proseRepairSystemMessage() {
  return [
    "You match phrases from a search request to the tags of two adult video catalogs, TPDB and StashDB. Answer only with JSON that matches the given schema.",
    "",
    "You get the whole request and, for each phrase taken from it, a list of candidate tags, each with the catalogs that have it. Read each phrase in the context of the whole request, then pick the tags that mean the same as the phrase there, or the closest broader tag. The two catalogs often name the same thing differently: when the best tag exists in only one catalog, also pick the matching tag of the other catalog if the list has one.",
    'Never pick a tag that the rest of the request contradicts: when the request is about men together, skip tags about women or about a man with a woman ("Older Man / Younger Woman" does not fit "old men" there; "Older Man" alone does). Never pick a tag that adds an act, setting or number of people the phrase does not say.',
    "Pick at most 3 tags per phrase, and only tags from that phrase's own list, spelled exactly as listed. Pick none when no candidate fits; a missing tag is better than a wrong one.",
    'Return one entry per phrase: "phrase" copies the phrase exactly, "tags" holds the picks (an empty list for none).',
  ].join("\n");
}

export function proseRepairUserMessage(request, items) {
  return JSON.stringify({
    request,
    phrases: items.map((i) => ({
      phrase: i.phrase,
      candidates: i.candidates.map((c) => ({
        tag: c.name,
        catalogs: c.catalogs.map((p) => CATALOG_LABEL[p]),
      })),
    })),
  });
}

export const PROSE_REPAIR_SCHEMA = {
  type: "object",
  properties: {
    picks: {
      type: "array",
      items: {
        type: "object",
        properties: {
          phrase: { type: "string" },
          tags: { type: "array", items: { type: "string" } },
        },
        required: ["phrase", "tags"],
        additionalProperties: false,
      },
    },
  },
  required: ["picks"],
  additionalProperties: false,
};

const fold = (s) => s.toLowerCase().replace(/\s+/g, " ").trim();

/** Reads an untrusted repair reply. Unknown phrases and names that are not
 * that phrase's candidates are dropped; a pick takes the candidate's own
 * spelling; at most REPAIR_PICKS_MAX per phrase. Never throws. Returns a
 * plain object keyed by the item's own phrase spelling (the Map the TS
 * original returns, flattened). */
export function parseProseRepair(input, items) {
  const out = new Map();
  const offered = new Map(items.map((i) => [fold(i.phrase), i]));
  const picks =
    typeof input === "object" && input !== null && "picks" in input
      ? input.picks
      : null;
  if (!Array.isArray(picks)) return Object.fromEntries(out);
  for (const entry of picks) {
    if (typeof entry !== "object" || entry === null) continue;
    const { phrase, tags } = entry;
    if (typeof phrase !== "string" || !Array.isArray(tags)) continue;
    const item = offered.get(fold(phrase));
    if (item === undefined) continue;
    const real = new Map(item.candidates.map((c) => [fold(c.name), c.name]));
    const chosen = out.get(item.phrase) ?? [];
    for (const tag of tags) {
      if (typeof tag !== "string") continue;
      const name = real.get(fold(tag));
      if (name === undefined || chosen.includes(name)) continue;
      if (chosen.length >= REPAIR_PICKS_MAX) break;
      chosen.push(name);
    }
    if (chosen.length > 0) out.set(item.phrase, chosen);
  }
  return Object.fromEntries(out);
}
