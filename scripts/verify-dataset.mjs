// Dataset quality gate: validates generated training JSONL against the
// vendored parsers and the gold conventions, and checks near-duplicates
// against the gold set. Zero deps, node >= 20. Run after every regeneration:
//
//   node scripts/verify-dataset.mjs \
//     --draft data/train-draft.jsonl --repair data/train-repair.jsonl \
//     --gold-dir /path/to/velvarr/tests/fixtures
//
// Exit 0 only when every line passes every check.
import { readFileSync } from "node:fs";
import {
  parseProseDraft,
  parseProseRepair,
  proseSystemMessage,
  proseRepairSystemMessage,
} from "../vendor/velvarr/prose-parse.mjs";

function arg(name) {
  const argv = process.argv.slice(2);
  const i = argv.indexOf(`--${name}`);
  if (i >= 0 && argv[i + 1] !== undefined) return argv[i + 1];
  const eq = argv.find((a) => a.startsWith(`--${name}=`));
  return eq === undefined ? undefined : eq.slice(eq.indexOf("=") + 1);
}
const draftPath = arg("draft");
const repairPath = arg("repair");
const goldDir = arg("gold-dir");
if (!draftPath || !repairPath || !goldDir) {
  console.error(
    "usage: node scripts/verify-dataset.mjs --draft FILE --repair FILE --gold-dir DIR",
  );
  process.exit(2);
}

const jsonl = (p) =>
  readFileSync(p, "utf8")
    .split("\n")
    .filter((l) => l.trim() !== "")
    .map((l, i) => {
      try {
        return JSON.parse(l);
      } catch {
        throw new Error(`${p}:${i + 1} is not valid JSON`);
      }
    });
const gold = (f) => jsonl(`${goldDir}/${f}`);

const normTokens = (s) =>
  new Set(
    s
      .toLowerCase()
      .replace(/[^\p{L}\p{N}\s]/gu, "")
      .split(/\s+/)
      .filter(Boolean),
  );
const jaccard = (a, b) => {
  const A = normTokens(a);
  const B = normTokens(b);
  let inter = 0;
  for (const x of A) if (B.has(x)) inter++;
  return inter / (A.size + B.size - inter);
};
const tokenSetEqual = (a, b) => {
  const A = normTokens(a);
  const B = normTokens(b);
  if (A.size !== B.size) return false;
  for (const x of A) if (!B.has(x)) return false;
  return true;
};

const DRAFT_KEYS = [
  "type", "titleWords", "include", "exclude", "performers", "studios",
  "followedPerformers", "year", "date", "sort", "skipped",
];
let errors = 0;
const bad = (suite, no, msg) => {
  errors++;
  console.error(`${suite} line ${no}: ${msg}`);
};

// Citation fields that must occur verbatim in the query.
function citations(value, out = []) {
  if (value === null || value === undefined) return out;
  if (Array.isArray(value)) {
    for (const v of value) citations(v, out);
  } else if (typeof value === "object") {
    for (const [k, v] of Object.entries(value))
      citations(v, k === "source" || k === "text" ? null : out);
    // handled below via explicit walk to keep keys
  }
  return out;
}
// Simpler explicit walk: collect strings under "source" keys and skipped texts.
function collectCites(node, key, out) {
  if (node === null || node === undefined) return;
  if (Array.isArray(node)) {
    for (const v of node) collectCites(v, key, out);
  } else if (typeof node === "object") {
    for (const [k, v] of Object.entries(node))
      collectCites(v, k === "source" || k === "text" ? "cite" : k, out);
  } else if (typeof node === "string" && key === "cite") out.push(node);
}

const draftGold = gold("prose-gold.jsonl");
const seenDraft = [];
const draftLines = jsonl(draftPath);
draftLines.forEach((line, i) => {
  const no = i + 1;
  if (line.kind !== "draft" || line.schema_name !== "browse_filters")
    return bad("draft", no, "wrong kind/schema_name");
  const [sys, user, assistant] = line.messages ?? [];
  if (!sys || sys.role !== "system" || !user || user.role !== "user" || !assistant || assistant.role !== "assistant")
    return bad("draft", no, "messages must be system,user,assistant");
  const today = sys.content.match(/Today's date is (\d{4}-\d{2}-\d{2})\./)?.[1];
  if (sys.content !== proseSystemMessage(today ?? ""))
    bad("draft", no, "system message is not the vendored proseSystemMessage output");
  const text = user.content;
  if (typeof text !== "string" || text.length === 0 || text.length > 300)
    bad("draft", no, "user text must be 1..300 chars");
  let draft;
  try {
    draft = JSON.parse(assistant.content);
  } catch {
    return bad("draft", no, "assistant content is not JSON");
  }
  const parsed = parseProseDraft(draft);
  if (!parsed.ok) return bad("draft", no, `parseProseDraft rejects: ${parsed.reason}`);
  if (JSON.stringify(Object.keys(draft)) !== JSON.stringify(DRAFT_KEYS))
    bad("draft", no, "assistant key order must match the fixture order");
  const cites = [];
  collectCites(draft, null, cites);
  for (const c of cites)
    if (!text.includes(c)) bad("draft", no, `citation ${JSON.stringify(c.slice(0, 40))} not in text`);
  if (draft.sort && draft.sort.key === "date")
    bad("draft", no, 'sort key "date" is never an expected value');
  if (draft.year) {
    const { from, to } = draft.year;
    if (!(1970 <= from && from <= to && to <= 2026))
      bad("draft", no, "year range outside 1970..2026 or inverted");
  }
  for (const g of draftGold)
    if (tokenSetEqual(text, g.text) || jaccard(text, g.text) >= 0.8) {
      bad("draft", no, "near-duplicate of a gold case");
      break;
    }
  for (const prev of seenDraft)
    if (tokenSetEqual(text, prev) || jaccard(text, prev) >= 0.8) {
      bad("draft", no, "near-duplicate within the generated set");
      break;
    }
  seenDraft.push(text);
});

const repairGold = gold("prose-repair-gold.jsonl");
const seenRepair = [];
jsonl(repairPath).forEach((line, i) => {
  const no = i + 1;
  if (line.kind !== "repair" || line.schema_name !== "tag_picks")
    return bad("repair", no, "wrong kind/schema_name");
  const [sys, user, assistant] = line.messages ?? [];
  if (!sys || sys.role !== "system" || !user || user.role !== "user" || !assistant || assistant.role !== "assistant")
    return bad("repair", no, "messages must be system,user,assistant");
  if (sys.content !== proseRepairSystemMessage())
    bad("repair", no, "system message is not the vendored proseRepairSystemMessage output");
  let request;
  let items;
  let picks;
  try {
    const um = JSON.parse(user.content);
    request = um.request;
    items = um.phrases.map((p) => ({
      phrase: p.phrase,
      candidates: p.candidates.map((c) => ({
        name: c.tag,
        catalogs: c.catalogs.map((x) => (x === "TPDB" ? "tpdb" : "stashdb")),
      })),
    }));
    picks = JSON.parse(assistant.content);
  } catch {
    return bad("repair", no, "user/assistant content is not the expected JSON");
  }
  if (typeof request !== "string" || request.length === 0 || request.length > 300)
    bad("repair", no, "request must be 1..300 chars");
  const parsed = parseProseRepair(picks, items);
  const obj = Object.fromEntries(
    parsed instanceof Map ? parsed : Object.entries(parsed),
  );
  for (const entry of picks.picks ?? []) {
    const got = (obj[entry.phrase] ?? []).slice().sort();
    const want = (entry.tags ?? []).slice().sort();
    if (JSON.stringify(got) !== JSON.stringify(want))
      bad("repair", no, `picks for ${JSON.stringify(entry.phrase)} do not survive parseProseRepair`);
    if ((entry.tags ?? []).length > 3)
      bad("repair", no, "more than 3 picks for one phrase");
  }
  for (const g of repairGold)
    if (tokenSetEqual(request, g.request) || jaccard(request, g.request) >= 0.8) {
      bad("repair", no, "near-duplicate of a gold case");
      break;
    }
  for (const prev of seenRepair)
    if (tokenSetEqual(request, prev) || jaccard(request, prev) >= 0.8) {
      bad("repair", no, "near-duplicate within the generated set");
      break;
    }
  seenRepair.push(request);
});

console.log(
  `dataset verify: draft ${draftLines.length} lines, repair ${jsonl(repairPath).length} lines, errors ${errors}`,
);
process.exit(errors === 0 ? 0 : 1);
