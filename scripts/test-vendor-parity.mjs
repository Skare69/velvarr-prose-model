// Regression test: the vendored JS parser port must accept and reject exactly
// like the pinned TypeScript originals in the Velvarr checkout. Runs the
// gold fixtures plus systematic mutations through both implementations and
// diffs the outcomes. Zero deps, node >= 20.
//
//   node scripts/test-vendor-parity.mjs --velvarr /path/to/velvarr
//
// Exit 0 only when every comparison matches.
import { readFileSync } from "node:fs";
import { pathToFileURL } from "node:url";
import * as port from "../vendor/velvarr/prose-parse.mjs";

function arg(name) {
  const argv = process.argv.slice(2);
  const i = argv.indexOf(`--${name}`);
  if (i >= 0 && argv[i + 1] !== undefined) return argv[i + 1];
  const eq = argv.find((a) => a.startsWith(`--${name}=`));
  if (eq !== undefined) return eq.slice(eq.indexOf("=") + 1);
  return undefined;
}
const velvarr = arg("velvarr") ?? process.env.VELVARR;
if (!velvarr) {
  console.error("usage: node scripts/test-vendor-parity.mjs --velvarr /path/to/velvarr");
  process.exit(2);
}

const base = pathToFileURL(velvarr.replace(/\/+$/, "") + "/").href;
const { parseProseDraft: tsDraft, proseSystemMessage: tsSys, PROSE_DRAFT_SCHEMA: tsSchema } =
  await import(`${base}src/lib/prose-draft.ts`);
const {
  parseProseRepair: tsRepair,
  proseRepairSystemMessage: tsRepairSys,
  proseRepairUserMessage: tsRepairUser,
  PROSE_REPAIR_SCHEMA: tsRepairSchema,
} = await import(`${base}src/lib/prose-repair.ts`);

const lines = (f) =>
  readFileSync(`${velvarr}/tests/fixtures/${f}`, "utf8")
    .split("\n")
    .filter((l) => l.trim() !== "")
    .map((l) => JSON.parse(l));

let checks = 0;
let mismatches = 0;
const eq = (a, b) => JSON.stringify(a) === JSON.stringify(b);
const fail = (label, a, b) => {
  mismatches++;
  console.log(`MISMATCH ${label}\n  ts:   ${JSON.stringify(a).slice(0, 200)}\n  port: ${JSON.stringify(b).slice(0, 200)}`);
};
const draftCompare = (label, variant) => {
  const a = tsDraft(variant);
  const b = port.parseProseDraft(variant);
  checks++;
  const na = a.ok ? { ok: true, draft: a.draft } : { ok: false };
  const nb = b.ok ? { ok: true, draft: b.draft } : { ok: false };
  if (!eq(na, nb)) fail(`draft ${label}`, na, nb);
};
const repairCompare = (label, variant, items) => {
  const norm = (m) => Object.fromEntries(m instanceof Map ? m : Object.entries(m));
  const a = norm(tsRepair(variant, items));
  const b = norm(port.parseProseRepair(variant, items));
  checks++;
  if (!eq(a, b)) fail(`repair ${label}`, a, b);
};

// ---- draft: every gold expected, then mutations
const KEYS = [
  "type", "titleWords", "include", "exclude", "performers", "studios",
  "followedPerformers", "year", "date", "sort", "skipped",
];
function* draftVariants(expected) {
  yield ["base", expected];
  for (const k of KEYS) {
    const v = { ...expected };
    delete v[k];
    yield [`del:${k}`, v];
  }
  yield ["extra-key", { ...expected, bogus: 1 }];
  const badEnum = structuredClone(expected);
  badEnum.type = { value: "tv", source: "movies" };
  yield ["bad-enum", badEnum];
  const longStr = structuredClone(expected);
  longStr.skipped = [{ text: "x".repeat(301), reason: "unclear" }];
  yield ["long-string", longStr];
  const bigList = structuredClone(expected);
  bigList.include = Array.from({ length: 11 }, (_, n) => ({
    alternatives: [{ value: `t${n}`, source: `t${n}` }],
  }));
  yield ["list-11", bigList];
  const wrongType = structuredClone(expected);
  wrongType.year = { from: "1994", to: 1994, source: "1994" };
  yield ["year-string", wrongType];
  const badMode = structuredClone(expected);
  badMode.performers = { mode: "both", names: [] };
  yield ["bad-mode", badMode];
  const sortDate = structuredClone(expected);
  sortDate.sort = { key: "date", direction: null, source: "newest" };
  yield ["sort-date-key", sortDate];
  const unknownSkip = structuredClone(expected);
  unknownSkip.skipped = [{ text: "hi", reason: "whatever" }];
  yield ["bad-skip-reason", unknownSkip];
}
for (const { expected } of lines("prose-gold.jsonl"))
  for (const [label, variant] of draftVariants(expected)) draftCompare(label, variant);

// ---- repair: gold shapes plus mutations
function* repairVariants(c) {
  yield ["base", { picks: c.expected }];
  yield ["unknown-phrase", { picks: [{ phrase: "zzz", tags: [] }] }];
  yield ["bad-tag", { picks: [{ phrase: c.items[0].phrase, tags: ["Not A Real Tag"] }] }];
  yield [
    "four-picks",
    { picks: [{ phrase: c.items[0].phrase, tags: c.items[0].candidates.map((x) => x.name).slice(0, 4) }] },
  ];
  yield ["empty", { picks: [] }];
  yield ["no-picks-key", {}];
  yield ["phrase-case", { picks: [{ phrase: c.items[0].phrase.toUpperCase(), tags: [] }] }];
}
for (const c of lines("prose-repair-gold.jsonl"))
  for (const [label, variant] of repairVariants(c)) repairCompare(label, variant, c.items);

// ---- prompt builders must be byte-identical
checks++;
if (!eq(tsSys("2026-06-01"), port.proseSystemMessage("2026-06-01"))) fail("proseSystemMessage", 0, 0);
checks++;
if (!eq(tsSys("2025-01-15"), port.proseSystemMessage("2025-01-15"))) fail("proseSystemMessage(other)", 0, 0);
checks++;
if (!eq(tsRepairSys(), port.proseRepairSystemMessage())) fail("proseRepairSystemMessage", 0, 0);
const sampleItems = [
  { phrase: "anal focus", candidates: [{ name: "Anal", catalogs: ["tpdb", "stashdb"] }, { name: "Gaping", catalogs: ["tpdb"] }] },
];
checks++;
if (!eq(tsRepairUser("need something rough tonight", sampleItems), port.proseRepairUserMessage("need something rough tonight", sampleItems)))
  fail("proseRepairUserMessage", 0, 0);
checks++;
if (!eq(tsSchema, port.PROSE_DRAFT_SCHEMA)) fail("PROSE_DRAFT_SCHEMA", 0, 0);
checks++;
if (!eq(tsRepairSchema, port.PROSE_REPAIR_SCHEMA)) fail("PROSE_REPAIR_SCHEMA", 0, 0);

console.log(`vendor parity: checks ${checks}, mismatches ${mismatches}`);
process.exit(mismatches === 0 ? 0 : 1);
