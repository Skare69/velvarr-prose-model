// Emits the exact OpenAI-style /v1/chat/completions request bodies for the
// gold fixtures, using the prompt builders and schemas vendored from
// Velvarr@5a606e3 (../vendor/velvarr/prose-parse.mjs). Feeds the benchmark
// replay (scripts/benchmark.sh) and any manual curl of a local llama-server.
// Zero deps, node >= 20.
//
//   node scripts/request-bodies.mjs draft  --gold-dir DIR [--index N]
//   node scripts/request-bodies.mjs repair --gold-dir DIR [--index N]
//
// One compact JSON object per line on stdout:
//   draft:  {"text":...,"today":...,"body":...}
//   repair: {"text":...,"body":...}   ("text" holds the fixture "request")
// --index N picks the fixture line with that 1-based number; blank lines
// keep their numbers, like scripts/prose-eval.ts. "model" stays the literal
// "MODEL": llama-server ignores the name, so replay scripts never edit it.
// Gold dirs: prose-gold.jsonl (draft), prose-repair-gold.jsonl (repair).
import { readFileSync } from "node:fs";
import {
  PROSE_DRAFT_SCHEMA,
  PROSE_REPAIR_SCHEMA,
  proseRepairSystemMessage,
  proseRepairUserMessage,
  proseSystemMessage,
} from "../vendor/velvarr/prose-parse.mjs";

const MODEL_PLACEHOLDER = "MODEL";
const MAX_TOKENS = 1000;

function usage(message) {
  if (message !== undefined) console.error(`request-bodies: ${message}`);
  console.error(
    "usage: node scripts/request-bodies.mjs <draft|repair> --gold-dir DIR [--index N]",
  );
  process.exit(2);
}

/** --key value or --key=value, like the other zero-dep scripts here. */
function argValue(argv, name) {
  const flag = `--${name}`;
  const i = argv.indexOf(flag);
  if (i >= 0 && argv[i + 1] !== undefined) return argv[i + 1];
  const inline = argv.find((a) => a.startsWith(`${flag}=`));
  return inline === undefined ? undefined : inline.slice(flag.length + 1);
}

function parseIndex(raw, lineCount) {
  if (raw === undefined) return undefined;
  const n = Number(raw);
  if (!Number.isInteger(n) || n < 1) {
    console.error(`request-bodies: --index must be a whole number >= 1, got ${raw}`);
    process.exit(2);
  }
  if (n > lineCount) {
    console.error(`request-bodies: --index ${n} is past the last fixture line (${lineCount})`);
    process.exit(2);
  }
  return n;
}

/** Reads a JSONL fixture, keeping the 1-based raw line number of each
 * record (blank lines keep their number). Bad JSON fails at load. */
function readGoldLines(goldDir, file) {
  const raw = readFileSync(`${goldDir.replace(/\/+$/, "")}/${file}`, "utf8");
  const lines = [];
  for (const [offset, line] of raw.split("\n").entries()) {
    if (line.trim() === "") continue;
    const no = offset + 1;
    let value;
    try {
      value = JSON.parse(line);
    } catch (cause) {
      throw new Error(`${file} line ${no} is not valid JSON: ${String(cause)}`);
    }
    lines.push({ no, value });
  }
  return lines;
}

/** The production chat body (src/server/prose-chat.ts openAiBody): system
 * prompt, member text, temperature 0, 1000 max tokens, strict json_schema. */
function chatBody(system, user, schemaName, schema) {
  return {
    model: MODEL_PLACEHOLDER,
    messages: [
      { role: "system", content: system },
      { role: "user", content: user },
    ],
    temperature: 0,
    max_tokens: MAX_TOKENS,
    response_format: {
      type: "json_schema",
      json_schema: { name: schemaName, strict: true, schema },
    },
  };
}

function draftRecord(fixture) {
  if (typeof fixture.text !== "string") throw new Error("draft line without a string text");
  if (typeof fixture.today !== "string") throw new Error("draft line without a string today");
  return {
    text: fixture.text,
    today: fixture.today,
    body: chatBody(
      proseSystemMessage(fixture.today),
      fixture.text,
      "browse_filters",
      PROSE_DRAFT_SCHEMA,
    ),
  };
}

/** Fixture items carry {phrase, candidates:[{name, catalogs:[lowercase
 * provider ids]}]}; proseRepairUserMessage maps them to the wire form
 * {tag, catalogs:["TPDB"|"StashDB"]} inside the user message. */
function repairItems(fixture) {
  if (!Array.isArray(fixture.items)) throw new Error("repair line without an items array");
  return fixture.items.map((item) => {
    if (typeof item.phrase !== "string") throw new Error("repair item without a string phrase");
    if (!Array.isArray(item.candidates)) throw new Error(`repair item without a candidates array: ${item.phrase}`);
    return {
      phrase: item.phrase,
      candidates: item.candidates.map((candidate) => ({
        name: candidate.name,
        catalogs: candidate.catalogs,
      })),
    };
  });
}

function repairRecord(fixture) {
  if (typeof fixture.request !== "string") throw new Error("repair line without a string request");
  const items = repairItems(fixture);
  const user = proseRepairUserMessage(fixture.request, items);
  // Loud check that the vendored builder maps candidates itself: without it
  // every replayed repair body would carry {"tag":null} and waste the run.
  const phrases = JSON.parse(user).phrases;
  if (phrases.length > 0) {
    const first = phrases[0].candidates[0];
    const ok =
      typeof first?.tag === "string" &&
      first.catalogs.length > 0 &&
      first.catalogs.every((c) => c === "TPDB" || c === "StashDB");
    if (!ok) {
      throw new Error(
        'proseRepairUserMessage did not map candidates to {tag, catalogs:["TPDB"|"StashDB"]}; the vendored file drifted',
      );
    }
  }
  return {
    text: fixture.request,
    body: chatBody(proseRepairSystemMessage(), user, "tag_picks", PROSE_REPAIR_SCHEMA),
  };
}

const argv = process.argv.slice(2);
const mode = argv[0];
if (mode !== "draft" && mode !== "repair") usage("first argument must be draft or repair");
const goldDir = argValue(argv, "gold-dir");
if (goldDir === undefined || goldDir === "") usage("--gold-dir DIR is required");
const fixtureFile = mode === "draft" ? "prose-gold.jsonl" : "prose-repair-gold.jsonl";

try {
  const lines = readGoldLines(goldDir, fixtureFile);
  if (lines.length === 0) throw new Error(`${fixtureFile} has no records`);
  const index = parseIndex(argValue(argv, "index"), lines.length);
  const selected = index === undefined ? lines : lines.filter((line) => line.no === index);
  for (const { no, value } of selected) {
    const record = mode === "draft" ? draftRecord(value) : repairRecord(value);
    console.log(JSON.stringify(record));
  }
} catch (cause) {
  console.error(`request-bodies: ${String(cause instanceof Error ? cause.message : cause)}`);
  process.exit(1);
}
