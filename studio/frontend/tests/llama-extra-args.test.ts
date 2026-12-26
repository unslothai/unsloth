// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { test } from "node:test";
import {
  EXTRA_ARGS_MAX_TOKENS,
  extraArgFlagName,
  extraArgFlags,
  formatExtraArgs,
  parseExtraArgs,
} from "../src/features/model-picker/model-config/llama-extra-args.ts";

test("a plain command splits on whitespace", () => {
  assert.deepEqual(parseExtraArgs("--top-k 20 --seed 42").tokens, [
    "--top-k",
    "20",
    "--seed",
    "42",
  ]);
});

test("runs of whitespace collapse and the edges are ignored", () => {
  assert.deepEqual(parseExtraArgs("   --top-k    20  ").tokens, [
    "--top-k",
    "20",
  ]);
  assert.deepEqual(parseExtraArgs("").tokens, []);
  assert.deepEqual(parseExtraArgs("   ").tokens, []);
});

test("newlines separate, so one flag per line reads as one command", () => {
  assert.deepEqual(
    parseExtraArgs("--top-k 20\n--seed 42\r\n--numa distribute").tokens,
    ["--top-k", "20", "--seed", "42", "--numa", "distribute"],
  );
});

test("a quoted value keeps its spaces in one token", () => {
  assert.deepEqual(parseExtraArgs(`--chat-template "a b c"`).tokens, [
    "--chat-template",
    "a b c",
  ]);
  assert.deepEqual(parseExtraArgs(`--chat-template 'a b c'`).tokens, [
    "--chat-template",
    "a b c",
  ]);
});

test("quotes can open mid-token and more than once", () => {
  assert.deepEqual(parseExtraArgs(`--opt=a" "b`).tokens, ["--opt=a b"]);
  assert.deepEqual(parseExtraArgs(`'a'"b"c`).tokens, ["abc"]);
});

test("an empty quoted string is still a token", () => {
  assert.deepEqual(parseExtraArgs(`--grammar ''`).tokens, ["--grammar", ""]);
});

test("an unterminated quote is reported, not swallowed", () => {
  const parsed = parseExtraArgs(`--chat-template "a b`);
  assert.equal(parsed.unterminatedQuote, '"');
  assert.deepEqual(parsed.tokens, ["--chat-template", "a b"]);
  assert.equal(parseExtraArgs("--top-k 20").unterminatedQuote, null);
});

test("a backslash escapes the next character outside quotes", () => {
  assert.deepEqual(parseExtraArgs("--path a\\ b").tokens, ["--path", "a b"]);
  assert.deepEqual(parseExtraArgs('--x \\"quoted\\"').tokens, [
    "--x",
    '"quoted"',
  ]);
});

test("single quotes take everything literally", () => {
  assert.deepEqual(parseExtraArgs(`--grammar 'root ::= [\\d]+'`).tokens, [
    "--grammar",
    "root ::= [\\d]+",
  ]);
});

test("double quotes escape only what a shell escapes", () => {
  assert.deepEqual(parseExtraArgs(`"a\\"b"`).tokens, ['a"b']);
  assert.deepEqual(parseExtraArgs(`"C:\\Users\\model"`).tokens, [
    "C:\\Users\\model",
  ]);
});

test("a trailing backslash-newline continues the line", () => {
  assert.deepEqual(parseExtraArgs("--top-k \\\n20").tokens, ["--top-k", "20"]);
  assert.deepEqual(parseExtraArgs("--x 'a\\\nb'").tokens, ["--x", "a\\\nb"]);
  // llama-server would read an empty token as a positional model path.
  assert.deepEqual(parseExtraArgs("--foo value \\\n  --bar other").tokens, [
    "--foo",
    "value",
    "--bar",
    "other",
  ]);
  assert.deepEqual(parseExtraArgs("--x=a\\\nb").tokens, ["--x=ab"]);
});

test("a trailing lone backslash is kept, not treated as an error", () => {
  // Unlike shlex, this does not raise: the box is often half-typed.
  assert.deepEqual(parseExtraArgs("--x \\").tokens, ["--x", "\\"]);
  assert.equal(parseExtraArgs("--x \\").unterminatedQuote, null);
});

test("an unquoted Windows path loses its separators, as in a shell", () => {
  const unquoted = parseExtraArgs("--chat-template-file C:\\a\\b.jinja");
  assert.deepEqual(unquoted.tokens, ["--chat-template-file", "C:ab.jinja"]);
  assert.deepEqual([...unquoted.droppedBackslashIndices], [1]);
  assert.deepEqual(
    parseExtraArgs('--chat-template-file "C:\\a\\b.jinja"').tokens,
    ["--chat-template-file", "C:\\a\\b.jinja"],
  );
  assert.deepEqual(
    parseExtraArgs("--chat-template-file 'C:\\a\\b.jinja'").tokens,
    ["--chat-template-file", "C:\\a\\b.jinja"],
  );
});

test("only a backslash before an ordinary character counts as dropped", () => {
  const dropped = (input: string) => [
    ...parseExtraArgs(input).droppedBackslashIndices,
  ];
  assert.deepEqual(dropped("--x a\\ b --y \\\"q\\' --z C:\\\\a"), []);
  assert.deepEqual(dropped("--foo value \\\n  --bar other"), []);
  assert.deepEqual(dropped("--x \\"), []);
  assert.deepEqual(dropped("--x \"C:\\a\" --y 'C:\\b'"), []);
  assert.deepEqual(dropped("--a C:\\x --b ok --c \\d"), [1, 5]);
  // The parser does not split on U+00A0, so its backslash is lost too.
  assert.deepEqual(dropped("--x a\\\u00a0b"), [1]);
});

test("only single quotes keep both backslashes of a UNC path", () => {
  const unc = "\\\\server\\share\\m.gguf";
  assert.deepEqual(parseExtraArgs(`--model-draft '${unc}'`).tokens, [
    "--model-draft",
    unc,
  ]);
  assert.deepEqual(parseExtraArgs(`--model-draft "${unc}"`).tokens, [
    "--model-draft",
    "\\server\\share\\m.gguf",
  ]);
});

test("shell metacharacters are literal, because nothing here runs a shell", () => {
  assert.deepEqual(parseExtraArgs("--x a;b|c>d").tokens, ["--x", "a;b|c>d"]);
  assert.deepEqual(parseExtraArgs("--x $HOME").tokens, ["--x", "$HOME"]);
  assert.deepEqual(parseExtraArgs("--x *.gguf").tokens, ["--x", "*.gguf"]);
});

// Tokens are re-rendered on open, so a failed round trip accumulates escaping.

const ROUND_TRIP: string[][] = [
  ["--top-k", "20"],
  ["--chat-template", "a b c"],
  ["--grammar", "root ::= [\\d]+"],
  ["--x", ""],
  ["--x", "it's"],
  ["--x", 'say "hi"'],
  ["--x", "both'and\""],
  ["--x", "C:\\Users\\model"],
  ["--x", "a;b|c"],
  ["--x", "$HOME"],
  ["--x", "tab\there"],
];

for (const tokens of ROUND_TRIP) {
  test(`round-trips ${JSON.stringify(tokens)}`, () => {
    assert.deepEqual(parseExtraArgs(formatExtraArgs(tokens)).tokens, tokens);
  });
}

test("formatting leaves ordinary tokens unquoted", () => {
  assert.equal(formatExtraArgs(["--top-k", "20"]), "--top-k 20");
  assert.equal(formatExtraArgs([]), "");
  assert.equal(formatExtraArgs(null), "");
  assert.equal(formatExtraArgs(undefined), "");
});

// Mirrors _flag_name in llama_server_args.py.

test("a flag name is peeled from its value", () => {
  assert.equal(extraArgFlagName("--top-k"), "--top-k");
  assert.equal(extraArgFlagName("--top-k=20"), "--top-k");
  assert.equal(extraArgFlagName("-fa"), "-fa");
});

test("long-option underscores normalise like llama.cpp", () => {
  assert.equal(extraArgFlagName("--top_k"), "--top-k");
  assert.equal(extraArgFlagName("--n_parallel=4"), "--n-parallel");
});

test("a value is not a flag", () => {
  assert.equal(extraArgFlagName("20"), null);
  assert.equal(extraArgFlagName("-1"), null);
  assert.equal(extraArgFlagName("-0.5"), null);
  assert.equal(extraArgFlagName("-"), null);
  assert.equal(extraArgFlagName("--"), null);
});

test("an attached -np value still names -np", () => {
  assert.equal(extraArgFlagName("-np8"), "-np");
  assert.equal(extraArgFlagName("-np-1"), "-np");
  assert.equal(extraArgFlagName("-np"), "-np");
});

test("whitespace padding does not hide a flag", () => {
  assert.equal(extraArgFlagName(" --parallel"), "--parallel");
  assert.equal(extraArgFlagName("\t-np "), "-np");
});

test("flags are collected in order without duplicates", () => {
  assert.deepEqual(
    extraArgFlags(["--top-k", "20", "--seed", "42", "--top-k", "30"]),
    ["--top-k", "--seed"],
  );
  assert.deepEqual(extraArgFlags(["20", "42"]), []);
});

test("the token cap mirrors the backend", () => {
  assert.equal(EXTRA_ARGS_MAX_TOKENS, 256);
});
