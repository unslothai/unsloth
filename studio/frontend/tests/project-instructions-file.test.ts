// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  EMPTY_AGENTS_MD,
  composeChatInstructions,
  projectInstructionsForModel,
} from "../src/features/chat/utils/agents-md.ts";
import { readSrc } from "./helpers/kit.ts";

const ADAPTER = readSrc("features/chat/api/chat-adapter.ts");
const DIALOG = readSrc("features/chat/components/edit-project-dialog.tsx");

const fillDate = (text: string) => text.replaceAll("{{$date}}", "2026-12-06");

test("the server's file text and project variables reach the model, then {{$date}}", () => {
  const sent = projectInstructionsForModel(
    "Typed rules.",
    { text: "", projectInstructions: "Work on Billing API until {{$date}}.\n" },
    fillDate,
  );
  assert.equal(sent, "Work on Billing API until 2026-12-06.");
  assert.equal(
    composeChatInstructions({ projectInstructions: sent, systemPrompt: "" }),
    "<project_instructions>\nWork on Billing API until 2026-12-06.\n</project_instructions>",
  );
});

test("a failed read or an older server sends the typed text, with {{$date}} filled", () => {
  for (const agentsMd of [EMPTY_AGENTS_MD, { text: "", projectInstructions: null }]) {
    assert.equal(
      projectInstructionsForModel(" Due {{$date}}. ", agentsMd, fillDate),
      "Due 2026-12-06.",
    );
  }
});

test("empty instructions stay empty, so the prompt is byte-identical to before", () => {
  assert.equal(projectInstructionsForModel("", EMPTY_AGENTS_MD, fillDate), "");
  // The server says the project sends nothing (archived): typed text is not resurrected.
  assert.equal(
    projectInstructionsForModel("Typed", { text: "", projectInstructions: "" }, fillDate),
    "",
  );
});

test("only the model gets the resolved text; copies and exports keep what was saved", () => {
  const resolve = ADAPTER.slice(
    ADAPTER.indexOf("export async function resolveChatInstructions("),
    ADAPTER.indexOf("// Answered once per thread and reused"),
  );
  assert.match(
    resolve,
    /projectInstructions: agentsMd\n\s*\? sentProjectInstructions\(typedProjectInstructions, agentsMd, clock\)\n\s*: typedProjectInstructions,/,
  );
  const recount = ADAPTER.slice(
    ADAPTER.indexOf("export async function buildLocalTokenCountHistory("),
    ADAPTER.indexOf("async function resolveSandboxSessionId("),
  );
  assert.match(recount, /projectInstructions: sentProjectInstructions\(/);
});

test("Edit project saves the file path, clears it when unticked, and drops the cached read", () => {
  assert.match(DIALOG, /Read instructions from a file in the project folder/);
  assert.match(
    DIALOG,
    /const draftInstructionsFile = useInstructionsFile\n\s*\? instructionsFile\.trim\(\)\n\s*: "";/,
  );
  assert.match(
    DIALOG,
    /instructionsFile: draftInstructionsFile \|\| null,/,
  );
  assert.match(
    DIALOG,
    /if \(instructionsChanged \|\| instructionsFileChanged\) forgetAgentsMd\(\);/,
  );
  assert.ok(DIALOG.includes("{{$project_name}}") && DIALOG.includes("{{$project_dir}}"));
});
