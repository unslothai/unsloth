// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { enText } from "./helpers/en-text.ts";
import { enhanceMaxTokens } from "../src/features/chat/utils/enhance-max-tokens.ts";
import * as pastedText from "../src/features/chat/utils/pasted-text.ts";
import * as typedSites from "../src/features/chat/utils/typed-sites.ts";
import { readSrc } from "./helpers/kit.ts";
import ts from "./helpers/typescript.mjs";

const MENU = readSrc("components/assistant-ui/prompt-enhance-menu.tsx");
const THREAD = readSrc("components/assistant-ui/thread.tsx");

const RUN = MENU.slice(
  MENU.indexOf("async function runEnhance"),
  MENU.indexOf("function keepKeys"),
);

test("writes go to the starting chat's own composer, whichever chat is shown", () => {
  assert.match(MENU, /threads\.getById\(threadId\)\s*\.composer/);
  assert.match(
    RUN,
    /const target = \(\): Composer \| null => own \?\? \(sameChat\(\) \? shown : null\);/,
  );
  assert.equal(RUN.match(/composer\.setText\(/g)?.length, 1);
});

test("leaving the chat restores the draft once, then stops", () => {
  const leave = RUN.slice(RUN.indexOf("const leaveChat"));
  assert.ok(
    leave.indexOf("write(before)") < leave.indexOf("controller.abort()"),
  );
  assert.match(RUN, /sameChat\(\) \? write\(text\) : leaveChat\(\)/);
  assert.match(RUN, /finally \{\n\s+stopOnSwitch\(\);/);
});

test("another writer wins: the rewrite stops without touching its text", () => {
  assert.match(
    RUN,
    /if \(!ours\.includes\(composer\.getState\(\)\.text\)\) \{\n\s+settled = true;\n\s+controller\.abort\(\);/,
  );
  assert.match(RUN, /if \(!settled\) write\(before\);/);
});

test("sending waits for a running rewrite", () => {
  const submit = THREAD.slice(
    THREAD.indexOf("const handleSubmit = useCallback("),
  );
  const guard = submit.indexOf("usePromptEnhanceRun.getState().running");
  assert.ok(guard > 0 && guard < submit.indexOf("if (isResearchActive)"));
  assert.match(THREAD, /isComposing \|\|\n\s+enhanceRunning;/);
});

test("a rewrite in Side chat keeps the chat's pick, whichever assistant is open next to it", () => {
  assert.match(MENU, /const inSideChat = useInDetachedChat\(\);/);
  assert.match(MENU, /keepPastes,\n\s+inSideChat \? null : undefined,\n\s+\);/);
});

test("dictation waits for a running rewrite", () => {
  const start = THREAD.slice(
    THREAD.indexOf("const startDictation = useCallback("),
  );
  const guard = start.indexOf("usePromptEnhanceRun.getState().running");
  assert.ok(
    guard > 0 && guard < start.indexOf("aui.composer().startDictation()"),
  );
});

test("Undo from another chat also rewrites that chat's saved draft", () => {
  const undo = RUN.slice(
    RUN.indexOf('label: translate("chatExtras.promptEnhance.undo")'),
  );
  assert.match(undo, /target\(\)\?\.setText\(before\);/);
  assert.match(
    undo,
    /if \(!sameChat\(\)\) \{\n\s+saveDraft\?\.\(before, used\.map\(\(paste\) => paste\.text\)\);/,
  );
});

test("the saved draft slot matches the composer's: query chats and shared drafts included", () => {
  assert.match(
    MENU,
    /!item\.remoteId && isQueryDraftId\(newChatNonce\) \? newChatNonce : null/,
  );
  assert.match(
    MENU,
    /const draftId = item\.remoteId \?\? queryId \?\? NEW_CHAT_DRAFT_ID;\n\s+const draftKey = composerDraftKey\(draftId, shared\);\n\s+const pasteDraftKey = composerPasteDraftKey\(draftId, shared\);/,
  );
  assert.match(
    MENU,
    /if \(shared\) publishDraft\(text, ENHANCE_DRAFT_SOURCE\);/,
  );
});

test("leaving the chat does not save over another writer's draft", () => {
  const leave = RUN.slice(RUN.indexOf("const leaveChat"));
  assert.match(leave, /write\(before\);\n\s+if \(settled\) return;/);
  assert.ok(
    leave.indexOf("if (settled) return;\n") <
      leave.indexOf("saveDraft?.(before)"),
  );
});

test("Shorten is a built-in option with its own icon and progress label", () => {
  const options = readSrc("features/chat/prompt-enhance.ts");
  const builtIns = options.slice(
    options.indexOf("BUILT_IN_ENHANCE_OPTIONS"),
    options.indexOf("PROMPT_ENHANCE_STORAGE_KEY"),
  );
  assert.deepEqual(
    [...builtIns.matchAll(/id: "(\w+)"/g)].map((m) => m[1]),
    ["improve", "rephrase", "shorten"],
  );
  assert.match(builtIns, /slightly shorter/i);
  assert.match(
    MENU,
    /shorten: \{\s*verb: "chatExtras\.promptEnhance\.builtIn\.shortening",[^}]*icon: ArrowShrink02Icon,\s*\}/,
  );
  assert.equal(enText("chatExtras.promptEnhance.builtIn.shortening"), "Shortening...");
});

test("Enhance prompt shows no New tag in the + panel", () => {
  assert.match(MENU, /<PlusItemText label=\{t\("settings\.chat\.menu\.enhancePrompt"\)\}/);
  assert.doesNotMatch(MENU, /promptEnhance\.newBadge/);
  assert.equal(enText("settings.chat.menu.enhancePrompt"), "Enhance prompt");
});

test("a pasted-text chip is part of the draft; other attachments are not", async () => {
  const { composerPastes, createPastedTextFile, draftWithPastes } = await import(
    "../src/features/chat/utils/pasted-text.ts"
  );
  const long = "Meeting notes. ".repeat(300);
  const second = "Second paste. ".repeat(300);
  const attachments = [
    { id: "a", file: createPastedTextFile(long) },
    { id: "b", file: new File(["figures"], "figures.txt", { type: "text/plain" }) },
    { id: "c", file: createPastedTextFile(second) },
    { id: "d" },
  ];
  const pastes = composerPastes(attachments);
  assert.deepEqual(
    pastes.map((paste) => paste.id),
    ["a", "c"],
  );
  assert.equal(
    draftWithPastes("summarise this", pastes),
    `summarise this\n\n${long}\n\n${second}`,
  );
  assert.equal(draftWithPastes("", pastes), `${long}\n\n${second}`);
  assert.equal(draftWithPastes("  typed only ", []), "  typed only ");
});

test("a rewrite that used the pasted chips replaces them and Undo brings them back", () => {
  assert.match(RUN, /await enhancePrompt\(\n\s+draft,/);
  const done = RUN.slice(RUN.indexOf("stream(after);"));
  assert.match(
    done,
    /const left = settled \|\| typedOnly \? \[\] : shown\.getState\(\)\.attachments;\n\s+const used = pastes\.filter\(\(paste\) =>\n\s+left\.some\(\(a\) => a\.id === paste\.id\),\n\s+\);\n\s+for \(const paste of used\) void shown\.attachment\(\{ id: paste\.id \}\)\.remove\(\);/,
  );
  const undo = RUN.slice(RUN.indexOf('label: translate("chatExtras.promptEnhance.undo")'));
  assert.match(
    undo,
    /for \(const paste of used\) void target\(\)\?\.addAttachment\(paste\.file\);/,
  );
});

test("a pasted chip alone enables Enhance prompt", () => {
  assert.match(
    THREAD,
    /const composerHasDraft = useAuiState\(\n\s+\(\{ composer \}\) =>\n\s+composer\.text\.trim\(\)\.length > 0 \|\|\n\s+composer\.attachments\.some\(\(attachment\) =>\n\s+isPastedTextFile\(\(attachment as \{ file\?: File \}\)\.file\),/,
  );
  assert.match(THREAD, /disabled=\{!modelLoaded \|\| !composerHasDraft \|\|/);
});

test("a long local draft leaves the budget to the window, not its length", () => {
  const SRC_ENHANCE = readSrc("features/chat/prompt-enhance.ts");
  assert.match(
    SRC_ENHANCE,
    /max_tokens: enhanceMaxTokens\(windowSized, base\.max_tokens, length\),/,
  );
  assert.match(SRC_ENHANCE, /<\/draft>`,\n    draft\.length,/);
  assert.match(SRC_ENHANCE, /windowSized: Boolean\(status\.is_gguf\)/);
  assert.match(SRC_ENHANCE, /return \{ model: picked, windowSized: false \}/);
  assert.equal(enhanceMaxTokens(true, 24, 8000), undefined);
  assert.equal(enhanceMaxTokens(true, 24, 500), 2048);
  // Text-diffusion and external models fall back to a small default when unset.
  assert.equal(enhanceMaxTokens(false, 24, 8000), 2048);
  assert.equal(enhanceMaxTokens(false, 4096, 100), 4096);
});

test("a long streamed rewrite keeps only the last few written prefixes", () => {
  assert.match(RUN, /const ours = \[before\];/);
  assert.match(RUN, /if \(ours\.length > 8\) ours\.splice\(1, 1\);/);
  assert.doesNotMatch(RUN, /new Set\(\[before\]\)/);
});

const js = (code: string) =>
  ts.transpileModule(code, { compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.None } }).outputText;

async function enhance(text: string, replies: string[], { chips = [] as string[], keepPastes = true } = {}) {
  const requests: { system: string; user: string; draft: string }[] = [];
  const source = readSrc("features/chat/prompt-enhance.ts");
  const requestDeps = {
    exports: {},
    PromptEnhanceError: Error,
    enhanceModel: async () => ({ model: "local", windowSized: true }),
    buildShortRequest: async () => ({ max_tokens: 24 }),
    isTypedPart: pastedText.isTypedPart,
    enhanceMaxTokens,
    async *streamChatCompletions({ messages }: { messages: { content: string }[] }) {
      const [system, user] = messages.map((message) => message.content);
      requests.push({ system, user, draft: user.slice(user.indexOf("<draft>\n") + 8, user.lastIndexOf("\n</draft>")) });
      for (const content of replies.shift()!.split(/(?<= )/)) yield { choices: [{ delta: { content } }] };
      yield { choices: [{ delta: {}, finish_reason: "stop" }] };
    },
  };
  const api = new Function(
    ...Object.keys(requestDeps),
    `${js(source.slice(source.indexOf("const SYSTEM_PROMPT")))}\nreturn { enhancePrompt, enhanceTyped: typeof enhanceTyped === "function" && enhanceTyped };`,
  )(...Object.values(requestDeps));
  const composer = {
    text,
    attachments: chips.map((chip) => ({ id: chip, file: pastedText.createPastedTextFile(chip) })),
  };
  const shown = {
    getState: () => composer,
    setText: (next: string) => (composer.text = next),
    attachment: ({ id }: { id: string }) => ({
      remove: async () => void (composer.attachments = composer.attachments.filter((a) => a.id !== id)),
    }),
  };
  const menuDeps = {
    ...api,
    ...pastedText,
    ...typedSites,
    usePromptEnhanceRun: { getState: () => ({ running: false }), setState: () => undefined },
    useChatRuntimeStore: { subscribe: () => () => undefined },
    toast: { loading: () => "id", success: () => undefined, error: (title: string) => assert.fail(title) },
    translate: enText,
    PromptEnhanceError: Error,
  };
  const run = new Function(...Object.keys(menuDeps), `${js(RUN)}\nreturn runEnhance;`)(...Object.values(menuDeps));
  await run(shown, null, null, () => "chat", null, "Fix spelling.", "Improving...", keepPastes);
  return { requests, text: composer.text, chips: composer.attachments.map((a) => a.id) };
}

const RECIPE = "Beef and barley stew (serves 6)\n\n1.5 lb stewing beef, in cubes\n2 onions, sliced\n4 carrots, in thick rounds\n6 cups beef stock";
const LETTER = "Dear tenant,\n\nthe monthly rent will increase from 940 to 1,015 with effect from 1 March. Costs of $& are not included.";

test("a rewritten text names only the websites the user typed", async () => {
  typedSites.notePastedText("Anna: new times are on https://example.com/times");
  const draft = "Compare iana.org. Anna: new times are on https://example.com/times";
  const { text } = await enhance(draft, ["Compare https://example.com/times with iana.org and example.net."], { keepPastes: false });
  assert.match(text, /^Compare https:/);
  assert.deepEqual(typedSites.typedSitesIn(text), ["iana.org"]);
});

test("a website that stands only in a pasted chip does not become a typed one", async () => {
  const chip = "Bob: the slides are on https://example.edu/slides";
  const { text } = await enhance("Compare w3.org.", [`Compare w3.org with https://example.edu/slides.`], { chips: [chip], keepPastes: false });
  assert.equal(text, "Compare w3.org with https://example.edu/slides.");
  assert.deepEqual(typedSites.typedSitesIn(text), ["w3.org"]);
});

test("a request typed above pasted text is rewritten alone and the paste stays as it was", async () => {
  pastedText.rememberInlinePaste?.(RECIPE.replace(/\n/g, "\r\n"));
  for (const [draft, expected] of [
    [`make this for 2 persons\n\n${RECIPE}`, `Make this for 2 people.\n\n${RECIPE}`],
    [`${RECIPE}\n\nmake this for 2 persons`, `${RECIPE}\n\nMake this for 2 people.`],
    [`make this for 2 persons\n${RECIPE.replace("4 carrots", "8 carrots")}\n`, `Make this for 2 people.\n${RECIPE.replace("4 carrots", "8 carrots")}\n`],
  ]) {
    const { requests, text } = await enhance(draft, ["Make this for 2 people."]);
    assert.deepEqual(requests.map((request) => request.draft), ["make this for 2 persons"]);
    assert.match(requests[0].system, /a text that stays attached/);
    assert.equal(text, expected);
  }
});

test("an edited paste whose ending repeats inside it is held out whole", async () => {
  const footer = "\nConfidential. Do not share outside the company.\n";
  const pages = ["Budget for the first quarter.", "Costs went up in spring.", "Hiring stops in autumn."];
  const paste = pages.map((page) => page.repeat(4) + footer).join("").trim();
  pastedText.rememberInlinePaste?.(paste);
  for (const [from, to] of [[`quarter.${footer}`, `half.${footer}`], ["went up", "went down"], ["Hiring stops", "Hiring starts"], [footer, "\n"]]) {
    const edited = paste.replace(from, to);
    for (const below of ["", `\n\n${paste}`]) {
      const draft = `make this short\n\n${edited}\n\nand formal${below}`;
      const { requests, text } = await enhance(draft, ["Make this short:\n\n[pasted text 1]\n\nAnd formal."]);
      const held = `make this short\n\n[pasted text 1]\n\nand formal${below && "\n\n[pasted text 2]"}`;
      assert.equal(requests[0].draft, held);
      assert.ok(text.includes(edited));
    }
  }
});

test("words typed between two pastes with the same opening are rewritten alone", async () => {
  const licence = "# Copyright 2026 the Example authors. Licensed under the MIT licence.\n";
  const first = `${licence}def total(prices):\n    return sum(prices) if prices else 0`;
  const second = `${licence}def average(prices):\n    return sum(prices) / len(prices)`;
  for (const paste of [second, first]) pastedText.rememberInlinePaste?.(paste);
  for (const above of [first, first.replace("total", "add")]) {
    for (const below of [second, second.replace("average", "mean")]) {
      const { requests, text } = await enhance(`${above}\n\ncompare to\n\n${below}`, ["Compare it to:"]);
      assert.deepEqual([requests[0].draft, text], ["compare to", `${above}\n\nCompare it to:\n\n${below}`]);
    }
  }
});

test("a paste that holds an earlier, shorter one stays one text", async () => {
  const short = "Trip plan: two nights in Porto, then the train to Lisbon and three nights near the river.";
  const long = `${short}\nBook the hotel by Friday and ask whether breakfast is included in the price.`;
  for (const paste of [short, long, `Hello,\n${long}`]) pastedText.rememberInlinePaste?.(paste);
  for (const paste of [long, long.replace("Friday", "Monday"), `Hello,\n${long}`]) {
    const { requests, text } = await enhance(`shorten\n${paste}\nand be kind`, ["Shorten:\n[pasted text 1]\nBe kind."]);
    assert.deepEqual([requests[0].draft, text], ["shorten\n[pasted text 1]\nand be kind", `Shorten:\n${paste}\nBe kind.`]);
  }
});

test("pasted code keeps the indentation of its first line", async () => {
  const code = "    for order in orders:\n        if order.paid:\n            ship(order)\n    return len(orders), len(paid)";
  pastedText.rememberInlinePaste?.(`\r\n${code}\n`);
  for (const paste of [code, code.replace("ship", "send"), code.trimStart()]) {
    const { requests, text } = await enhance(`explain\n${paste}\nin short`, ["Explain:\n[pasted text 1]\nBriefly."]);
    assert.deepEqual([requests[0].draft, text], ["explain\n[pasted text 1]\nin short", `Explain:\n${paste}\nBriefly.`]);
  }
});

test("a request typed beside a pasted-text chip is rewritten alone and the chip stays", async () => {
  const chip = "Meeting notes. ".repeat(300);
  const { requests, text, chips } = await enhance("make a email of this", ["Make an email out of this."], { chips: [chip] });
  assert.deepEqual(requests.map((request) => request.draft), ["make a email of this"]);
  assert.deepEqual([text, chips], ["Make an email out of this.", [chip]]);
});

test("words around several pastes are rewritten with the pastes held out, whatever the model does with their names", async () => {
  pastedText.rememberInlinePaste?.(RECIPE);
  pastedText.rememberInlinePaste?.(LETTER);
  const draft = `my recipe:\n${RECIPE}\nthe letter:\n${LETTER}\nwich is longer`;
  const kept = await enhance(draft, ["My recipe:\n[pasted text 1]\nThe letter:\n[pasted text 2]\nWhich is longer?"]);
  assert.deepEqual(kept.requests.map((request) => request.draft), [
    "my recipe:\n[pasted text 1]\nthe letter:\n[pasted text 2]\nwich is longer",
  ]);
  assert.equal(kept.text, `My recipe:\n${RECIPE}\nThe letter:\n${LETTER}\nWhich is longer?`);
  for (const reply of [
    "Which is longer?",
    "Compare [pasted text 1] to [pasted text 2]. [pasted text 1] first.",
    "1. Read [pasted text 1].\n2. Compare it to [pasted text 2].",
    "My recipe:\n[pasted text 2]\nThe letter:\n[pasted text 1]\nWhich is longer?",
  ]) {
    const { text } = await enhance(draft, [reply]);
    assert.equal(text, `${reply}\n\n[pasted text 1]\n${RECIPE}\n\n[pasted text 2]\n${LETTER}`);
  }
  const quoted = await enhance(`translate "${LETTER}" to french`, ['Translate "[pasted text 1]" into French.']);
  assert.equal(quoted.text, `Translate "${LETTER}" into French.`);
});

test("a paste never lands under another one's words, nor behind an indent the model added", async () => {
  const code = "def total(prices):\n    return sum(prices) if prices else 0\n\nprint(total([1.5, 2.5, 4.0]))";
  for (const paste of [RECIPE, LETTER, code]) pastedText.rememberInlinePaste?.(paste);
  const swapped = "My recipe:\n[pasted text 2]\nThe letter:\n[pasted text 1]";
  const labelled = await enhance(`my recipe:\n${RECIPE}\nthe letter:\n${LETTER}`, [swapped]);
  assert.equal(labelled.text, `${swapped}\n\n[pasted text 1]\n${RECIPE}\n\n[pasted text 2]\n${LETTER}`);
  const indented = await enhance(`explain\n${code}\nin short`, ["Explain:\n    [pasted text 1]\nBriefly."]);
  assert.equal(indented.text, `Explain:\n${code}\nBriefly.`);
  const joined = await enhance(`explain\n${code}\nin short`, ["Explain: [pasted text 1]\nBriefly."]);
  assert.equal(joined.text, `Explain:\n${code}\nBriefly.`);
  for (const [reply, expected] of [
    ["Explain:\n[pasted text 1].\nBriefly.", `Explain:\n[pasted text 1].\nBriefly.\n\n[pasted text 1]\n${code}`],
    ["Explain:\n[pasted text 1] \nBriefly.", `Explain:\n${code} \nBriefly.`],
  ]) {
    assert.equal((await enhance(`explain\n${code}  \nin short`, [reply])).text, expected);
    assert.equal((await enhance(`explain\n${code}\nin short`, [reply])).text, expected);
  }
  for (const lead of ["\n  ", "\n", "\n      ", " "]) {
    const typedIndent = await enhance(`explain\n  ${code}\nin short`, [`Explain:${lead}[pasted text 1]\nBriefly.`]);
    assert.equal(typedIndent.text, `Explain:\n  ${code}\nBriefly.`);
  }
});

test("a code fence typed around a paste stays with it, and other wrappers keep both ends", async () => {
  const code = "def total(prices):\n    return sum(prices) if prices else 0\n\nprint(total([1.5, 2.5, 4.0]))";
  pastedText.rememberInlinePaste?.(`${code}\n`);
  for (const block of [`\`\`\`python\n${code}\n\`\`\``, `~~~\n${code}\n\n~~~`]) {
    const { requests, text } = await enhance(`explane this\n${block}\n`, ["Explain this:"]);
    assert.deepEqual([requests[0].draft, text], ["explane this", `Explain this:\n${block}\n`]);
    const alone = await enhance(block, ["Better code."]);
    assert.equal(alone.requests[0].draft, block);
  }
  const twice = `\`\`\`\n${code}\n\`\`\``;
  const both = await enhance(`compare\n${twice}\nto\n${twice}`, ["Compare:\n[pasted text 1]\nwith:\n[pasted text 2]"]);
  assert.equal(both.text, `Compare:\n${twice}\nwith:\n${twice}`);
  const next = "```\nThe totals above are in euros and leave out the delivery fee, which is charged per order.";
  pastedText.rememberInlinePaste?.(next);
  const shared = `\`\`\`\n${code}\n${next}`;
  assert.equal(pastedText.splitInlinePastes(shared).map((part) => part.text).join(""), shared);
  const quoted = await enhance(`explane "${code}"`, ['Explain "[pasted text 1]"']);
  assert.deepEqual([quoted.requests[0].draft, quoted.text], ['explane "[pasted text 1]"', `Explain "${code}"`]);
});

test("a second rewrite does not mix up the names the first one left in the text", async () => {
  for (const paste of [RECIPE, LETTER]) pastedText.rememberInlinePaste?.(paste);
  const draft = `wich is longer\n\n[pasted text 1]\n${RECIPE}\n\n[pasted text 2]\n${LETTER}`;
  const held = "\n\n[pasted text 1]\n[pasted text 3]\n\n[pasted text 2]\n[pasted text 4]";
  const { requests, text } = await enhance(draft, [`Which is longer?${held}`]);
  assert.deepEqual([requests[0].draft, text], [`wich is longer${held}`, draft.replace("wich is longer", "Which is longer?")]);
});

test("a paste alone, typed text alone and an own instruction still rewrite the whole draft", async () => {
  pastedText.rememberInlinePaste?.(RECIPE);
  const chip = "Meeting notes. ".repeat(300);
  const alone = await enhance(` ${RECIPE}\n.`, ["Better recipe."]);
  assert.deepEqual([alone.requests[0].draft, alone.text], [` ${RECIPE}\n.`, "Better recipe."]);
  const chipAlone = await enhance("", ["Better notes."], { chips: [chip] });
  assert.deepEqual([chipAlone.requests[0].draft, chipAlone.text, chipAlone.chips], [chip, "Better notes.", []]);
  const typed = await enhance("make a table", ["Make a table."]);
  const own = await enhance(`make a table\n\n${RECIPE}`, ["Una mesa."], { keepPastes: false });
  assert.deepEqual([own.requests[0].draft, own.text], [`make a table\n\n${RECIPE}`, "Una mesa."]);
  for (const { requests } of [alone, chipAlone, typed, own]) {
    assert.equal(requests[0].user, `Instruction: Fix spelling.\n\n<draft>\n${requests[0].draft}\n</draft>`);
    assert.doesNotMatch(requests[0].system, /attached/);
  }
});

test("a card shown in the text field is still pasted text", async () => {
  const { showPasteInBox } = await import("../src/features/chat/utils/show-paste.ts");
  const globals = { ResizeObserver: class { observe() {} disconnect() {} }, requestAnimationFrame: () => 0 };
  Object.assign(globalThis, globals);
  const input = { value: "make this for 2 persons", focus() {}, addEventListener() {} };
  const card = { attached: () => false, restore: () => undefined, remove: () => undefined };
  const shown = RECIPE.replace("barley", "oat");
  showPasteInBox(input as never, shown, (next) => (input.value = next), card);
  const { requests, text } = await enhance(input.value, ["Make this for 2 people."]);
  assert.deepEqual([requests[0].draft, text], ["make this for 2 persons", `Make this for 2 people.\n\n${shown}`]);
});

test("a short paste counts as typing", async () => {
  pastedText.rememberInlinePaste?.("12 folding chairs");
  const { requests } = await enhance("a table of 12 folding chairs", ["A table of 12 folding chairs."]);
  assert.equal(requests[0].draft, "a table of 12 folding chairs");
});

test("own words moved within the message box count as typing, a paste moved with them does not", async () => {
  const own = "pleese also make shure the tabel has a colum for the price and one for the wieght of each item";
  const list = "Apples 1.20 per kg, pears 2.10 per kg, plums 3.40 per kg, cherries 7.90 per kg, all from the market.";
  pastedText.rememberInlinePaste?.(list);
  const value = `write a tabel\n${own}\n${list}\nthanks`;
  for (const moved of [own, value]) {
    const selectionStart = value.indexOf(moved);
    pastedText.noteComposerCopy({ value, selectionStart, selectionEnd: selectionStart + moved.length } as never);
    pastedText.noteComposerCopy({ value, selectionStart: 3, selectionEnd: 3 } as never);
    pastedText.rememberInlinePaste?.(moved.replace(/\n/g, "\r\n"));
    const { requests } = await enhance(value, ["Table:\n[pasted text 1]\nThanks."]);
    assert.equal(requests[0].draft, `write a tabel\n${own}\n[pasted text 1]\nthanks`);
  }
  for (const on of ["onCopy", "onCut"]) assert.ok(THREAD.includes(`${on}={(event) => noteComposerCopy(event.currentTarget)}`));
});

test("the composer notes what a paste really inserts, and the built-in options hold it out", () => {
  const paste = THREAD.slice(THREAD.indexOf("const handleFilePaste = useCallback("));
  const note = paste.indexOf("rememberInlinePaste(markdown ?? pastedText);");
  assert.ok(note > paste.indexOf("if (attachedPastedText) return;"));
  assert.ok(note < paste.indexOf("insertAtCaret(input, markdown,"));
  assert.match(MENU, /run\(o\.instruction, t\(look\?\.verb \?\? "chatExtras\.promptEnhance\.enhancing"\), true\)/);
});

test("hovering another submenu keeps a new or edited Enhance prompt option", () => {
  const sub = MENU.slice(
    MENU.indexOf("<DropdownMenuSub\n"),
    MENU.indexOf("<PlusSubContent"),
  );
  assert.match(sub, /setExpanded\(false\)/);
  assert.doesNotMatch(sub, /setDraft\(/);
});
