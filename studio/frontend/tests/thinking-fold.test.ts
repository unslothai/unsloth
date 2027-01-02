// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Parts are grouped by type, so folded calls render as siblings of the Thinking block.

import assert from "node:assert/strict";
import test from "node:test";
import {
  countFoldedToolParts,
  endsFoldedSpan,
  foldEnd,
  foldedToolSummary,
  foldedTurnDuration,
  foldRun,
  governingReasoningEnd,
  isBlankTextPart,
  isFoldedReasoningGroup,
  leadReasoningEnd,
  reasoningRoundKey,
} from "../src/components/assistant-ui/thinking-fold.ts";
import {
  awaitsConfirmation,
  holdsOwnOutput,
  toolRunIsExempt,
} from "../src/components/assistant-ui/tool-fold-exemptions.ts";
import { en } from "../src/i18n/locales/en.ts";
import { SETTINGS_SEARCH_INDEX } from "../src/features/settings/settings-search.ts";
import { readSrc, readSrcAsync } from "./helpers/kit.ts";

const parts = (types: string[]) => types.map((type) => ({ type }));

const twoRounds = parts([
  "reasoning",
  "tool-call",
  "tool-call",
  "reasoning",
  "reasoning",
  "tool-call",
  "text",
  "tool-call",
]);

test("the first thinking block of a span heads it", () => {
  assert.equal(leadReasoningEnd(twoRounds, 0), 0);
  assert.equal(leadReasoningEnd(twoRounds, 5), 0);
  assert.equal(
    leadReasoningEnd(parts(["reasoning", "reasoning", "text"]), 1),
    1,
  );
  assert.equal(
    leadReasoningEnd(parts(["tool-call", "reasoning", "text"]), 0),
    1,
  );
  assert.equal(leadReasoningEnd(parts(["text", "reasoning"]), 0), null);
  assert.equal(leadReasoningEnd(parts(["tool-call", "text"]), 0), null);
  assert.equal(leadReasoningEnd(twoRounds, 7), null);
});

test("a span runs from its lead to the answer", () => {
  assert.deepEqual(foldRun(twoRounds, 0), { start: 0, end: 6 });
  assert.deepEqual(foldRun(twoRounds, 7), { start: 7, end: 8 });
  assert.equal(foldRun(twoRounds, 6), null);
  assert.equal(foldEnd(twoRounds, 0), 6);
  assert.equal(foldEnd(parts(["reasoning", "tool-call"]), 0), 2);
});

test("blank text between thinking and a call does not end the span", () => {
  const blank = [
    { type: "reasoning" },
    { type: "text", text: "\n" },
    { type: "tool-call" },
    { type: "reasoning" },
    { type: "text", text: "The answer." },
  ];
  assert.equal(isBlankTextPart(blank[1]), true);
  assert.equal(isBlankTextPart(blank[4]), false);
  assert.equal(isBlankTextPart({ type: "reasoning" }), false);
  assert.deepEqual(foldRun(blank, 0), { start: 0, end: 4 });
  assert.equal(governingReasoningEnd(blank, 2), 0);
  assert.equal(isFoldedReasoningGroup(blank, 3), true);
  assert.equal(countFoldedToolParts(blank, 0), 1);
  const trailing = [
    { type: "reasoning" },
    { type: "tool-call" },
    { type: "text", text: " " },
    { type: "text", text: "The answer." },
  ];
  assert.equal(endsFoldedSpan(trailing, 1), true);
  assert.equal(endsFoldedSpan(trailing, 2), false);
});

test("a continuation's seeded reply sits before the new round, not in it", () => {
  const continued = [
    { type: "text", text: "What I had so far." },
    { type: "reasoning" },
    { type: "tool-call" },
    { type: "tool-call" },
    { type: "reasoning" },
    { type: "text", text: "And the rest." },
  ];
  assert.equal(leadReasoningEnd(continued, 1), 1);
  assert.equal(governingReasoningEnd(continued, 2), 1);
  assert.equal(isFoldedReasoningGroup(continued, 4), true);
  assert.equal(countFoldedToolParts(continued, 1), 2);
  assert.equal(endsFoldedSpan(continued, 4), true);
  const twoSpans = [
    { type: "reasoning" },
    { type: "tool-call" },
    { type: "text", text: "First." },
    { type: "reasoning" },
    { type: "tool-call" },
    { type: "text", text: "Second." },
  ];
  assert.equal(leadReasoningEnd(twoSpans, 1), 0);
  assert.equal(leadReasoningEnd(twoSpans, 4), 3);
  assert.equal(governingReasoningEnd(twoSpans, 4), 3);
  assert.equal(countFoldedToolParts(twoSpans, 3), 1);
});

test("every group before the answer folds under the lead", () => {
  for (const start of [1, 2, 3, 5]) {
    assert.equal(governingReasoningEnd(twoRounds, start), 0);
  }
  assert.equal(governingReasoningEnd(twoRounds, 0), null);
  assert.equal(isFoldedReasoningGroup(twoRounds, 3), true);
  assert.equal(isFoldedReasoningGroup(twoRounds, 0), false);
});

test("calls with no thinking before them, or after the answer, stay put", () => {
  assert.equal(governingReasoningEnd(parts(["tool-call"]), 0), null);
  assert.equal(
    governingReasoningEnd(parts(["tool-call", "reasoning"]), 0),
    null,
  );
  assert.equal(governingReasoningEnd(twoRounds, 7), null);
  assert.equal(
    isFoldedReasoningGroup(parts(["reasoning", "text", "reasoning"]), 2),
    false,
  );
});

test("the lead counts every call it holds and none after the answer", () => {
  assert.equal(countFoldedToolParts(twoRounds, 0), 3);
  assert.equal(countFoldedToolParts(parts(["reasoning", "text"]), 0), 0);
});

test("a run the thread keeps visible is not counted as held", () => {
  const exempt = (start: number) => start === 1;
  assert.equal(countFoldedToolParts(twoRounds, 0, exempt), 1);
  assert.equal(
    countFoldedToolParts(twoRounds, 0, () => true),
    0,
  );
  const seen: [number, number][] = [];
  countFoldedToolParts(twoRounds, 0, (start, end) => {
    seen.push([start, end]);
    return false;
  });
  assert.deepEqual(seen, [
    [1, 2],
    [5, 5],
  ]);
});

test("calls whose output lives only in their card stay visible", () => {
  const call = (toolName: string, result?: unknown) => ({
    type: "tool-call",
    toolName,
    toolCallId: `c-${toolName}`,
    result,
  });
  assert.equal(holdsOwnOutput(call("image_generation")), true);
  assert.equal(holdsOwnOutput(call("render_html")), true);
  assert.equal(holdsOwnOutput(call("python")), true);
  assert.equal(
    holdsOwnOutput(
      call("terminal", {
        text: "",
        images: [],
        sessionId: "s",
        files: [{ name: "a.txt", size: 3 }],
      }),
    ),
    true,
  );
  const mcpImages = {
    text: "two charts",
    images: [{ data: "iVBORw0KGgo=", mimeType: "image/png" }],
  };
  assert.equal(holdsOwnOutput(call("mcp__charts__plot", mcpImages)), true);
  assert.equal(
    holdsOwnOutput(call("mcp__charts__plot", { text: "none", images: [] })),
    false,
  );
  assert.equal(
    holdsOwnOutput(call("mcp__charts__plot", { text: "bad", images: ["x"] })),
    false,
  );
  assert.equal(holdsOwnOutput(call("web_search")), false);
  assert.equal(holdsOwnOutput(call("terminal", "plain output")), false);
  assert.equal(holdsOwnOutput({ type: "reasoning" }), false);
  assert.equal(
    awaitsConfirmation(call("terminal"), { "c-terminal": {} }),
    true,
  );
  assert.equal(awaitsConfirmation(call("terminal"), {}), false);
  const run = [
    call("web_search"),
    call("image_generation"),
    call("web_search"),
  ];
  assert.equal(toolRunIsExempt(run, 0, 2, {}), true);
  assert.equal(toolRunIsExempt(run, 0, 0, {}), false);
  assert.equal(toolRunIsExempt(run, 0, 0, { "c-web_search": {} }), true);
});

test("the tool group and the header share one exemption rule", () => {
  const rules = readSrc("components/assistant-ui/tool-fold-exemptions.ts");
  assert.match(rules, /export function holdsOwnOutput/);
  assert.match(rules, /export function awaitsConfirmation/);
  assert.match(rules, /export function toolRunIsExempt/);
  const toolGroup = readSrc("components/assistant-ui/tool-group.tsx");
  assert.match(toolGroup, /\.some\(holdsOwnOutput\)/);
  assert.match(toolGroup, /awaitsConfirmation\(part, awaitingAnswer\)/);
  const reasoning = readSrc("components/assistant-ui/reasoning.tsx");
  assert.match(
    reasoning,
    /countFoldedToolParts\(message\.parts, endIndex, \(start, end\) =>\n\s*toolRunIsExempt\(message\.parts, start, end, awaitingAnswer\),/,
  );
  for (const source of [toolGroup, reasoning]) {
    assert.match(source, /\{ \.\.\.toolConfirmations, \.\.\.toolNetworkRequests \}/);
  }
});

test("the rule that closes the trace goes on the last thing before the answer", () => {
  assert.equal(endsFoldedSpan(twoRounds, 5), true);
  assert.equal(endsFoldedSpan(twoRounds, 3), false);
  assert.equal(endsFoldedSpan(twoRounds, 4), false);
  assert.equal(endsFoldedSpan(twoRounds, 7), false);
  assert.equal(endsFoldedSpan(parts(["reasoning", "text"]), 0), true);
  assert.equal(endsFoldedSpan(parts(["reasoning", "tool-call"]), 1), false);
  const reasoning = readSrc("components/assistant-ui/reasoning.tsx");
  const toolGroup = readSrc("components/assistant-ui/tool-group.tsx");
  assert.equal(
    reasoning.match(/closesTrace && <ReasoningEndRule capped=\{(?:capped|false)\} \/>/g)?.length,
    1,
  );
  assert.match(
    toolGroup,
    /closesTrace && \(\n\s*<div\n\s*data-slot="reasoning-end-rule"/,
  );
  assert.match(
    reasoning,
    /: message\.parts\[endIndex \+ 1\]\?\.type === "text",/,
  );
});

test("opening reasoning or tools detaches only after the reply stops running", () => {
  const reasoning = readSrc("components/assistant-ui/reasoning.tsx");
  assert.match(reasoning, /messageRunning = useAuiState\(\s*\(\{ message \}\) => message\.status\?\.type === "running"/);
  assert.match(reasoning, /detachIfComplete = useCallback\(\(\) => \{\s*if \(!messageRunning\) detachFromBottom\(\);/);
  assert.match(reasoning, /if \(open\) detachIfComplete\(\);/);
  assert.match(reasoning, /if \(!tailExpanded\) detachIfComplete\(\);/);
  for (const file of ["tool-group.tsx", "tool-fallback.tsx"]) {
    const source = readSrc(`components/assistant-ui/${file}`);
    assert.match(
      source,
      /if \(!open\) \{\n\s*lockScroll\(\);\n\s*\} else if \(!messageRunning\) \{\n\s*detachFromBottom\(\);\n\s*\}/,
      file,
    );
  }
  const hook = readSrc(
    "components/assistant-ui/use-intent-aware-autoscroll.tsx",
  );
  assert.match(
    hook,
    /export function useDetachThreadFromBottom\(\): \(\) => void/,
  );
});

test("the header row keeps its height when Copy appears", () => {
  const reasoning = readSrc("components/assistant-ui/reasoning.tsx");
  // A bare span would take the paragraph line-height and push the label down when opened.
  assert.match(
    reasoning,
    /<span className="ml-auto flex items-center gap-1 leading-none">/,
  );
});

test("the lead reports the turn's thinking time added up", () => {
  const byStart: Record<number, number | undefined> = { 0: 4, 3: 6 };
  const resolve = (_parts: readonly { type: string }[], start: number) =>
    byStart[start];
  assert.equal(foldedTurnDuration(twoRounds, 0, resolve), 10);
  assert.equal(
    foldedTurnDuration(twoRounds, 0, (_p, start) =>
      start === 3 ? 6 : undefined,
    ),
    6,
  );
  assert.equal(
    foldedTurnDuration(twoRounds, 0, () => undefined),
    undefined,
  );
  assert.equal(foldedTurnDuration(parts(["text"]), 0, resolve), undefined);
});

test("the header says how many calls it is holding", () => {
  assert.equal(foldedToolSummary(0), null);
  assert.equal(foldedToolSummary(1), "1 tool call");
  assert.equal(foldedToolSummary(12), "12 tool calls");
  const toolGroup = readSrc("components/assistant-ui/tool-group.tsx");
  assert.match(
    toolGroup,
    /const label = `\$\{count\} tool \$\{count === 1 \? "call" : "calls"\}`;/,
  );
});

test("two blocks in one message stay apart", () => {
  assert.notEqual(reasoningRoundKey("m1", 0), reasoningRoundKey("m1", 3));
  assert.notEqual(reasoningRoundKey("m1", 0), reasoningRoundKey("m2", 0));
});

// Layout effect: folded parts render after the block in the same commit.
test("the lead publishes its open state before the frame", async () => {
  const reasoning = await readSrcAsync("components/assistant-ui/reasoning.tsx");
  assert.match(
    reasoning,
    /useLayoutEffect\(\(\) => \{\n\s*if \(!foldLead\) return;\n\s*setReasoningRoundOpen\(roundKey, isOpen\);\n\s*\}, \[foldLead, isOpen, roundKey\]\);/,
  );
  assert.match(
    reasoning,
    /useLayoutEffect\(\(\) => \(\) => clearReasoningRound\(roundKey\), \[roundKey\]\);/,
  );
  const store = readSrc("features/chat/stores/reasoning-round-store.ts");
  assert.match(store, /open: Record<string, boolean>;/);
  const toolGroup = readSrc("components/assistant-ui/tool-group.tsx");
  assert.match(toolGroup, /state\.open\[roundKey\] \?\? false/);
  assert.match(reasoning, /state\.open\[roundKey\] \?\? false/);
});

test("later thinking rounds render inside the lead, with no header of their own", async () => {
  const reasoning = await readSrcAsync("components/assistant-ui/reasoning.tsx");
  assert.match(
    reasoning,
    /if \(folded\) \{\n\s*return <FoldedReasoningRound \{\.\.\.props\} \/>;\n\s*\}/,
  );
  assert.match(reasoning, /data-slot="reasoning-folded-round"/);
  const foldedRound = reasoning.slice(
    reasoning.indexOf("const FoldedReasoningRound"),
    reasoning.indexOf("const ReasoningGroupBlock"),
  );
  assert.match(foldedRound, /const transcript = useReasoningTranscriptMode\(/);
  assert.match(foldedRound, /<ReasoningBody\n/);
  assert.match(
    reasoning,
    /foldLead \? foldEnd\(message\.parts, endIndex\) - 1 : endIndex/,
  );
  assert.match(reasoning, /endIndex=\{copyEndIndex\}/);
  const trigger = reasoning.slice(
    reasoning.indexOf("function ReasoningTrigger"),
    reasoning.indexOf("function ReasoningContent"),
  );
  assert.ok(
    trigger.indexOf("{foldedSummary ? (") >
      trigger.indexOf("</span>\n      {/*"),
    "the count is inside the label and lost while active",
  );
  assert.match(
    reasoning,
    /if \(foldLead && \(part\?\.type === "reasoning" \|\| isBlankTextPart\(part\)\)\)/,
  );
});

test("a folded run is hidden, not unmounted", () => {
  const toolGroup = readSrc("components/assistant-ui/tool-group.tsx");
  // One wrapper either way, so approvals change visibility only and cards keep their state.
  assert.match(
    toolGroup,
    /className=\{cn\(!\(roundOpen \|\| exempt\) && "hidden"\)\}/,
  );
  assert.match(toolGroup, /data-slot="tool-run-under-thinking"/);
  const reasoning = readSrc("components/assistant-ui/reasoning.tsx");
  assert.match(reasoning, /!open && "hidden"/);
});

test("output and approvals are never folded away", () => {
  const toolGroup = readSrc("components/assistant-ui/tool-group.tsx");
  assert.match(
    toolGroup,
    /const underThinking = foldToolActivity && roundKey !== null;\n\s*const exempt = containsUngroupedTool \|\| hasPendingConfirmation;/,
  );
  assert.match(toolGroup, /if \(!underThinking\) \{\n\s*return group;\n\s*\}/);
});

test("the preference ships on and survives a reload", () => {
  const prefs = readSrc("features/chat/stores/chat-preferences-store.ts");
  assert.match(prefs, /foldToolActivityIntoThinking: true,/);
  assert.match(
    prefs,
    /foldToolActivityIntoThinking:\n\s*saved\?\.foldToolActivityIntoThinking \?\? true,/,
  );
});

test("the folded tools row uses a sticky header and lists all sources", () => {
  const reasoning = readSrc("components/assistant-ui/reasoning.tsx");
  assert.match(reasoning, /createPortal\(body, host\)/);
  assert.match(
    reasoning,
    /isOpen &&\s*"sticky top-\[var\(--thread-header-offset,var\(--studio-chat-header-height,48px\)\)\] z-20 bg-background/,
  );
  assert.match(
    reasoning,
    /before:bottom-full before:h-\[var\(--thread-header-offset,var\(--studio-chat-header-height,48px\)\)\] before:bg-background/,
  );
  assert.match(reasoning, /rootRect\.bottom <= viewportRect\.top \+ offset/);
  assert.match(
    reasoning,
    /foldLead && foldedToolCount > 0 \? \(\s*<div style=\{\{ order: 999999 \}\} className="mt-1">\s*<SourcesGroup showAll \/>/,
  );
  const toolGroup = readSrc("components/assistant-ui/tool-group.tsx");
  assert.match(toolGroup, /createPortal\(foldedNode, roundHost\)/);
  const sources = readSrc("components/assistant-ui/sources.tsx");
  assert.match(sources, /const seenUrls = new Set<string>\(\);/);
  assert.match(sources, /showAll\?: boolean;/);
  const thread = readSrc("components/assistant-ui/thread.tsx");
  assert.match(thread, /aui-assistant-action-bar-root[^\n]*flex-1/);
  assert.match(
    thread,
    /MessageResponseModelBadge className="ml-auto h-8[^\n]*text-ui-13 leading-none"/,
  );
  const badge = readSrc("components/assistant-ui/message-response-details-sheet.tsx");
  assert.doesNotMatch(badge, /group-focus-within\/assistant-message:opacity-100/);
  assert.match(thread, /const FloatingResponseModelBadge: FC = \(\) => null;/);
  assert.match(thread, /const FoldedSourcesGroup: FC =/);
  assert.match(thread, /countFoldedToolParts\(/);
});

test("the setting is in the Chat tab and findable", () => {
  const chatTab = readSrc("features/settings/tabs/chat-tab.tsx");
  assert.match(chatTab, /t\("settings\.chat\.tools\.foldIntoThinking"\)/);
  assert.match(
    chatTab,
    /checked=\{foldToolActivityIntoThinking && !foldBlockedByAlwaysExpanded\}\n\s*disabled=\{foldBlockedByAlwaysExpanded\}\n\s*onCheckedChange=\{setFoldToolActivityIntoThinking\}/,
  );
  assert.match(
    chatTab,
    /const foldBlockedByAlwaysExpanded = toolVisibility === "expanded";/,
    "the row no longer works out when the fold is unavailable",
  );
  assert.ok(
    SETTINGS_SEARCH_INDEX.chat.includes("settings.chat.tools.foldIntoThinking"),
    "the setting cannot be found by search",
  );
  assert.equal(
    en.settings.chat.tools.foldIntoThinking,
    "Group tool calls under Thinking",
  );
  assert.ok(en.settings.chat.tools.foldIntoThinkingDescription.length > 0);
  assert.ok(en.settings.chat.tools.foldIntoThinkingBlocked.length > 0);
});

test("the two visibility rows replaced the pair of collapse switches", () => {
  const chatTab = readSrc("features/settings/tabs/chat-tab.tsx");
  for (const key of [
    "settings.chat.thinking.visibility",
    "settings.chat.tools.visibility",
  ]) {
    assert.ok(
      SETTINGS_SEARCH_INDEX.chat.includes(key as never),
      `${key} cannot be found by search`,
    );
    assert.ok(
      chatTab.includes(`t("${key}")`),
      `${key} is indexed but not rendered, so search scrolls to nothing`,
    );
  }
  for (const value of ["collapsed", "auto", "expanded"]) {
    assert.ok(
      chatTab.includes(`<SelectItem value="${value}">`),
      `the ${value} option is missing from Display`,
    );
  }
  assert.equal(
    /collapseThinkingByDefault|collapseToolActivityByDefault/.test(chatTab),
    false,
    "an old collapse switch is still wired up alongside its replacement",
  );
});
