// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import type * as SelectionQuoteLayerModule from "../src/components/assistant-ui/selection-quote-layer.tsx";
import { normalizeQuoteText } from "../src/features/chat/quotes/quote-prompt.ts";
import { useSelectionQuotes } from "../src/features/chat/quotes/selection-quotes-store.ts";
import {
  annotationsContentText,
  parseAnnotationsContent,
} from "../src/features/chat/utils/document-annotations.ts";
import {
  isBackendRouteUrl,
  resetApiBase,
  setApiBase,
} from "../src/lib/api-base.ts";
import { installLocalStorageFake, readSrc } from "./helpers/kit.ts";
import {
  type StubElement,
  loadWithStubs,
  stubJsxRuntime,
} from "./helpers/module-stubs.ts";

test("chat annotations round-trip, comment optional", () => {
  const annotations = {
    file: "Release notes",
    chat: true,
    items: [
      { quote: "Remote access", request: "Windows too?" },
      { quote: "New models", request: "" },
    ],
  };
  const text = annotationsContentText(annotations);
  assert.match(
    text,
    /^<document_annotations file="Release notes" chat="true">/,
  );
  assert.deepEqual(parseAnnotationsContent(text), annotations);
  assert.equal(
    parseAnnotationsContent(
      annotationsContentText({ file: "a.pdf", items: [] }),
    )?.chat,
    undefined,
  );
});

test("quotes are kept per chat", () => {
  const store = useSelectionQuotes.getState();
  const id = store.add("a", "alpha", null);
  store.add("b", "beta", null);
  store.setComment("a", id, " note ");
  assert.equal(useSelectionQuotes.getState().byThread.a?.[0]?.comment, "note");
  store.clear("a");
  assert.equal(useSelectionQuotes.getState().byThread.a, undefined);
  assert.equal(useSelectionQuotes.getState().byThread.b?.length, 1);
  store.clear("b");
});

test("quotes are staged after the send gates, before the queue branch", () => {
  const source = readSrc("components/assistant-ui/thread.tsx");
  const submit = source.indexOf("const handleSubmit = useCallback(");
  const stage = source.indexOf("stageSelectionQuotes(intent)", submit);
  assert.ok(
    stage > source.indexOf("if (disabled || shouldBlockSend()) {", submit),
  );
  assert.ok(stage < source.indexOf("const liveThreadIsRunning =", stage));
  const layer = readSrc("components/assistant-ui/selection-quote-layer.tsx");
  assert.match(layer, /<Mark\b[\s\S]*<CommentForm\b/);
});

test("Read aloud speaks the selection once, and never a stale one", async () => {
  const { readSelectionNext, takeReadSelection } = await import(
    "../src/features/chat/voice/read-aloud-selection.ts"
  );
  readSelectionNext("just this", 1000);
  assert.equal(takeReadSelection(1500), "just this");
  assert.equal(takeReadSelection(1600), null);
  readSelectionNext("too old", 1000);
  assert.equal(takeReadSelection(4000), null);
  assert.match(
    readSrc("features/chat/adapters/studio-speech-synthesis-adapter.ts"),
    /takeReadSelection\(\);[\s\S]{0,120}selected \?\? \(routed \? routed\.text : spokenText\)/,
  );
});

test("a triple-click boundary may not pull in later messages; reopening drops a stale draft", () => {
  const layer = readSrc("components/assistant-ui/selection-quote-layer.tsx");
  // The selection's last text node must sit in the same reply as its first.
  assert.match(layer, /!reply\.contains\(last\)/);
  assert.match(
    layer,
    /typed\.session === session \? typed\.text : \(editing\?\.comment \?\? ""\)/,
  );
});

test("parked sends stage quotes; focus leaving the comment form saves it", () => {
  const source = readSrc("components/assistant-ui/thread.tsx");
  const release = source.indexOf(
    "// Fire the parked send once all waits clear",
  );
  // With the parked send's own follow-up behavior, not the current default.
  const staged = source.indexOf(
    "stageQuotesRef.current(\n        followUpSubmitIntent(useChatPreferencesStore.getState().followUpBehavior, behavior),",
    release,
  );
  assert.ok(staged > release);
  assert.ok(staged < source.indexOf("sendReservedComposer();", release));
  assert.match(
    readSrc("components/assistant-ui/selection-quote-layer.tsx"),
    /addEventListener\("focusin", onFocusIn, true\)/,
  );
});

test("a whole-paragraph selection is read from its text, not from the next block's button", () => {
  const layer = readSrc("components/assistant-ui/selection-quote-layer.tsx");
  assert.match(
    layer,
    /selectedTextNodes\(selected\)\.filter\(\s*\(text\) => !text\.parentElement\?\.closest\(EDITABLE_SELECTOR\),?\s*\)/,
  );
  assert.match(
    layer,
    /!\(text === range\.endContainer && range\.endOffset === 0\)/,
  );
});

type QuoteNode = { data: string; href?: string; hidden?: boolean; editable?: boolean };

let charsRead = 0;

function pressQuoteButtons(
  pieces: QuoteNode[],
  endOffset?: number,
  formula = false,
  rejectAdd = false,
) {
  let swapped = false;
  const nodes = pieces.map(({ data, href, editable }, index) => {
    const link = href && {
      getAttribute: () => href,
      contains: (node: { index: number }) => node.index === index,
      index,
    };
    const passage = {
      getAttribute: () => "message",
      closest: (selector: string) => {
        if (selector === "[data-message-id]") return passage;
        if (selector === "a[href]") return link;
        return editable ? passage : null;
      },
    };
    return { data, length: data.length, nodeType: 3, parentElement: passage, index };
  });
  const range = {
    commonAncestorContainer: nodes.length === 1 ? nodes[0] : { nodeType: 1 },
    startContainer: nodes[0],
    startOffset: 0,
    endContainer: nodes.at(-1)!,
    endOffset: endOffset ?? nodes.at(-1)!.length,
    intersectsNode: () => true,
    setEndAfter(link: { index: number }) {
      this.endContainer = nodes[link.index];
      this.endOffset = this.endContainer.length;
    },
    setStartBefore(link: { index: number }) {
      this.startContainer = nodes[link.index];
    },
    setStartAfter(link: { index: number }) {
      this.startContainer = nodes[link.index + 1] ?? { index: nodes.length };
    },
    compareBoundaryPoints: (_how: number, other: unknown) => (other === range ? 0 : 1),
    cloneRange() { return { ...this }; },
    toString() {
      const shown = pieces.map(({ data, hidden }, i) => {
        if (hidden || i < this.startContainer.index || i > this.endContainer.index) return "";
        return i === this.endContainer.index ? data.slice(0, this.endOffset) : data;
      }).join("");
      charsRead += shown.length;
      return shown;
    },
  };
  const moved = { ...range, toString: () => "another" };
  let selected: typeof range | null = moved;
  let picked: unknown = { text: normalizeQuoteText(range.toString()), range };
  const taken: string[] = [];
  const store = {
    byThread: {},
    editing: null,
    add: (_thread: string, text: string, mark: Range) => {
      assert.equal(mark, range);
      taken.push(text);
    },
    openEditor: () => {},
  };
  Object.assign(globalThis, {
    Node: { ELEMENT_NODE: 1, TEXT_NODE: 3 },
    NodeFilter: { SHOW_TEXT: 4 },
    Range: { START_TO_START: 0, END_TO_END: 2 },
    document: {
      createTreeWalker: () => {
        const it = nodes.values();
        return { nextNode: () => it.next().value };
      },
      getSelection: () => ({
        get rangeCount() {
          return selected ? 1 : 0;
        },
        getRangeAt: () => {
          if (!selected) throw new RangeError("IndexSizeError");
          return selected;
        },
        removeAllRanges() { selected = null; },
        addRange(added: typeof range) { selected = rejectAdd ? null : added; },
        toString: () => selected !== moved && swapped ? "Take 10 mg" : selected?.toString(),
      }),
    },
  });
  const { SelectionQuoteLayer } = loadWithStubs<typeof SelectionQuoteLayerModule>(
    new URL("../src/components/assistant-ui/selection-quote-layer.tsx", import.meta.url),
    {
      react: {
        useCallback: (callback: unknown) => callback,
        useEffect: () => {},
        useLayoutEffect: () => {},
        useRef: (current: unknown) => ({ current }),
        useState: (value: unknown) => {
          const state = picked ?? value;
          picked = undefined;
          return [state, () => {}];
        },
      },
      "react/jsx-runtime": stubJsxRuntime(),
      "react-dom": { createPortal: (node: unknown) => node },
      "@assistant-ui/react": {
        useAui: () => ({ thread: () => ({ message: () => ({ speak() {} }) }) }),
      },
      "@hugeicons/react": {},
      "@/features/browser": { panelViewsAvailable: () => true },
      "@/features/browser/annotate-parts": {},
      "@/features/chat/quotes/quote-prompt": { normalizeQuoteText },
      "@/features/chat/quotes/selection-quotes-store": {
        EMPTY_QUOTES: [],
        useSelectionQuotes: Object.assign(
          (select: (state: typeof store) => unknown) => select(store),
          { getState: () => store },
        ),
      },
      "@/features/chat/runtime-provider": { useInDetachedChat: () => false },
      "@/features/chat/side-chat-return": { askInSideChat: (text: string) => taken.push(text) },
      "@/features/chat/voice/read-aloud-selection": {
        readSelectionNext: (text: string) => taken.push(text),
      },
      "@/features/settings/stores/voice-settings-store": { useVoiceSettingsStore: () => true },
      "@/i18n": { useT: () => (key: string) => key },
      "@/lib/action-bar-icons": {},
      "@/lib/api-base": { isBackendRouteUrl },
      "@/lib/utils": { cn: () => "" },
      "./thread-fast-copy": {
        swapFormulas: () => {
          if (!formula) return null;
          swapped = true;
          return () => {
            swapped = false;
          };
        },
      },
    },
  );
  const layer = SelectionQuoteLayer({
    threadKey: "thread",
    viewportRef: { current: null },
  } as never) as unknown;
  const press = (node: unknown): void => {
    if (Array.isArray(node)) return node.forEach(press);
    const element = node as StubElement | null;
    if (element?.type === "button") (element.props.onClick as () => void)();
    else if (element?.props) press(element.props.children);
  };

  press(layer);

  assert.equal(swapped, false);
  return taken;
}

test("the toolbar's buttons take a formula once, and put the page back", () => {
  const taken = pressQuoteButtons([{ data: "Take 1010 mg" }], undefined, true);
  assert.deepEqual(taken, ["Take 10 mg", "Take 10 mg", "Take 10 mg"]);
});

test("both chat actions identify the chosen link while speech keeps just the label", () => {
  const guide = { data: "Download", href: "https://example.test/guide" };
  const sheet = { data: "Download", href: "http://example.test/sheet" };
  for (const link of [sheet, guide]) {
    const quote = `Download (${link.href})`;
    assert.deepEqual(pressQuoteButtons([link]), [quote, quote, "Download"]);
  }
  const both = `Download (${guide.href}) or Download (${sheet.href})`;
  assert.deepEqual(pressQuoteButtons([guide, { data: " or " }, sheet]), [
    both, both, "Download or Download",
  ]);
});

test("a selection of many links is not read again from its start for every link", () => {
  const links = Array.from({ length: 300 }, (_, i) => ({ data: `Doc ${i}`, href: `https://example.test/${i}` }));
  const pieces = links.flatMap((link) => [link, { data: " and " }]);
  const plain = links.map(({ data }) => `${data} and`).join(" ");
  charsRead = 0;
  const [chat, side, speech] = pressQuoteButtons(pieces);
  assert.equal(chat, links.map(({ data, href }) => `${data} (${href}) and`).join(" "));
  assert.equal(side, chat);
  assert.equal(speech, plain);
  assert.ok(charsRead < plain.length * 20, `read ${charsRead} characters of ${plain.length}`);
});

test("quotes skip adjacent, invisible, editable, literal and non-web links", () => {
  const href = "https://example.test";
  const plain = { data: "Plain" };
  const adjacent = pressQuoteButtons([plain, { data: "next", href }], 0);
  assert.deepEqual(adjacent, ["Plain", "Plain", "Plain"]);
  const controls = pressQuoteButtons([
    { data: href, href },
    { data: " hidden", href, hidden: true },
    { data: " edit", href, editable: true },
    { data: " mail", href: "mailto:hello@example.test" },
    { data: " local", href: "/file" },
  ]);
  assert.deepEqual(controls, Array(3).fill(`${href} edit mail local`));
});

test("quotes skip Studio backend URLs and survive dropped selections", () => {
  setApiBase(8888);
  try {
    const taken = pressQuoteButtons([
      {
        data: "Signed",
        href: "http://127.0.0.1:8888/api/inference/images/gallery/1/file-signed?token=secret",
      },
      { data: " and " },
      { data: "File", href: "http://127.0.0.1:8888/api/files/report" },
      { data: " and " },
      { data: "Models", href: "http://127.0.0.1:8888/v1/models" },
      { data: " and " },
      { data: "External", href: "https://example.test/api/doc" },
    ]);
    const expected = "Signed and File and Models and External (https://example.test/api/doc)";
    assert.deepEqual(taken, [
      expected,
      expected,
      "Signed and File and Models and External",
    ]);
  } finally {
    resetApiBase();
  }
  const dropped = pressQuoteButtons(
    [{ data: "Download", href: "https://example.test/guide" }],
    undefined,
    false,
    true,
  );
  assert.deepEqual(dropped, ["Download", "Download", "Download"]);
});

test("selection drafts survive reload and clear when removed, staged or deleted", async () => {
  const { store } = installLocalStorageFake();
  const { bindQuoteDraft } = await import("../src/features/chat/quotes/selection-quotes-store.ts");
  const { clearComposerDraft } = await import("../src/features/chat/utils/composer-draft.ts");
  const quotes = useSelectionQuotes.getState();
  const stop = bindQuoteDraft("saved", "first");
  const id = quotes.add("first", "Train ticket", null);
  quotes.setComment("first", id, "Overnight?");
  quotes.add("first", "Flight", null);
  stop();
  quotes.clear("first");
  const reload = bindQuoteDraft("saved", "second");
  const restored = useSelectionQuotes.getState().byThread.second;
  assert.deepEqual(restored.map(({ text, comment }) => [text, comment]), [
    ["Train ticket", "Overnight?"], ["Flight", ""],
  ]);
  quotes.remove("second", id);
  assert.equal(JSON.parse(store.get("chat-draft-quotes:saved")!).length, 1);
  quotes.clear("second");
  assert.equal(store.size, 0);
  quotes.add("second", "Another", null);
  clearComposerDraft("saved");
  quotes.add("second", "Late", null);
  assert.equal(store.size, 0);
  reload();
  quotes.clear("second");
});

test("saving a temporary chat stores the quotes it already has", async () => {
  const { store } = installLocalStorageFake();
  const { bindQuoteDraft } = await import("../src/features/chat/quotes/selection-quotes-store.ts");
  const { markThreadIncognito, unmarkThreadIncognito } = await import("../src/features/chat/utils/incognito-threads.ts");
  const quotes = useSelectionQuotes.getState();
  const slot = "chat-draft-quotes:kept";
  markThreadIncognito("kept");
  quotes.add("item", "Train ticket", null);
  bindQuoteDraft("kept", "item")();
  assert.equal(store.size, 0);
  unmarkThreadIncognito("kept");
  bindQuoteDraft("kept", "item")();
  assert.equal(JSON.parse(store.get(slot)!)[0].text, "Train ticket");
  store.set(slot, "newer");
  bindQuoteDraft("kept", "item")();
  assert.equal(store.get(slot), "newer");
  quotes.clear("item");
});

test("quotes respect temporary chats and newer edits in another window", async () => {
  const { store } = installLocalStorageFake();
  const { bindQuoteDraft } = await import("../src/features/chat/quotes/selection-quotes-store.ts");
  const quotes = useSelectionQuotes.getState();
  const stop = bindQuoteDraft("temporary-1", "temp");
  quotes.add("temp", "Temporary", null);
  assert.equal(store.size, 0);
  stop();
  quotes.clear("temp");
  const end = bindQuoteDraft("permanent", "normal");
  quotes.add("normal", "Original", null);
  store.set("chat-draft-quotes:permanent", "newer");
  quotes.clear("normal");
  end();
  assert.equal(store.get("chat-draft-quotes:permanent"), "newer");
});
