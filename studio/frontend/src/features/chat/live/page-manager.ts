// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Decides when the pages in replies start and end, for all chat panes of this window together. A page
// can hang the browser it runs in, so they start one at a time, each with a mark that is saved before
// the page gets its code. A page that still has its mark when a chat opens waits for a click.

import type { SandboxHtmlTarget } from "@/components/assistant-ui/sandbox-html-open";
import type { LivePageChanges, LivePageRow } from "../api/live-pages-api";
import type { UnavailableReason } from "../artifacts/react-preview/compile-api";
import type { BuiltPage, NoPage, PageBlock } from "./build-page";
import type { FrameMessage, PageError } from "./frame-message";
import type { LivePageId, LivePagesStore } from "./live-pages-store";

/** Why a page isn't running, for the line where it would be. */
export type PageLine =
  | { line: "pressRun" | "stoppedBefore" | "noAnswer" | "cantStart" | "threeRunning" }
  | { line: "leftAddress"; address: string }
  | { line: "unavailable"; reason: UnavailableReason };

export type PageView = {
  state: "loading" | "running" | "stopped";
  line: PageLine | null;
  /** Every start gets a new one, so a late message from the last can't be taken for this one's. */
  frame: { id: number; network: boolean } | null;
  /** Set once the frame was given the page. */
  built: BuiltPage | null;
  height: number | null;
  /** The colour it paints behind everything. Null if the chat shows through. */
  ground: string | null;
  /** It ran before, so it was stopped and isn't only waiting for its first start. */
  ran: boolean;
  errors: readonly PageError[];
  /** What was blocked: servers that network access would open, and other websites, which it wouldn't. */
  hosts: readonly string[];
  sites: readonly string[];
};

export type PageRequest = {
  chatId: string;
  messageId: string;
  /** The hash of its code. Equal pages in one reply get a number behind it. */
  hash: string;
  block: PageBlock;
  /** The reply was written with pages on. In any other one a page waits for a click. */
  marked: boolean;
  /** The file that Python wrote it to. Such a page never gets network access. */
  python?: SandboxHtmlTarget;
  /** Where it stands in the reply. */
  place: Pick<Node, "compareDocumentPosition">;
};

/** What the page's place in the reply does with it. */
export interface ManagedPage {
  id: LivePageId;
  python?: SandboxHtmlTarget;
  view: () => PageView;
  subscribe: (listener: () => void) => () => void;
  setOnScreen: (onScreen: boolean) => void;
  run: () => void;
  /** The reader's Stop. */
  stop: () => void;
  startOver: () => void;
  /** The empty frame is there. `give` hands it the page. */
  frameLoaded: (frameId: number, give: (built: BuiltPage) => void) => void;
  hear: (frameId: number, message: FrameMessage) => void;
  /** Its chat was left, or its reply edited, written again or deleted. */
  remove: () => void;
}

export interface PageManagerDeps {
  store: LivePagesStore;
  build: (
    block: PageBlock,
    options: {
      data: Record<string, string>;
      network: boolean;
      signal: AbortSignal;
      python?: SandboxHtmlTarget;
    },
  ) => Promise<BuiltPage | NoPage>;
  network: { allowed: () => boolean; subscribe: (listener: () => void) => void };
  /** Whether the window can be seen. No limit counts while it can't. */
  window: { shown: () => boolean; subscribe: (listener: () => void) => void };
  /** Runs with the next screen refresh. */
  nextPaint: (run: () => void) => void;
  now: () => number;
  setTimeout: (run: () => void, ms: number) => number;
  clearTimeout: (timer: number) => void;
}

const PAGES_AT_ONCE = 3;
const TICK_MS = 1000;
const FRAME_LIMIT_MS = 5000;
const SILENCE_LIMIT_MS = 20_000;
/** How long a page has to run before its mark goes. */
const SETTLED_MS = 10_000;
/** A page that spoke this short ago isn't stuck. */
const HEALTHY_MS = 3000;
/** A tick this late means that the computer slept, or that all of Studio was stuck. */
const LATE_MS = 2000;
const GRACE_MS = 5000;
/** The reply itself may still be on its way to the server. */
const NOT_SAVED_WAITS_MS = [500, 1000, 2000, 4000];
/** With the quarter of a second a page takes itself, progress is saved within two. */
const SAVE_MS = 1500;
const SAVE_AGAIN_MS = 10_000;
/** A page can post more errors than its script would. */
const NOTES_KEPT = 100;

type Frame = {
  id: number;
  network: boolean;
  /** `empty` until it loaded, `starting` until the page has its code, `given` until it says "loaded". */
  step: "empty" | "starting" | "given" | "loaded";
  /** When that step began. This and the next two are on the clock of the visible window. */
  since: number;
  heard: number;
  deadline: number;
  marked: boolean;
  /** Its mark was cleared once. */
  settled: boolean;
  /** Neither the read nor the save brought its progress, so saving now would replace the good copy. */
  blind: boolean;
  ground: string | null;
  abort: AbortController;
  errors: readonly PageError[];
  hosts: readonly string[];
  sites: readonly string[];
};
type Page = PageRequest & {
  id: LivePageId;
  number: number;
  state: "reading" | "waiting" | "queued" | "active" | "stopped";
  line: PageLine | null;
  onScreen: boolean;
  offSince: number;
  /** The reader wants it to start, whatever its mark says. */
  clicked: boolean;
  startOver: boolean;
  frame: Frame | null;
  built: BuiltPage | null;
  height: number | null;
  ran: boolean;
  unsaved: Pick<LivePageChanges, "height" | "data">;
  saveTimer: number;
  view: PageView;
  painting: boolean;
  listeners: Set<() => void>;
};

const FOLLOWING = 4; // Node.DOCUMENT_POSITION_FOLLOWING
const NONE: readonly never[] = [];

/** A page nobody has decided about yet. */
export const newView = (height: number | null): PageView => ({
  state: "loading",
  line: null,
  frame: null,
  built: null,
  height,
  ground: null,
  ran: false,
  errors: NONE,
  hosts: NONE,
  sites: NONE,
});

const isTaken = ({ state }: Page) => state === "queued" || state === "active";
const hasCode = (frame: Frame | null) => frame?.step === "given" || frame?.step === "loaded";

export function createPageManager(deps: PageManagerDeps) {
  const { store, build, network, now, setTimeout, clearTimeout } = deps;
  const pages = new Set<Page>();
  const managed = new Set<ManagedPage>();
  let queue: Page[] = [];
  let frames = 0;
  /** The empty frame of the next page doesn't load. Another page may be blocking the browser. */
  let stuck = false;

  let elapsed = 0;
  let readAt = now();
  let shown = deps.window.shown();
  let ticking = 0;
  let tickDue = 0;
  /** Stands still while nobody can see the window. */
  const clock = (): number => {
    const time = now();
    if (shown) elapsed += time - readAt;
    readAt = time;
    return elapsed;
  };

  const viewOf = (page: Page): PageView => ({
    state: page.state === "stopped" ? "stopped" : page.frame?.step === "loaded" ? "running" : "loading",
    line: stuck && isTaken(page) && !hasCode(page.frame) ? { line: "cantStart" } : page.line,
    frame: page.frame && { id: page.frame.id, network: page.frame.network },
    built: page.built,
    height: page.height,
    ground: page.frame?.ground ?? null,
    ran: page.ran,
    errors: page.frame?.errors ?? NONE,
    hosts: page.frame?.hosts ?? NONE,
    sites: page.frame?.sites ?? NONE,
  });
  const publish = (page: Page): void => {
    page.view = viewOf(page);
    for (const listener of [...page.listeners]) listener();
  };
  /** A page can send thousands of messages, so what they change is drawn once per screen refresh. */
  const publishSoon = (page: Page): void => {
    if (page.painting) return;
    page.painting = true;
    deps.nextPaint(() => {
      page.painting = false;
      publish(page);
    });
  };
  const setStuck = (value: boolean): void => {
    if (stuck === value) return;
    stuck = value;
    for (const page of pages) if (isTaken(page)) publish(page);
  };

  /* ---- Saving ---- */

  const takeUnsaved = (page: Page): Page["unsaved"] => {
    clearTimeout(page.saveTimer);
    page.saveTimer = 0;
    const { unsaved } = page;
    page.unsaved = {};
    return unsaved;
  };
  const saveSoon = (page: Page, ms = SAVE_MS): void => {
    page.saveTimer ||= setTimeout(() => {
      const changes = takeUnsaved(page);
      void store.save(page.id, changes).then((answer) => {
        // What the server refuses it never takes. The last good copy stays there.
        if (typeof answer !== "string" || answer === "tooLarge" || !page.frame) return;
        // Something newer may have been sent meanwhile. The store has the newest.
        const { height, data } = store.row(page.id) ?? {};
        page.unsaved = { ...("height" in changes && { height }), ...("data" in changes && { data }), ...page.unsaved };
        saveSoon(page, SAVE_AGAIN_MS);
      });
    }, ms);
  };
  const setMark = (page: Page, frame: Frame, marked: boolean): void => {
    frame.marked = marked;
    void store.save(page.id, { startMark: marked }).then((answer) => {
      // The page's next sign of life, or the lack of one, then tries again.
      if (answer === "noAnswer") setTimeout(() => void (frame.marked = !marked), SAVE_AGAIN_MS);
    });
  };

  /* ---- Ending ---- */

  const mayBeStuck = (page: Page, frame: Frame): boolean => {
    // Not started yet, so it keeps the mark it had.
    if (frame.step === "empty") return Boolean(store.row(page.id)?.startMark);
    return hasCode(frame) && !(frame.step === "loaded" && clock() - frame.heard <= HEALTHY_MS);
  };
  /** Takes the page away and saves what is left. True if it has its mark now. */
  const end = (page: Page, { marked, closing }: { marked?: true; closing?: true } = {}): boolean => {
    queue = queue.filter((other) => other !== page);
    const { frame } = page;
    if (!frame) return false;
    const keepsMark = marked ?? mayBeStuck(page, frame);
    const changes = takeUnsaved(page);
    if (frame.step !== "empty" || marked) {
      void store.save(page.id, { ...changes, startMark: keepsMark }, closing);
    }
    // A window that closes takes its frames along, and it may come back as it was.
    if (closing) return keepsMark;
    frame.abort.abort();
    page.ran ||= hasCode(frame);
    page.frame = null;
    page.built = null;
    if (frame.step === "empty") setStuck(false);
    return keepsMark;
  };
  const stop = (page: Page, line: PageLine, marked?: true): void => {
    end(page, { marked });
    page.state = "stopped";
    page.line = line;
    publish(page);
    startNext();
  };
  /** The page waits for the screen again, or for a click if it kept its mark. */
  const putBack = (page: Page): void => {
    const marked = end(page);
    page.state = marked ? "stopped" : "waiting";
    page.line = marked ? { line: "stoppedBefore" } : null;
    page.clicked = false;
    publish(page);
  };

  /* ---- Starting, one page at a time ---- */

  function startNext(): void {
    if ([...pages].some(({ frame }) => frame && frame.step !== "loaded")) return;
    const page = queue.shift();
    if (!page) return;
    const time = clock();
    page.state = "active";
    page.frame = {
      id: ++frames,
      network: !page.python && network.allowed(),
      step: "empty",
      since: time,
      heard: time,
      deadline: time + FRAME_LIMIT_MS,
      marked: false,
      settled: false,
      blind: false,
      ground: null,
      abort: new AbortController(),
      errors: NONE,
      hosts: NONE,
      sites: NONE,
    };
    publish(page);
    tickSoon();
  }

  /** Saves its mark before anything else. The answer brings its progress. */
  const saveMark = async (page: Page, frame: Frame): Promise<LivePageRow | null> => {
    const changes = { startMark: true, ...(page.startOver && { data: null }) };
    for (const wait of [...NOT_SAVED_WAITS_MS, 0]) {
      const answer = await store.save(page.id, changes);
      if (typeof answer !== "string") return answer;
      if (answer !== "notSaved" || page.clicked || !wait || page.frame !== frame) return null;
      await new Promise<void>((resolve) => void setTimeout(resolve, wait));
      if (page.frame !== frame) return null;
    }
    return null;
  };

  const start = async (page: Page, frame: Frame, give: (built: BuiltPage) => void): Promise<void> => {
    frame.marked = true;
    let row: LivePageRow | null | undefined = await saveMark(page, frame);
    if (page.frame !== frame) return;
    if (!row && !page.clicked) {
      stop(page, { line: "pressRun" });
      return;
    }
    if (!row) {
      if (store.isRead(page.chatId)) row = store.row(page.id);
      else frame.blind = !page.startOver;
    }
    const data = (!frame.blind && row?.data) || {};
    page.startOver = false;
    const { signal } = frame.abort;
    const { block, python } = page;
    const built = await build(block, { data, network: frame.network, signal, python }).catch(
      (): NoPage => ({ reason: "failed" }),
    );
    if (page.frame !== frame) return;
    if ("reason" in built) {
      stop(page, { line: "unavailable", reason: built.reason });
      return;
    }
    frame.step = "given";
    frame.since = frame.heard = clock();
    frame.deadline = frame.heard + SILENCE_LIMIT_MS;
    page.built = built;
    give(built);
    publish(page);
  };

  /** The three are those that run, start or wait in the queue. False if this one needs a click first. */
  const makeRoom = (page: Page): boolean => {
    const taken = [...pages].filter((other) => other !== page && isTaken(other));
    if (taken.length < PAGES_AT_ONCE) return true;
    const active = taken.filter(({ frame }) => frame);
    const away = active.filter(({ onScreen }) => !onScreen).sort((a, b) => a.offSince - b.offSince)[0];
    if (away) {
      putBack(away);
      return true;
    }
    const first = active.sort((a, b) => (a.frame?.id ?? 0) - (b.frame?.id ?? 0))[0];
    if (!page.clicked || !first) return false;
    const marked = end(first);
    first.state = "stopped";
    first.line = { line: marked ? "stoppedBefore" : "threeRunning" };
    publish(first);
    return true;
  };

  /** Its turn may come, now that it is on screen. */
  const tryToStart = (page: Page): void => {
    if (page.state !== "waiting" || !page.onScreen) return;
    if (makeRoom(page)) {
      page.state = "queued";
      page.line = null;
      queue.push(page);
    } else {
      page.state = "stopped";
      page.line = { line: "threeRunning" };
    }
    publish(page);
    startNext();
  };

  const decide = (page: Page): void => {
    if (!pages.has(page)) return;
    const row = store.row(page.id);
    page.height = row?.height ?? null;
    page.state = "stopped";
    if (row?.startMark || store.isHeld(page.chatId)) page.line = { line: "stoppedBefore" };
    else if (!page.marked || store.isLocal(page.chatId) || !store.isRead(page.chatId)) page.line = { line: "pressRun" };
    else page.state = "waiting";
    publish(page);
    tryToStart(page);
  };

  /* ---- Watching ---- */

  const watch = (page: Page, frame: Frame, late: boolean): void => {
    const time = clock();
    if (late) frame.deadline = Math.max(frame.deadline, time + GRACE_MS);
    if (time < frame.deadline) return;
    if (frame.step === "empty") setStuck(true);
    else if (hasCode(frame) && !frame.settled) stop(page, { line: "noAnswer" });
    // It ran well before, so it may only be busy.
    else if (frame.settled && !frame.marked) setMark(page, frame, true);
  };
  function tickSoon(): void {
    if (ticking || !shown || ![...pages].some(({ frame }) => frame)) return;
    tickDue = now() + TICK_MS;
    ticking = setTimeout(() => {
      ticking = 0;
      const late = now() - tickDue > LATE_MS;
      for (const page of [...pages]) if (page.frame) watch(page, page.frame, late);
      tickSoon();
    }, TICK_MS);
  }

  const hear = (page: Page, frame: Frame, message: FrameMessage): void => {
    switch (message.event) {
      case "loaded":
      case "alive": {
        const time = clock();
        frame.heard = time;
        frame.deadline = time + SILENCE_LIMIT_MS;
        if (frame.step === "given") {
          // One that still waits for a file from the network doesn't hold up the others.
          if (message.event === "alive" && time - frame.since < SILENCE_LIMIT_MS) return;
          frame.step = "loaded";
          frame.since = time;
          publish(page);
          startNext();
        } else if (frame.marked && time - frame.since >= SETTLED_MS) {
          frame.settled = true;
          setMark(page, frame, false);
        }
        return;
      }
      case "height":
        if (message.height === page.height) return;
        page.height = message.height;
        page.unsaved.height = message.height;
        saveSoon(page);
        publishSoon(page);
        return;
      case "ground":
        if (message.color === frame.ground) return;
        frame.ground = message.color;
        publishSoon(page);
        return;
      case "storage":
        if (frame.blind) return;
        page.unsaved.data = message.data;
        saveSoon(page);
        return;
      case "navigated":
        stop(page, { line: "leftAddress", address: message.address }, true);
        return;
      case "error": {
        const { error } = message;
        const same = (known: PageError) =>
          known.text === error.text && known.line === error.line && known.column === error.column;
        if (frame.errors.length >= NOTES_KEPT || frame.errors.some(same)) return;
        frame.errors = [...frame.errors, error];
        publishSoon(page);
        return;
      }
      case "blocked": {
        const list = message.site ? "sites" : "hosts";
        if (frame[list].length >= NOTES_KEPT || frame[list].includes(message.host)) return;
        frame[list] = [...frame[list], message.host];
        publishSoon(page);
        return;
      }
      default:
    }
  };

  deps.window.subscribe(() => {
    clock();
    shown = deps.window.shown();
    clearTimeout(ticking);
    ticking = 0;
    tickSoon();
  });
  network.subscribe(() => {
    for (const page of [...pages]) {
      if (!page.frame || page.python || page.frame.network === network.allowed()) continue;
      putBack(page);
      tryToStart(page);
    }
    startNext();
  });

  return {
    /** A page appears in a finished reply. */
    add(request: PageRequest): ManagedPage {
      const { chatId, messageId, hash, place } = request;
      const twins = [...pages].filter(
        (other) => other.chatId === chatId && other.messageId === messageId && other.hash === hash,
      );
      const before = twins.filter((twin) => !(place.compareDocumentPosition(twin.place as Node) & FOLLOWING));
      let number = before.length + 1;
      while (twins.some((twin) => twin.number === number)) number += 1;
      const page: Page = {
        ...request,
        number,
        id: { chatId, messageId, pageKey: number > 1 ? `${hash}-${number}` : hash },
        state: "reading",
        line: null,
        onScreen: false,
        offSince: clock(),
        clicked: false,
        startOver: false,
        frame: null,
        built: null,
        height: null,
        ran: false,
        unsaved: {},
        saveTimer: 0,
        view: newView(null),
        painting: false,
        listeners: new Set(),
      };
      page.height = store.row(page.id)?.height ?? null;
      page.view = viewOf(page);
      pages.add(page);
      if (store.isRead(chatId)) decide(page);
      else void store.read(chatId).then(() => decide(page));

      const run = (): void => {
        if (page.state !== "stopped") return;
        page.state = "waiting";
        page.clicked = true;
        // Its button is on screen, even if the observer hasn't said so yet.
        page.onScreen = true;
        tryToStart(page);
      };
      const handle: ManagedPage = {
        id: page.id,
        python: page.python,
        view: () => page.view,
        subscribe(listener) {
          page.listeners.add(listener);
          return () => void page.listeners.delete(listener);
        },
        setOnScreen(onScreen) {
          if (page.onScreen === onScreen) return;
          page.onScreen = onScreen;
          if (onScreen) {
            tryToStart(page);
            return;
          }
          page.offSince = clock();
          if (page.state !== "queued") return;
          queue = queue.filter((other) => other !== page);
          page.state = "waiting";
          publish(page);
        },
        run,
        stop() {
          stop(page, { line: "pressRun" }, true);
        },
        startOver() {
          page.unsaved.data = null;
          end(page);
          page.startOver = true;
          page.state = "stopped";
          run();
        },
        frameLoaded(frameId, give) {
          const { frame } = page;
          if (frame?.id !== frameId || frame.step !== "empty") return;
          frame.step = "starting";
          setStuck(false);
          void start(page, frame, give);
        },
        hear(frameId, message) {
          const { frame } = page;
          if (frame?.id === frameId) hear(page, frame, message);
        },
        remove() {
          end(page);
          pages.delete(page);
          managed.delete(handle);
          startNext();
        },
      };
      managed.add(handle);
      return handle;
    },

    /** By its key, or by the file Python wrote it to. */
    find(messageId: string, page: { key: string } | { file: string }): ManagedPage | undefined {
      return [...managed].find(
        ({ id, python }) =>
          id.messageId === messageId && ("key" in page ? id.pageKey === page.key : python?.file === page.file),
      );
    },

    /** The window closes or loads again. */
    close(): void {
      for (const page of pages) if (page.frame) end(page, { closing: true });
      store.flush();
    },
  };
}

export type PageManager = ReturnType<typeof createPageManager>;
