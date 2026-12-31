// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
import assert from "node:assert/strict";
import { beforeEach, test } from "node:test";

import {
  type Element,
  type Props,
  jsxRuntime,
  open,
  react,
  zustandCreate,
} from "./helpers/component-view.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const SETTINGS = new URL("../src/features/settings/", import.meta.url);
const SIGNED_OUT = "unsloth:auth-session-cleared";

type Row = {
  id: string;
  scope: string;
  project_id: string | null;
  profile: string;
  fact: string;
  key: string;
  revision: number;
  status: string;
};
let rows: Row[];
let account: string;
let profile: string;
let projects: Array<{ id: string; name: string; memoryMode?: string }>;
let listeners: Record<string, (event: Props) => void>;
let calls: Array<[string, ...unknown[]]>;
let contextRefreshes: number;
let scrolled: number;
let inFlight: Promise<void> | undefined;
let request: Props;
let summary: Props;
let Manager: (props: Props) => Element;

const row = (
  id: string,
  fact: string,
  projectId: string | null = null,
): Row => ({
  id,
  fact,
  project_id: projectId,
  scope: projectId ? "project" : "personal",
  profile: "default",
  key: id,
  revision: 1,
  status: "active",
});

async function reopen() {
  const view = open(Manager);
  await view.settle();
  await view.settle();
  const box = (label: string) =>
    view.find("Textarea", { "aria-label": label })[0];
  const added = () => view.find("Textarea", { id: "new-memory-fact" })[0];
  const input = async (element: Element, value: string) => {
    element.props.onChange({ target: { value } });
    await view.settle();
  };
  return {
    ...view,
    scope: () =>
      view.find("Select").find((e) => e.props.value !== profile)?.props.value,
    pickScope: async (value: string) => {
      const scope = view.find("Select").at(-1);
      assert.ok(scope);
      scope.props.onValueChange(value);
      await view.settle();
      await view.settle();
    },
    newText: () => added().props.value as string,
    typeNew: (value: string) => input(added(), value),
    editText: () => box("Edit memory fact")?.props.value as string | undefined,
    typeEdit: (value: string) => input(box("Edit memory fact"), value),
    summaryText: () => box("Memory summary").props.value as string,
    typeSummary: (value: string) => input(box("Memory summary"), value),
  };
}

function holdRequests() {
  let finish!: () => void;
  inFlight = new Promise((done) => {
    finish = done;
  });
  return finish;
}

beforeEach(() => {
  rows = [
    row("a", "fact a"),
    row("b", "fact b"),
    row("p", "project fact", "p1"),
  ];
  account = "acct";
  profile = "default";
  projects = [{ id: "p1", name: "One" }];
  listeners = {};
  calls = [];
  contextRefreshes = 0;
  scrolled = 0;
  inFlight = undefined;
  request = { scrollTarget: null, memoryScopeRequested: null };
  summary = { text: "summary", edited: false, updated_at: "0" };
  const immediate = (run: () => void) => {
    run();
    return 0;
  };
  Object.assign(globalThis, {
    window: {
      addEventListener: (type: string, listener: (event: Props) => void) => {
        listeners[type] = listener;
      },
      setTimeout: immediate,
      clearTimeout: () => {},
    },
    requestAnimationFrame: immediate,
    cancelAnimationFrame: () => {},
  });
  const names = new Proxy({}, { get: (_t, name) => name });
  const record =
    <T extends unknown[]>(name: string, run: (...args: T) => unknown) =>
    async (...args: T) => {
      calls.push([name, ...args]);
      await inFlight;
      return run(...args);
    };
  const dialog = Object.assign(
    (select: (state: Props) => unknown) => select(request),
    {
      getState: () => ({
        consumeScrollTarget: () => {
          scrolled++;
          request = { ...request, scrollTarget: null };
        },
        consumeMemoryScopeRequest: () => {
          request = { ...request, memoryScopeRequested: null };
        },
      }),
    },
  );
  let drafts: unknown;
  const known: Props = {
    react,
    zustand: { create: zustandCreate },
    "react/jsx-runtime": jsxRuntime,
    "@/lib/toast": { toast: { success: () => {} } },
    "@/features/auth": {
      AUTH_SESSION_CLEARED_EVENT: SIGNED_OUT,
      AUTH_SESSION_MARK_KEY: "mark",
    },
    "@/features/chat": {
      listStoredChatProjects: async () => projects,
      refreshContextUsage: async () => void contextRefreshes++,
      useChatRuntimeStore: (select: (state: Props) => unknown) =>
        select({ activeThreadId: null, incognito: false }),
    },
    "../stores/settings-dialog-store": { useSettingsDialogStore: dialog },
    "../api/memory-manager": {
      loadMemoryManager: async (query: URLSearchParams) => {
        const project = query.get("project_id");
        return {
          records: rows
            .filter(
              (r) =>
                r.profile === profile &&
                (!r.project_id || r.project_id === project),
            )
            .map((r) => ({ ...r })),
          profile,
          project_id: project,
          thread_id: null,
          account_id: account,
          can_write: true,
          binding_version: "0",
          profiles: [],
          conflicts: [],
          summary: { ...summary },
          status: {},
          maintenance: {},
          settings: { enabled: true, profile, context_bytes: 4096 },
        };
      },
      saveMemorySettings: record("settings", (patch: Props) => {
        profile = patch.profile ?? profile;
        return { enabled: true, profile, context_bytes: 4096 };
      }),
      saveMemoryRecord: record("save", (patch: Props) => {
        const found = rows.find((r) => r.id === patch.id);
        if (found)
          Object.assign(found, {
            fact: patch.fact,
            revision: found.revision + 1,
          });
        else
          rows.push({
            ...row(`n${rows.length}`, patch.fact, patch.project_id),
            profile,
          });
      }),
      deleteMemoryRecord: record("delete", ({ id }: Row) => {
        rows = rows.filter((r) => r.id !== id);
      }),
      clearMemoryScope: record(
        "clear",
        (scope: string, project: string | null) => {
          rows = rows.filter((r) =>
            scope === "all" ? r.profile !== profile : r.project_id !== project,
          );
          return 1;
        },
      ),
    },
  };
  const stubs: Props = new Proxy(known, {
    has: () => true,
    get: (_t, specifier: string) => {
      if (specifier !== "../stores/personalization-drafts-store")
        return known[specifier] ?? names;
      drafts ??= loadWithStubs(
        new URL("stores/personalization-drafts-store.ts", SETTINGS),
        stubs,
      );
      return drafts;
    },
  });
  Manager = loadWithStubs<Props>(
    new URL("components/memory-manager-section.tsx", SETTINGS),
    stubs,
  ).MemoryManagerSection;
});

test("opening memory from a project shows that project, so a fact is not saved for every chat", async () => {
  request = {
    scrollTarget: "chat-memory",
    memoryScopeRequested: { projectId: "p1" },
  };
  const view = await reopen();
  assert.equal(view.scope(), "p1");
  assert.deepEqual(request, { scrollTarget: null, memoryScopeRequested: null });
  assert.equal(scrolled, 1);
  await view.typeNew("uses pytest");
  await view.click("Add memory");
  const patch = calls.at(-1)?.[1] as Props;
  assert.ok(patch);
  assert.deepEqual(
    [patch.scope, patch.project_id, patch.fact],
    ["project", "p1", "uses pytest"],
  );
});

test("a request made while Settings is open moves the scope", async () => {
  const view = await reopen();
  assert.equal(view.scope(), "personal");
  request = { scrollTarget: null, memoryScopeRequested: { projectId: "p1" } };
  await view.settle();
  assert.equal(view.scope(), "p1");
});

test("unsaved text survives closing Settings, per scope, and reopens where it was typed", async () => {
  let view = await reopen();
  await view.typeNew("personal note");
  await view.pickScope("p1");
  assert.equal(view.newText(), "");
  await view.typeNew("project note");
  view.close();

  view = await reopen();
  assert.equal(view.scope(), "p1");
  assert.equal(view.newText(), "project note");
  await view.pickScope("personal");
  assert.equal(view.newText(), "personal note");
  assert.deepEqual(calls, [], "closing must not save");
  view.close();

  projects = [];
  view = await reopen();
  assert.equal(view.scope(), "personal", "a draft can outlive its project");
});

test("unsaved text never shows under another profile or account", async () => {
  let view = await reopen();
  await view.typeNew("work secret");
  profile = "home";
  view.close();
  view = await reopen();
  assert.equal(view.newText(), "");
  view.close();
  profile = "default";
  account = "other";
  view = await reopen();
  assert.equal(view.newText(), "");
  view.close();
  account = "acct";
  view = await reopen();
  assert.equal(view.newText(), "work secret");
  view.close();
  listeners[SIGNED_OUT]({});
  view = await reopen();
  assert.equal(view.newText(), "");
});

test("an unsaved edit survives a reload and closing Settings until Save or Cancel", async () => {
  let view = await reopen();
  await view.click("Edit", 0);
  await view.typeEdit("fact a changed");
  await view.click("Edit", 1);
  assert.equal(view.editText(), "fact b");
  view.close();

  view = await reopen();
  assert.equal(view.editText(), "fact a changed");
  await view.click("Cancel", 0);
  assert.equal(view.editText(), undefined);
  view.close();
  view = await reopen();
  assert.equal(view.editText(), undefined);

  await view.click("Edit", 0);
  await view.typeEdit("fact a again");
  await view.click("Save changes");
  assert.equal(rows[0].fact, "fact a again");
  assert.equal(view.editText(), undefined);
});

test("adding a memory while an edit is open saves the new fact, not the edit", async () => {
  const view = await reopen();
  await view.click("Edit", 0);
  await view.typeEdit("fact a changed");
  await view.typeNew("a new fact");
  await view.click("Add memory");
  assert.deepEqual(
    calls.map(([name]) => name),
    ["save"],
  );
  const patch = calls[0][1] as Props;
  assert.deepEqual([patch.id, patch.fact], [undefined, "a new fact"]);
  assert.equal(view.newText(), "");
  assert.equal(view.editText(), "fact a changed");
});

test("text typed while a save is in flight is kept", async () => {
  const view = await reopen();
  await view.typeNew("first");
  const finish = holdRequests();
  await view.click("Add memory");
  await view.typeNew("second");
  finish();
  await view.settle();
  assert.equal(rows.at(-1)?.fact, "first");
  assert.equal(view.newText(), "second");
});

test("deleting covers its drafts and leaves the others", async () => {
  const view = await reopen();
  await view.typeNew("still wanted");
  await view.click("Edit", 0);
  await view.typeEdit("fact a changed");
  await view.click("Delete", 0);
  await view.click("Delete memory");
  assert.equal(view.editText(), undefined);
  assert.equal(view.newText(), "still wanted");
});

test("clearing a project keeps the unsaved edit of a personal fact", async () => {
  const view = await reopen();
  await view.pickScope("p1");
  await view.typeNew("project note");
  await view.click("Edit", 0);
  await view.typeEdit("fact a changed");
  await view.click("Delete all in this scope");
  await view.click("Delete memories");
  assert.deepEqual(
    rows.map((r) => r.id),
    ["a", "b"],
  );
  assert.equal(view.newText(), "");
  assert.equal(view.editText(), "fact a changed");
});

test("clearing a profile drops its drafts in every scope and no other profile's", async () => {
  let view = await reopen();
  profile = "home";
  view.close();
  view = await reopen();
  await view.typeNew("home note");
  view.close();
  profile = "default";
  view = await reopen();
  await view.pickScope("p1");
  await view.typeNew("project note");
  await view.pickScope("personal");
  await view.click("Delete all for this profile (default)");
  await view.click("Delete memories");
  await view.pickScope("p1");
  assert.equal(view.newText(), "");
  view.close();
  profile = "home";
  view = await reopen();
  await view.pickScope("personal");
  assert.equal(view.newText(), "home note");
});

test("a typed summary survives a reload, and yields to one changed elsewhere", async () => {
  const view = await reopen();
  await view.typeSummary("my summary");
  await view.typeNew("a fact");
  await view.click("Add memory");
  assert.equal(view.summaryText(), "my summary");
  summary = { text: "from another window", edited: true, updated_at: "5" };
  await view.typeNew("another fact");
  await view.click("Add memory");
  assert.equal(view.summaryText(), "from another window");
});

test("a change refreshes the context usage, and a project with memory off says so", async () => {
  projects = [{ id: "p1", name: "One", memoryMode: "off" }];
  const view = await reopen();
  const hint = () =>
    view
      .find("p")
      .some((e) =>
        String(e.props.children).includes("Memory is off for this project"),
      );
  assert.equal(contextRefreshes, 0);
  assert.equal(hint(), false);
  await view.typeNew("a fact");
  await view.click("Add memory");
  assert.equal(contextRefreshes, 1);
  await view.pickScope("p1");
  assert.equal(hint(), true);
});
