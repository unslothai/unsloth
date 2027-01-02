// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test, { afterEach } from "node:test";
import { createContainer } from "./helpers/small-dom.ts";
import * as react from "react";
import * as jsxRuntime from "react/jsx-runtime";
import { createRoot } from "react-dom/client";
import { create } from "zustand";
import { shallow } from "zustand/shallow";
import { loadWithStubs } from "./helpers/module-stubs.ts";

type Props = Record<string, unknown>;
const timers = new Set<() => void>();
Object.assign(globalThis.window, {
  setInterval: (tick: () => void) => (timers.add(tick), tick),
  clearInterval: (tick: () => void) => timers.delete(tick),
  setTimeout,
  clearTimeout,
});

// Unmounts after failed assertions too, so no page's timers are left for a later test to tick.
const opened: { unmount: () => void }[] = [];
afterEach(() => react.act(async () => {
  for (const root of opened.splice(0)) root.unmount();
}));

const COUNT = 40;
const paths = Array.from({ length: COUNT }, (_, i) => `f${i}.py`);

const standIns = (own: object) =>
  new Proxy(own, {
    get: (target, name: string) =>
      name in target
        ? target[name as keyof typeof target]
        : /^[A-Z]/.test(name)
          ? ({ children }: { children?: react.ReactNode }) => children ?? null
          : () => undefined,
  });

function studio(filesApi: object = {}) {
  const asked: string[] = [];
  const drawn: string[] = [];
  const boxes = new Map<string, Props>();
  const inputs = new Map<string, Props>();
  const near = new Map<string, (near: boolean) => void>();
  const failing = new Set<string>();
  let replying: string[] = [];
  const stamps: Record<string, string> = Object.fromEntries(paths.map((path) => [path, "same"]));
  const project = create<{ projectId: string | null; turns: number }>(() => ({ projectId: "p", turns: 0 }));
  const input = (props: Props) => (inputs.set("input", props), null);
  const button = (props: Props) => (inputs.set(String(props["data-project-row"]), props), props.children as react.ReactNode);
  const make = (jsx: typeof jsxRuntime.jsx) => (type: unknown, props: Props, key?: string) =>
    jsx((type === "input" ? input : type === "button" ? button : type) as react.ElementType, props, key);
  const t = (key: string) => key;
  const own: Record<string, object> = {
      react,
      "react/jsx-runtime": { jsx: make(jsxRuntime.jsx), jsxs: make(jsxRuntime.jsxs), Fragment: react.Fragment },
      zustand: { create },
      "zustand/shallow": { shallow },
      "@/i18n": { useT: () => t, useLocale: () => "en" },
      "@/components/segmented-control": {
        SegmentedControl: (props: Props) => (inputs.set("view", props), null),
      },
      "@/components/ui/checkbox": {
        Checkbox: (props: Props) => (boxes.set(String(props["data-tick"]), props), null),
      },
      "@/components/diff-view": { DiffView: () => null },
      "@/hooks/watch-near": {
        watchNear: () => (_: unknown, report: (near: boolean) => void) => {
          near.set(`f${near.size}.py`, report);
          report(true);
          return () => undefined;
        },
      },
      "@/lib/visible-interval": {
        visibleInterval: (tick: () => void) => (timers.add(tick), () => timers.delete(tick)),
      },
      "@/lib/utils": { cn: () => "" },
      "@/features/hub": { formatBytes: String },
      "../api/chat-api": {
        getProjectChanges: async () => {
          asked.push("changes");
          return { repo: true, branch: "main", truncated: false, changes: paths.map((path) => ({ path, status: "modified", added: 1, removed: 0 })) };
        },
        listProjectFiles: async (_: string, path: string) => {
          asked.push(`list:${path}`);
          const entries = path ? [] : [{ name: "dir", kind: "dir", hidden: false }, ...paths.map((name) => ({ name, kind: "file", size: 1, hidden: false }))];
          return { root: "/repo", chosen: true, path, entries, truncated: false };
        },
        searchProjectFiles: async () => ({ results: paths.map((path) => ({ path })), truncated: false }),
        ...filesApi,
      },
      "../api/project-git-api": {
        getGitState: async () => {
          asked.push("git");
          return { state: { branch: "main", head: "a", large: [], secret: [], leftOut: 0, hidden: 0, changed: COUNT, replying, stamps: { ...stamps } }, refused: null };
        },
      },
      "../hooks/use-chat-projects": { useChatProjects: () => PROJECTS },
      "../stores/chat-edits-store": {
        useChatEdits: () => NONE,
        useEditsStore: (pick: (state: object) => unknown) => pick({ latest: NONE }),
      },
      "../stores/chat-runtime-store": {
        useChatRuntimeStore: (pick: (state: object) => unknown) => pick({ activeThreadId: "own", runningByThreadId: {} }),
      },
      "../stores/diff-prefs-store": { useDiffPrefsStore: Object.assign(() => PREFS, { setState() {} }) },
      "../stores/files-project-store": {
        useFilesProject: project,
        rereadProject: () => project.setState((state) => ({ turns: state.turns + 1 })),
      },
      "../utils/moved-files-toast": {},
      "./chat-file-icon": { CHAT_FILE_ICON_BUTTON: "", ChatFileIcon: ({ file }: { file: { id: string } }) => (drawn.push(file.id), null) },
      "./chat-files-menu": {
        useFilesProjectId: () => "p",
        useFilesProjectTurns: () => project((state) => state.turns),
        readProjectDiff: async (_: string, path: string) => {
          asked.push(`diff:${path}`);
          if (failing.has(path)) throw new Error("busy");
          return { diff: "", binary: false, truncated: false };
        },
      },
      "./folder-chooser": {},
      "./edits": {},
      "./git-dock": { GitDock: () => null },
      "./git-history": {},
  };
  const stubs = new Proxy(own, {
    has: (known, name: string) => name in known || !name.startsWith("."),
    get: (known, name: string) => standIns(known[name] ?? {}),
  });
  const load = <T>(name: string) =>
    loadWithStubs<T>(new URL(`../src/features/chat/components/${name}.tsx`, import.meta.url), stubs, { relativePassthrough: true });
  const container = createContainer();
  const root = createRoot(container as never);
  opened.push(root);
  const settle = async (change: () => void = () => {}) => {
    for (const run of [change, () => {}, () => {}])
      await react.act(async () => {
        run();
        await new Promise((resolve) => setTimeout(resolve, 5));
      });
  };
  return {
    container, asked, drawn, boxes, inputs, near, failing, stamps, load, settle,
    show: (page: react.ReactNode) => settle(() => root.render(page)),
    reread: () => settle(() => project.setState((state) => ({ turns: state.turns + 1 }))),
    poll: () => settle(() => {
        for (const tick of [...timers]) tick();
      }),
    setReplying: (ids: string[]) => {
      replying = ids;
    },
    clear: () => {
      asked.length = 0;
      drawn.length = 0;
    },
  };
}
const PROJECTS = { projects: [{ id: "p", name: "Repo", workingFolder: "/repo" }] };
const PREFS = { fileList: false };
const NONE: never[] = [];
type Panel = { EditsPanel: react.FC };

test("a tick draws only its own row, and an answer that says the same draws none", async () => {
  const page = studio();
  const { EditsPanel } = page.load<Panel>("edits-panel");
  await page.show(react.createElement(EditsPanel));
  assert.equal(new Set(page.drawn).size, COUNT);
  page.clear();
  await page.settle(() => (page.boxes.get("f3.py")?.onCheckedChange as (on: boolean) => void)(false));
  assert.deepEqual([...new Set(page.drawn)], ["f3.py"]);
  assert.equal(page.boxes.get("f3.py")?.checked, false);
  await page.settle(() => (page.boxes.get("f4.py")?.onCheckedChange as (on: boolean) => void)(false));
  assert.deepEqual(["f3.py", "f4.py", "f5.py"].map((path) => page.boxes.get(path)?.checked), [false, false, true]);
  page.clear();
  await page.reread();
  assert.ok(page.asked.includes("changes"));
  assert.deepEqual(page.drawn, []);
});

test("a diff far away is asked for again only if its file changed, one in view always and at once", async () => {
  const page = studio();
  const { EditsPanel } = page.load<Panel>("edits-panel");
  const diffs = () => page.asked.filter((what) => what.startsWith("diff")).sort();
  await page.show(react.createElement(EditsPanel));
  assert.equal(diffs().length, COUNT);
  await page.settle(() => {
    for (const path of paths.slice(1)) page.near.get(path)?.(false);
  });
  await page.reread();
  page.clear();
  await page.reread();
  assert.deepEqual(diffs(), ["diff:f0.py"]);
  page.clear();
  page.stamps["f5.py"] = "changed";
  await page.reread();
  assert.deepEqual(diffs(), ["diff:f0.py", "diff:f5.py"]);
  assert.ok(page.asked.indexOf("diff:f0.py") < page.asked.indexOf("diff:f5.py"));
  page.clear();
  await page.settle(() => page.near.get("f7.py")?.(true));
  assert.deepEqual(diffs(), []);
  await page.reread();
  assert.deepEqual(diffs(), ["diff:f0.py", "diff:f7.py"]);
  page.clear();
  delete page.stamps["f9.py"];
  await page.reread();
  assert.ok(diffs().includes("diff:f9.py"), "without a stamp it is asked for as before");
  page.stamps["f5.py"] = "changed again";
  page.failing.add("f5.py");
  await page.reread();
  page.failing.clear();
  page.clear();
  await page.reread();
  assert.ok(diffs().includes("diff:f5.py"), "one that could not be read is asked for again");
  page.clear();
  await page.reread();
  assert.ok(!diffs().includes("diff:f5.py"));
});

test("two views of one repository share each question, and the end of a reply elsewhere is seen", async () => {
  const page = studio();
  const { useGitState } = page.load<{ useGitState: (id: string, refresh: string) => { state: Props | null } }>("git-common");
  const seen: unknown[] = [];
  const View = ({ refresh, at }: { refresh: string; at: number }) => {
    seen[at] = useGitState("p", refresh).state?.replying;
    return null;
  };
  const views = (refresh: string) =>
    react.createElement(react.Fragment, null, ...[0, 1].map((at) => react.createElement(View, { key: at, refresh, at })));
  page.setReplying(["other"]);
  await page.show(views("0"));
  assert.deepEqual(page.asked, ["git"]);
  await page.show(views("1"));
  await page.poll();
  assert.deepEqual(page.asked, ["git", "git", "git"]);
  page.setReplying([]);
  await page.poll();
  assert.deepEqual(seen, [[], []]);
  page.clear();
  await page.poll();
  assert.deepEqual(page.asked, []);
});

test("a key in the search field and an opened folder draw no other row of the project files", async () => {
  const page = studio();
  const { ProjectFilesPanel } = page.load<{ ProjectFilesPanel: react.FC<Props> }>("project-files-panel");
  await page.show(react.createElement(ProjectFilesPanel, { projectId: "p", onOpenFile: () => undefined }));
  assert.equal(new Set(page.drawn).size, COUNT);
  page.clear();
  const type = (value: string) => page.settle(() => (page.inputs.get("input")?.onChange as (event: object) => void)({ target: { value } }));
  await type(" ");
  await page.settle(() => (page.inputs.get("dir")?.onClick as () => void)());
  assert.equal(page.inputs.get("dir")?.["aria-expanded"], true);
  assert.ok(page.asked.includes("list:dir"));
  assert.deepEqual(page.drawn, []);
});

test("Changes searches Git rows and opens their diffs even while a folder search is pending", async () => {
  const changes = [
    { path: "docs/README.md", status: "modified" },
    { path: "guide.md", status: "deleted" },
  ];
  type SearchResult = { results: { path: string }[]; truncated: boolean };
  let finishSearch!: (result: SearchResult) => void;
  const folder = new Promise<SearchResult>((resolve) => {
    finishSearch = resolve;
  });
  const page = studio({
    getProjectChanges: async () => ({ repo: true, changes, truncated: true }),
    searchProjectFiles: () => folder,
  });
  const { ProjectFilesPanel } = page.load<{ ProjectFilesPanel: react.FC<Props> }>("project-files-panel");
  const opened: string[] = [];
  await page.show(react.createElement(ProjectFilesPanel, {
    projectId: "p",
    onOpenFile: (path: string) => opened.push(path),
    onOpenChange: (path: string, status: string) => opened.push(`${status}:${path}`),
  }));
  const type = (value: string) => page.settle(() => (page.inputs.get("input")?.onChange as (event: object) => void)({ target: { value } }));
  const view = (value: string) => page.settle(() => (page.inputs.get("view")?.onValueChange as (value: string) => void)(value));
  const list = page.container.lastChild!.lastChild!;
  const enter = (first: string) => {
    Object.assign(list, { querySelectorAll: () => [{ click: page.inputs.get(first)?.onClick }] });
    (page.inputs.get("input")?.onKeyDown as (event: object) => void)({ key: "Enter", nativeEvent: {} });
  };

  await type("README");
  await react.act(() => new Promise<void>((resolve) => setTimeout(resolve, 250)));
  await view("changes");
  assert.match(list.textContent, /modified.*README/);
  assert.doesNotMatch(list.textContent, /guide/);
  enter("docs/README.md");
  assert.deepEqual(opened, ["modified:docs/README.md"]);

  await page.settle(() => finishSearch({ results: [{ path: "README.md" }, changes[0]], truncated: false }));
  assert.match(list.textContent, /modified.*README/);
  await type("guide");
  assert.match(list.textContent, /deleted.*guide/);
  (page.inputs.get("guide.md")?.onClick as () => void)();
  assert.equal(opened.at(-1), "deleted:guide.md");
  await type("missing");
  assert.match(list.textContent, /noMatch.*firstChanges/);

  await type("README");
  await view("all");
  assert.match(list.textContent, /searching/);
  await react.act(() => new Promise<void>((resolve) => setTimeout(resolve, 250)));
  assert.match(list.textContent, /README.*README/);
  enter("README.md");
  assert.equal(opened.at(-1), "README.md");
});
