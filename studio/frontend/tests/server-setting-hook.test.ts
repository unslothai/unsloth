// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  type StubElement,
  loadWithStubs,
  stubJsxRuntime,
} from "./helpers/module-stubs.ts";

const SETTINGS = new URL("../src/features/settings/", import.meta.url);

type Slot = { value?: unknown; deps?: unknown[]; cleanup?: () => void };
type Load = <T>(file: string, stubs?: Record<string, unknown>) => T;

const flush = () => new Promise((resolve) => setImmediate(resolve));

function deferred<T>() {
  let resolve!: (value: T) => void;
  let reject!: (cause: unknown) => void;
  const promise = new Promise<T>((done, fail) => {
    resolve = done;
    reject = fail;
  });
  return { promise, resolve, reject };
}

/** Runs one component or hook with React's dependency rules, so a changed dependency re-runs its effect. */
function mount<P, R>(build: (load: Load) => (props: P) => R, initial: P) {
  const slots: Slot[] = [];
  let effects: (() => void)[] = [];
  let cursor = 0;
  let props = initial;
  const slot = (create: () => unknown): Slot =>
    (slots[cursor++] ??= { value: create() });
  const react = {
    useState(start: unknown) {
      const state = slot(() => start);
      return [
        state.value,
        (next: unknown) => {
          state.value = typeof next === "function" ? next(state.value) : next;
        },
      ];
    },
    useRef: (start: unknown) => slot(() => ({ current: start })).value,
    useId: () => slot(() => `id${cursor}`).value,
    useEffectEvent(handler: (...args: unknown[]) => unknown) {
      const event = slot(() => {
        const latest = { handler };
        const call = (...args: unknown[]) => latest.handler(...args);
        return { latest, call };
      }).value as {
        latest: { handler: typeof handler };
        call: typeof handler;
      };
      event.latest.handler = handler;
      return event.call;
    },
    useEffect(run: () => (() => void) | undefined, deps: unknown[]) {
      const effect = slot(() => undefined);
      if (effect.deps?.every((dep, i) => Object.is(dep, deps[i]))) return;
      effect.deps = deps;
      effects.push(() => {
        effect.cleanup?.();
        effect.cleanup = run();
      });
    },
  };
  const component = build((file, stubs = {}) =>
    loadWithStubs(
      new URL(file, SETTINGS),
      { react, "react/jsx-runtime": stubJsxRuntime(), ...stubs },
      { relativePassthrough: true },
    ),
  );
  const render = () => {
    cursor = 0;
    const result = component(props);
    const pending = effects;
    effects = [];
    for (const effect of pending) effect();
    return result;
  };
  render();
  return {
    render,
    async update(next: P) {
      props = next;
      render();
      await flush();
      return render();
    },
    unmount() {
      for (const { cleanup } of slots) cleanup?.();
    },
  };
}

function elements(node: unknown): StubElement[] {
  if (Array.isArray(node)) return node.flatMap(elements);
  if (!node || typeof node !== "object" || !("props" in node)) return [];
  const element = node as StubElement;
  return [element, ...Object.values(element.props).flatMap(elements)];
}

function field(tree: unknown) {
  const input = elements(tree).find((element) => element.type === "Input");
  assert.ok(input);
  return input.props as {
    value: string;
    onChange: (event: { target: { value: string } }) => void;
  };
}

function button(tree: unknown) {
  const save = elements(tree).find((element) => element.type === "Button");
  assert.ok(save);
  return save.props as { onClick: () => void };
}

const ui = {
  "@/components/ui/button": { Button: "Button" },
  "@/components/ui/input": { Input: "Input" },
  "@/components/ui/switch": { Switch: "Switch" },
  "@/lib/utils": { cn: () => "" },
  "./settings-row": { SettingsRow: "SettingsRow" },
  "./settings-section": { SettingsSection: "SettingsSection" },
};

/** `useT` returns a new function for each language, as the real one does. */
function language() {
  let translate = (key: string) => key;
  return {
    stub: { useT: () => translate },
    change() {
      translate = (key: string) => key;
    },
  };
}

test("turning on Keep resident keeps the typed media idle seconds", async () => {
  const stored = { mediaAutoUnloadIdleSeconds: 120, mediaIdleUnloadActive: true };
  const writes: unknown[] = [];
  const view = mount<{ residencyKey: boolean }, unknown>(
    (load) => {
      const section = load<{
        MediaIdleUnloadSetting: (props: object) => StubElement;
        MediaIdleUnloadRow: (props: object) => unknown;
      }>("components/model-auto-switch-section.tsx", {
        ...ui,
        "@/i18n": language().stub,
        "../api/openai-auto-switch": {
          loadOpenAIAutoSwitchSettings: async () => ({ ...stored }),
          updateOpenAIAutoSwitchSettings: async (update: object) => {
            writes.push(update);
            return Object.assign(stored, update);
          },
        },
      });
      return (props) =>
        section.MediaIdleUnloadRow(section.MediaIdleUnloadSetting(props).props);
    },
    { residencyKey: false },
  );
  await flush();
  field(view.render()).onChange({ target: { value: "600" } });

  stored.mediaIdleUnloadActive = false;
  const tree = await view.update({ residencyKey: true });
  assert.equal(field(tree).value, "600");
  const paused = "settings.general.modelAutoSwitch.mediaIdlePaused";
  assert.ok(
    elements(tree).some(({ props }) => props.children === paused),
    "the rest of the row still follows the new residency",
  );

  button(tree).onClick();
  await flush();
  assert.deepEqual(writes, [{ mediaAutoUnloadIdleSeconds: 600 }]);
});

test("a language change keeps the typed Hugging Face endpoint", async () => {
  const locale = language();
  const view = mount<object, unknown>(
    (load) =>
      load<{ HubSettingsSection: (props: object) => unknown }>(
        "components/hub-settings-section.tsx",
        {
          ...ui,
          "@/components/segmented-control": { SegmentedPill: "SegmentedPill" },
          "@/features/auth": { useIsAccountOwner: () => true },
          "@/i18n": locale.stub,
          "@/lib/hf-endpoint": { DEFAULT_HF_ENDPOINT: "https://huggingface.co" },
          "../api/hub-settings": {
            InvalidHubEndpointError: class extends Error {},
            loadHubSettings: async () => ({
              hfEndpoint: "",
              datasetsServerFollowsEndpoint: false,
              source: "huggingface",
              activeSource: "huggingface",
            }),
          },
          "../stores/settings-dialog-store": {
            useSettingsDialogStore: (select: (state: object) => unknown) =>
              select({ scrollTarget: null }),
          },
        },
      ).HubSettingsSection,
    {},
  );
  await flush();
  const typed = "https://hf-mirror.example";
  field(view.render()).onChange({ target: { value: typed } });

  locale.change();
  assert.equal(field(await view.update({})).value, typed);
});

const mountFirstToken = (stored: { minutes: number }) =>
  mount<object, unknown>(
    (load) =>
      load<{ FirstTokenTimeoutRow: () => unknown }>(
        "components/first-token-timeout-row.tsx",
        {
          ...ui,
          "@/i18n": language().stub,
          "@/components/ui/select": {
            Select: "Select",
            SelectContent: "SelectContent",
            SelectItem: "SelectItem",
            SelectTrigger: "SelectTrigger",
            SelectValue: "SelectValue",
          },
          "../api/first-token-timeout": {
            firstTokenTimeoutSettings: async (_text: string, minutes?: number) => {
              if (minutes !== undefined) stored.minutes = minutes;
              return { ...stored };
            },
          },
        },
      ).FirstTokenTimeoutRow,
    {},
  );

test("saving first-token minutes keeps the chosen mode and the custom number", async () => {
  const stored = { minutes: 30, default_minutes: 20, max_minutes: 10080 };
  const view = mountFirstToken(stored);
  const pick = (mode: string) => {
    const select = elements(view.render()).find(({ type }) => type === "Select");
    assert.ok(select);
    (select.props.onValueChange as (value: string) => void)(mode);
  };
  await flush();
  pick("unlimited");
  button(view.render()).onClick();
  await flush();
  assert.equal(stored.minutes, 0);
  pick("custom");
  assert.equal(field(view.render()).value, "30");
});

test("custom first-token minutes equal to the default stay Custom after a save", async () => {
  const stored = { minutes: 30, default_minutes: 20, max_minutes: 10080 };
  const view = mountFirstToken(stored);
  await flush();
  field(view.render()).onChange({ target: { value: "20" } });
  button(view.render()).onClick();
  await flush();
  assert.equal(stored.minutes, 20);
  assert.equal(field(view.render()).value, "20");
});

type Options = {
  enabled?: boolean;
  reloadKey?: unknown;
  load: () => Promise<string | null>;
  loadError?: string | ((cause: unknown) => string);
  saveError?: string | ((cause: unknown) => string);
};
type Setting = {
  settings: string | null;
  error: string | null;
  saving: boolean;
  save: (request: () => Promise<string>) => Promise<string | undefined>;
};

const mountHook = (options: Options) =>
  mount<Options, Setting>(
    (load) => {
      const { useServerSetting } = load<{
        useServerSetting: (options: Options) => Setting;
      }>("hooks/use-server-setting.ts");
      return (props) =>
        useServerSetting({
          loadError: "load failed",
          saveError: "save failed",
          ...props,
        });
    },
    options,
  );

test("a failed save during the first read keeps its error and the value that arrives", async () => {
  const read = deferred<string>();
  const view = mountHook({ load: () => read.promise });
  const saved = await view.render().save(() => Promise.reject(new Error("too big")));
  assert.equal(saved, undefined);
  read.resolve("stored");
  await flush();
  const { settings, error, saving } = view.render();
  assert.deepEqual({ settings, error, saving }, {
    settings: "stored",
    error: "too big",
    saving: false,
  });
});

test("a read that a successful save overtook is dropped", async () => {
  for (const settle of ["resolve", "reject"] as const) {
    const read = deferred<string>();
    const view = mountHook({ load: () => read.promise });
    assert.equal(await view.render().save(async () => "new"), "new");
    if (settle === "resolve") read.resolve("old");
    else read.reject(new Error("late"));
    await flush();
    const { settings, error } = view.render();
    assert.deepEqual({ settings, error }, { settings: "new", error: null });
  }
});

test("a setting is read once until it is enabled or its reload key changes", async () => {
  let reads = 0;
  const load = async () => `read ${++reads}`;
  const view = mountHook({ enabled: false, load });
  await flush();
  assert.equal(reads, 0);
  assert.equal((await view.update({ load })).settings, "read 1");
  await view.update({ load: () => load(), loadError: "another language" });
  assert.equal(reads, 1);
  assert.equal((await view.update({ load, reloadKey: 1 })).settings, "read 2");
});

test("a later successful read clears an earlier read error", async () => {
  const fail = () => Promise.reject(new Error("offline"));
  const view = mountHook({ load: fail });
  await flush();
  assert.equal(view.render().error, "offline");
  const next = await view.update({ load: async () => "stored", reloadKey: 1 });
  assert.deepEqual([next.settings, next.error], ["stored", null]);
});

test("error text is the server's message, the fallback, or the caller's own choice", async () => {
  const cases = [
    [new Error("from the server"), "fallback", "from the server"],
    ["no message", "fallback", "fallback"],
    [new Error("from the server"), () => "own text", "own text"],
  ] as const;
  for (const [cause, text, shown] of cases) {
    const view = mountHook({
      load: () => Promise.reject(cause),
      loadError: text,
      saveError: text,
    });
    await flush();
    assert.equal(view.render().error, shown);
    await view.render().save(() => Promise.reject(cause));
    assert.equal(view.render().error, shown);
  }
});

test("a reply after unmount changes nothing", async () => {
  const read = deferred<string>();
  const view = mountHook({ load: () => read.promise });
  view.unmount();
  read.resolve("late");
  await flush();
  assert.equal(view.render().settings, null);
});
