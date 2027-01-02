// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  type StubElement,
  loadWithStubs,
  stubJsxRuntime,
} from "./helpers/module-stubs.ts";

const tabUrl = new URL(
  "../src/features/settings/tabs/general-tab.tsx",
  import.meta.url,
);

// The tab only reads the key list for its reset; the rows are a stubbed component.
const notificationPrefStub = { NOTIFICATION_PREF_KEYS: [] };

type EffectSlot = {
  cleanup?: () => void;
  deps?: unknown[];
  next?: () => undefined | (() => void);
};

function sameDeps(left: unknown[] | undefined, right: unknown[] | undefined) {
  return (
    left !== undefined &&
    right !== undefined &&
    left.length === right.length &&
    left.every((value, index) => Object.is(value, right[index]))
  );
}

function nodes(node: unknown): StubElement[] {
  if (Array.isArray(node)) {
    return node.flatMap(nodes);
  }
  if (!node || typeof node !== "object" || !("props" in node)) {
    return [];
  }
  const element = node as StubElement;
  return [element, ...nodes(element.props.children)];
}

function generalTab(
  initialToken: string,
  failures = 0,
  restoreId: string | null = "backup",
) {
  const resetEvents: string[] = [];
  const reset = { switched: false, held: undefined as Promise<void> | undefined };
  const states: unknown[] = [];
  const refs: Array<{ current: unknown }> = [];
  const effects: EffectSlot[] = [];
  const writes: string[] = [];
  let stateCursor = 0;
  let refCursor = 0;
  let effectCursor = 0;
  const translate = (key: string) => key;
  const runtime = {
    hfToken: initialToken,
    setHfToken(token: string) {
      writes.push(token);
      runtime.hfToken = token;
      credential.isPersisting = true;
      credential.persistenceError = null;
    },
  };
  const credential: {
    isPersisting: boolean;
    persistenceError: string | null;
  } = { isPersisting: false, persistenceError: null };
  const componentStub = new Proxy(
    {},
    { get: (_target, property) => String(property) },
  );
  const noop = () => undefined;
  const never = () => new Promise<never>(() => undefined);
  const api = loadWithStubs<{ GeneralTab: () => StubElement }>(tabUrl, {
    "react/jsx-runtime": stubJsxRuntime(),
    react: {
      useState(initial: unknown) {
        const index = stateCursor++;
        if (!(index in states)) {
          states[index] = initial;
        }
        return [
          states[index],
          (value: unknown) => {
            states[index] =
              typeof value === "function"
                ? (value as (current: unknown) => unknown)(states[index])
                : value;
          },
        ];
      },
      useRef(initial: unknown) {
        const index = refCursor++;
        refs[index] ??= { current: initial };
        return refs[index];
      },
      useEffect(effect: () => undefined | (() => void), deps?: unknown[]) {
        const index = effectCursor++;
        const slot = effects[index] ?? {};
        if (!sameDeps(slot.deps, deps)) {
          slot.next = effect;
          slot.deps = deps;
        }
        effects[index] = slot;
      },
    },
    "@/components/ui/button": componentStub,
    "@/components/ui/dialog": componentStub,
    "@/components/ui/input": { Input: "Input" },
    "@/components/ui/select": componentStub,
    "@/components/ui/switch": componentStub,
    "@/features/chat": {
      useChatRuntimeStore: Object.assign(
        (selector: (state: typeof runtime) => unknown) => selector(runtime),
        { getState: () => runtime },
      ),
    },
    "@/features/chat-background": {
      resetChatBackground: async () => {
        resetEvents.push("background");
        return true;
      },
    },
    "@/features/chat/utils/always-allow-storage": { forgetAlwaysAllowed: noop },
    "@/features/profile/unsent-personalization": { UNSENT_PERSONALIZATION_KEY: "unsloth_unsent_personalization" },
    "@/features/chat/stores/sidebar-organization-keys": {
      SIDEBAR_ORGANIZATION_STORAGE_KEY: "sidebar-order",
    },
    "@/features/loaded-models": {
      LOADED_MODELS_PREFERENCE_KEYS: {},
      setShowLoadedModels: noop,
      useShowLoadedModels: () => false,
    },
    "@/features/hub": {
      TRANSPORT_MODE_STORAGE_KEY: "transport",
      useHfTokenStore: Object.assign(
        (selector: (state: typeof credential) => unknown) =>
          selector(credential),
        { getState: () => credential },
      ),
    },
    "@/features/training": {
      emitTrainingRunsChanged: noop,
      TRAINING_UI_PREFERENCE_KEYS: [],
    },
    "@/hooks/floating-panel-position": { FLOATING_PANEL_POSITION_KEYS: {} },
    "@/hooks/use-notification-frequency": notificationPrefStub,
    "@/hooks": {
      useHfTokenValidation: () => ({
        isValid: false,
        isChecking: false,
        error: null,
      }),
    },
    "@/i18n": { LOCALE_STORAGE_KEY: "locale", useT: () => translate },
    "@/lib/api-base": { isTauri: false },
    "@/lib/spellcheck": {
      SPELLCHECK_STORAGE_KEY: "unsloth_spellcheck",
      setSpellCheck: noop,
      useSpellCheck: () => true,
    },
    "@/lib/temperature-unit": {
      TEMPERATURE_UNIT_STORAGE_KEY: "unsloth_temperature_unit",
      setTemperatureUnit: noop,
      useTemperatureUnit: () => "C",
    },
    "@/lib/time-format": {
      TIME_FORMAT_STORAGE_KEY: "unsloth_time_format",
      TIME_ZONE_STORAGE_KEY: "unsloth_time_zone",
      setTimeFormat: noop,
      useTimeFormat: () => "system",
    },
    "@/lib/toast": {
      toast: { success: noop, error: () => resetEvents.push("error") },
    },
    "@/lib/utils": {
      cn: (...values: unknown[]) => values.filter(Boolean).join(" "),
    },
    "lucide-react": componentStub,
    "@/lib/tick-icon": { Tick02Icon: {} },
    "@/lib/llama-cpp-name": {
      UNSLOTH_LLAMA_CPP_NAME: "Unsloth optimized llama.cpp",
    },
    "@hugeicons/react": { HugeiconsIcon: "HugeiconsIcon" },
    "@hugeicons/core-free-icons": new Proxy({}, { get: () => ({}) }),
    "@/lib/folder-icons": new Proxy({}, { get: () => ({}) }),
    "../api/helper-precache": {
      loadHelperPrecacheSettings: never,
      updateHelperPrecacheSettings: never,
    },
    "../api/preview-sharing": {
      loadPreviewSharing: never,
      rotatePreviewLinks: never,
      updatePreviewSharing: never,
    },
    "../api/upload-limit": {
      DEFAULT_UPLOAD_LIMIT_MB: 100,
      loadUploadLimitSettings: never,
      updateUploadLimitSettings: never,
    },
    "../api/close-to-tray": {
      loadCloseToTray: noop,
      updateCloseToTray: noop,
    },
    "../api/keep-awake": {
      loadKeepAwake: noop,
      updateKeepAwake: noop,
    },
    "../api/tray-icon": {
      loadTrayIconVisible: noop,
      updateTrayIconVisible: noop,
    },
    "../api/hide-from-dock": {
      loadHideFromDock: noop,
      updateHideFromDock: noop,
    },
    "../api/launch-at-login": {
      loadLaunchAtLogin: noop,
      updateLaunchAtLogin: noop,
    },
    "@/features/auth": { useIsAccountOwner: () => false },
    "@/features/library": {
      LIBRARY_CHATS_PREFS_STORAGE_KEY: "library-chats",
      LIBRARY_SETTINGS_STORAGE_KEY: "library-settings",
      LIBRARY_VIEW_STORAGE_KEY: "library-view",
    },
    "../api/device-sync": {
      loadClientPreferences: async () => {
        resetEvents.push("read");
        await reset.held;
        if (failures-- > 0) throw new Error("Unavailable");
        return { restoreId };
      },
    },
    "../hooks/use-device-settings-sync": {
      accountWatch: () => () => reset.switched,
    },
    "../lib/client-prefs-pending": {
      readPending: () => ({ scale: false, browser: false }),
      writePending: (pending: { resetRestoreId?: string }) =>
        resetEvents.push(pending.resetRestoreId ?? "no backup"),
    },
    "../components/network-section": componentStub,
    "../components/signed-in-devices-row": componentStub,
    "../components/full-install-dialog": componentStub,
    "../components/change-password-dialog": componentStub,
    "../components/desktop-port-row": componentStub,
    "../components/desktop-repair-control": componentStub,
    "../components/desktop-update-control": componentStub,
    "../components/documents-rag-section": componentStub,
    "../components/language-select": componentStub,
    "../components/time-zone-select": componentStub,
    "../components/download-speed-limit-row": componentStub,
    "../components/download-transport-row": componentStub,
    "../components/developer-mode-section": componentStub,
    "../components/engine-versions-section": componentStub,
    "../components/hub-settings-section": componentStub,
    "../components/ml-warmup-section": componentStub,
    "../components/notification-frequency-select": componentStub,
    "../components/settings-row": componentStub,
    "../components/settings-section": componentStub,
    "../components/spellcheck-language-row": componentStub,
    "../components/studio-version-section": componentStub,
    "../use-desktop-app-version": { useDesktopAppVersion: noop },
    "../hooks/use-desktop-boolean-setting": {
      useDesktopBooleanSetting: () => ({
        error: null,
        saving: false,
        supported: false,
        update: noop,
        value: false,
      }),
    },
    "../hooks/use-server-setting": {
      useServerSetting: () => ({
        error: null,
        save: never,
        saving: false,
        setError: noop,
        settings: null,
      }),
    },
    "../stores/voice-settings-store": { resetVoicePreferences: noop },
    "../stores/keyboard-shortcuts-store": {
      KEYBOARD_SHORTCUTS_STORAGE_KEY: "shortcuts",
    },
    "../stores/interface-scale-store": {
      INTERFACE_SCALE_STORAGE_KEY: "scale",
    },
    "../stores/mini-player-store": {
      MINI_PLAYER_KEY: "unsloth_mini_player",
      useMiniPlayerStore: (pick: (state: object) => unknown) =>
        pick({ shown: true, setShown: noop }),
    },
    "../stores/settings-panel-prefs-store": {
      SETTINGS_PANEL_PREFS_STORAGE_KEY: "panel-prefs",
    },
    "@/features/chat/utils/project-attachment-target": {
      CHAT_PROJECT_ATTACHMENT_TARGET_KEY: "attachment-target",
    },
  });

  const flushEffects = () => {
    for (const slot of effects) {
      if (!slot.next) {
        continue;
      }
      slot.cleanup?.();
      const effect = slot.next;
      slot.next = undefined;
      slot.cleanup = effect() ?? undefined;
    }
  };
  const render = (runEffects = true) => {
    stateCursor = 0;
    refCursor = 0;
    effectCursor = 0;
    const tree = api.GeneralTab();
    if (runEffects) {
      flushEffects();
    }
    return tree;
  };
  return {
    render,
    resetEvents,
    reset,
    writes,
    setRemoteToken(token: string) {
      runtime.hfToken = token;
    },
    settleSave(token: string, error: string | null = null) {
      runtime.hfToken = token;
      credential.isPersisting = false;
      credential.persistenceError = error;
    },
    unmount() {
      for (const slot of effects) {
        slot.cleanup?.();
      }
    },
  };
}

function tokenInput(tree: StubElement) {
  const input = nodes(tree).find((node) => node.type === "Input");
  assert.ok(input);
  return input;
}

test("an untouched General Settings tab adopts a token changed in another tab", () => {
  const tab = generalTab("hf_old");
  tab.render();
  tab.setRemoteToken("hf_new");
  tab.render();
  const tree = tab.render();

  assert.equal(tokenInput(tree).props.value, "hf_new");
  tab.unmount();
  assert.deepEqual(tab.writes, []);
});

test("blur before the remote sync effect cannot commit an untouched stale draft", () => {
  const tab = generalTab("hf_old");
  tab.render();
  tab.setRemoteToken("hf_new");
  const tree = tab.render(false);

  (tokenInput(tree).props.onBlur as () => void)();
  tab.unmount();
  assert.deepEqual(tab.writes, []);
});

test("a locally edited token remains authoritative across a remote update", () => {
  const tab = generalTab("hf_old");
  const input = tokenInput(tab.render());
  (input.props.onChange as (event: { target: { value: string } }) => void)({
    target: { value: " hf_local " },
  });
  tab.render();
  tab.setRemoteToken("hf_remote");
  const tree = tab.render();

  assert.equal(tokenInput(tree).props.value, " hf_local ");
  tab.unmount();
  assert.deepEqual(tab.writes, ["hf_local"]);
});

test("a blurred edit relinquishes the draft to later remote updates", () => {
  const tab = generalTab("hf_old");
  let input = tokenInput(tab.render());
  (input.props.onChange as (event: { target: { value: string } }) => void)({
    target: { value: "hf_local" },
  });
  input = tokenInput(tab.render());
  (input.props.onBlur as () => void)();
  tab.render();
  tab.settleSave("hf_local");
  tab.render();

  tab.setRemoteToken("hf_remote");
  tab.render();
  const tree = tab.render();

  assert.equal(tokenInput(tree).props.value, "hf_remote");
  tab.unmount();
  assert.deepEqual(tab.writes, ["hf_local"]);
});

test("a settled save adopts the newer token reconciled from another tab", () => {
  const tab = generalTab("hf_old");
  let input = tokenInput(tab.render());
  (input.props.onChange as (event: { target: { value: string } }) => void)({
    target: { value: "hf_local" },
  });
  input = tokenInput(tab.render());
  (input.props.onBlur as () => void)();
  tab.render();

  tab.settleSave("hf_remote");
  tab.render();
  const tree = tab.render();

  assert.equal(tokenInput(tree).props.value, "hf_remote");
  tab.unmount();
  assert.deepEqual(tab.writes, ["hf_local"]);
});

test("closing before the settled-save effect cannot repost the submitted draft", () => {
  const tab = generalTab("hf_old");
  let input = tokenInput(tab.render());
  (input.props.onChange as (event: { target: { value: string } }) => void)({
    target: { value: "hf_local" },
  });
  input = tokenInput(tab.render());
  (input.props.onBlur as () => void)();
  tab.render();

  tab.settleSave("hf_remote");
  tab.render(false);
  tab.unmount();

  assert.deepEqual(tab.writes, ["hf_local"]);
});

test("typing after submit keeps the newer draft through save reconciliation", () => {
  const tab = generalTab("hf_old");
  let input = tokenInput(tab.render());
  (input.props.onChange as (event: { target: { value: string } }) => void)({
    target: { value: "hf_first" },
  });
  input = tokenInput(tab.render());
  (input.props.onBlur as () => void)();
  input = tokenInput(tab.render());
  (input.props.onChange as (event: { target: { value: string } }) => void)({
    target: { value: "hf_second" },
  });

  tab.settleSave("hf_remote");
  const tree = tab.render();

  assert.equal(tokenInput(tree).props.value, "hf_second");
  tab.unmount();
  assert.deepEqual(tab.writes, ["hf_first", "hf_second"]);
});

test("a failed save retains the edited draft and retries it on close", () => {
  const tab = generalTab("hf_old");
  let input = tokenInput(tab.render());
  (input.props.onChange as (event: { target: { value: string } }) => void)({
    target: { value: "hf_local" },
  });
  input = tokenInput(tab.render());
  (input.props.onBlur as () => void)();
  tab.render();

  tab.settleSave("hf_old", "Could not save the token.");
  const tree = tab.render();

  assert.equal(tokenInput(tree).props.value, "hf_local");
  tab.unmount();
  assert.deepEqual(tab.writes, ["hf_local", "hf_local"]);
});

test("a remote update after failure cannot masquerade as the failed save", () => {
  const tab = generalTab("hf_old");
  let input = tokenInput(tab.render());
  (input.props.onChange as (event: { target: { value: string } }) => void)({
    target: { value: "hf_local" },
  });
  input = tokenInput(tab.render());
  (input.props.onBlur as () => void)();
  tab.render();
  tab.settleSave("hf_old", "Could not save the token.");
  tab.render();

  tab.settleSave("hf_remote");
  const tree = tab.render();

  assert.equal(tokenInput(tree).props.value, "hf_local");
  tab.unmount();
  assert.deepEqual(tab.writes, ["hf_local", "hf_local"]);
});

async function withReload(events: string[], run: () => Promise<void>) {
  const fakes = {
    window: { location: { reload: () => events.push("reload") } },
    localStorage: {
      removeItem: () => events.at(-1) === "clear" || events.push("clear"),
    },
  };
  const previous = Object.keys(fakes).map(
    (name) => [name, Object.getOwnPropertyDescriptor(globalThis, name)] as const,
  );
  for (const [name, value] of Object.entries(fakes))
    Object.defineProperty(globalThis, name, { configurable: true, value });
  try {
    await run();
  } finally {
    for (const [name, descriptor] of previous) {
      if (descriptor) Object.defineProperty(globalThis, name, descriptor);
      else Reflect.deleteProperty(globalThis, name);
    }
  }
}

function resetButton(tab: ReturnType<typeof generalTab>, label: string) {
  const all = nodes(tab.render());
  const confirm = all.findIndex(
    (node) =>
      node.props.children === "settings.general.resetPreferences.confirmAction",
  );
  // Several dialogs have a Cancel; this one sits just before its confirm button.
  const button = label === "confirm" ? all[confirm] : all[confirm - 1];
  assert.ok(button);
  return button.props as { disabled?: boolean; onClick: () => Promise<void> };
}

for (const [failures, restoreId, expected] of [
  [0, "backup", ["read", "background", "clear", "backup", "reload"]],
  [0, null, ["read", "background", "clear", "no backup", "reload"]],
  [1, "backup", ["read", "read", "background", "clear", "backup", "reload"]],
  [2, "backup", ["read", "read", "error"]],
] as const) {
  test(`reset after ${failures} failed reads with restore ID ${restoreId}`, async () => {
    const tab = generalTab("", failures, restoreId);
    await withReload(tab.resetEvents, async () => {
      await resetButton(tab, "confirm").onClick();
      assert.deepEqual(tab.resetEvents, expected);
      assert.equal(resetButton(tab, "confirm").disabled, false);
    });
  });
}

for (const [reason, interrupt] of [
  ["leaving General settings", (tab) => tab.unmount()],
  ["switching accounts in another tab", (tab) => (tab.reset.switched = true)],
] as [string, (tab: ReturnType<typeof generalTab>) => void][]) {
  test(`${reason} stops a pending reset`, async () => {
    const tab = generalTab("");
    await withReload(tab.resetEvents, async () => {
      const done = resetButton(tab, "confirm").onClick();
      interrupt(tab);
      await done;
      assert.deepEqual(tab.resetEvents, ["read"]);
    });
  });
}

test("a cancelled reset leaves the next one alone", async () => {
  const tab = generalTab("");
  await withReload(tab.resetEvents, async () => {
    const first = resetButton(tab, "confirm").onClick();
    void resetButton(tab, "cancel").onClick();
    let release = () => {};
    tab.reset.held = new Promise((resolve) => (release = resolve));
    const second = resetButton(tab, "confirm").onClick();
    await first;
    assert.equal(resetButton(tab, "confirm").disabled, true);
    release();
    await second;
    assert.deepEqual(tab.resetEvents, [
      "read",
      "read",
      "background",
      "clear",
      "backup",
      "reload",
    ]);
  });
});

for (const failures of [0, 2]) {
  test(`cancelling a pending reset changes nothing after ${failures} failed reads`, async () => {
    const tab = generalTab("", failures);
    await withReload(tab.resetEvents, async () => {
      const done = resetButton(tab, "confirm").onClick();
      assert.equal(resetButton(tab, "confirm").disabled, true);
      void resetButton(tab, "cancel").onClick();
      await done;
      assert.deepEqual(tab.resetEvents, Array(failures || 1).fill("read"));
      assert.equal(resetButton(tab, "confirm").disabled, false);
    });
  });
}
