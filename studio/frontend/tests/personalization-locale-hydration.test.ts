// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// setLocale may return "superseded"; the sync must still finish or saves pause all session.

import assert from "node:assert/strict";
import test from "node:test";

import { loadWithStubs } from "./helpers/module-stubs.ts";
import { sanitizeCustomization } from "../src/features/settings/stores/appearance-custom-store.ts";
import * as greeting from "../src/features/profile/greeting.ts";
import * as unsent from "../src/features/profile/unsent-personalization.ts";

type Slot = {
  value?: unknown;
  deps?: readonly unknown[];
  cleanup?: unknown;
  set?: boolean;
};

function runCleanup(cleanup: unknown): void {
  if (typeof cleanup === "function") (cleanup as () => void)();
}

type Profile = {
  displayName: string;
  nickname: string;
  avatarDataUrl: string | null;
  avatarShape: "circle" | "rounded";
  showGreetingSloth: boolean;
  greetingStyle?: string;
  greetingIcon?: string;
  greetingIconDataUrl?: string | null;
  greetingText?: string;
  greetingImageDataUrl?: string | null;
};

type SavedPayload = {
  version: number;
  profile: Profile;
  appearance: {
    theme: string;
    palette: string;
    language: string | null;
    customization: Record<string, unknown>;
  };
};

const HOOK_URL = new URL(
  "../src/features/profile/hooks/use-personalization-sync.ts",
  import.meta.url,
);

function sameDeps(a: readonly unknown[], b: readonly unknown[]): boolean {
  return a.length === b.length && a.every((value, i) => Object.is(value, b[i]));
}

function createReact() {
  const slots: Slot[] = [];
  const effects: (() => void)[] = [];
  let cursor = 0;
  let dirty = false;

  const slot = (): Slot => {
    const existing = slots[cursor];
    if (existing) {
      cursor += 1;
      return existing;
    }
    const created: Slot = {};
    slots[cursor] = created;
    cursor += 1;
    return created;
  };

  const react = {
    useState<T>(initial: T): [T, (next: T) => void] {
      const self = slot();
      if (!self.set) {
        self.value = initial;
        self.set = true;
      }
      return [
        self.value as T,
        (next: T) => {
          if (Object.is(next, self.value)) return;
          self.value = next;
          dirty = true;
        },
      ];
    },
    useRef<T>(initial: T): { current: T } {
      const self = slot();
      if (!self.set) {
        self.value = { current: initial };
        self.set = true;
      }
      return self.value as { current: T };
    },
    useCallback<T>(fn: T, deps: readonly unknown[]): T {
      const self = slot();
      if (!self.deps || !sameDeps(self.deps, deps)) {
        self.value = fn;
        self.deps = deps;
      }
      return self.value as T;
    },
    useEffect(fn: () => unknown, deps: readonly unknown[]): void {
      const self = slot();
      if (self.deps && sameDeps(self.deps, deps)) return;
      self.deps = deps;
      effects.push(() => {
        runCleanup(self.cleanup);
        self.cleanup = fn();
      });
    },
  };

  return {
    react,
    flush(body: () => void): void {
      do {
        cursor = 0;
        dirty = false;
        body();
        while (effects.length) effects.shift()?.();
      } while (dirty);
    },
    unmount(): void {
      for (const self of slots) runCleanup(self.cleanup);
    },
  };
}

function installWindow(storage: Map<string, string>) {
  const listeners = new Map<string, () => void>();
  const target = {
    addEventListener: (type: string, fn: () => void) => listeners.set(type, fn),
    removeEventListener: (type: string) => listeners.delete(type),
  };
  const timers = new Map<number, () => void>();
  let nextId = 1;
  Object.assign(globalThis, {
    localStorage: {
      getItem: (key: string) => storage.get(key) ?? null,
      setItem: (key: string, value: string) => storage.set(key, value),
      removeItem: (key: string) => storage.delete(key),
    },
    document: { ...target, visibilityState: "visible" },
    window: {
      ...target,
      setTimeout(fn: () => void): number {
        const id = nextId;
        nextId += 1;
        timers.set(id, fn);
        return id;
      },
      clearTimeout(id: number): void {
        timers.delete(id);
      },
    },
  });
  return {
    runTimers() {
      const due = [...timers.values()];
      timers.clear();
      for (const fn of due) fn();
    },
    closePage: () => listeners.get("pagehide")?.(),
  };
}

function settle(): Promise<void> {
  return new Promise((resolve) => setImmediate(resolve));
}

function remotePersonalization(language: string) {
  return {
    version: 3,
    profile: {
      displayName: "",
      nickname: "",
      avatarDataUrl: null,
      avatarShape: "circle" as const,
      ...greeting.DEFAULT_GREETING,
    },
    appearance: {
      theme: "system",
      palette: "standard",
      language,
      customization: {},
    },
    saved: true,
    customizationSaved: true,
    paletteSaved: true,
    greetingSlothSaved: true,
  };
}

class PersonalizationRejectedError extends Error {}

function setup(
  localeResult: "superseded" | "cancelled" | "stalled",
  options: {
    localCustomization?: Record<string, unknown>;
    remote?: Omit<ReturnType<typeof remotePersonalization>, "saved"> & {
      saved: boolean;
      chatWidthSaved?: boolean;
      sentAttachmentsSaved?: boolean;
      greetingCustomSaved?: boolean;
    };
    localProfile?: Partial<Profile>;
    // Holds the personalization GET open until it resolves.
    remoteGate?: Promise<void>;
    saveGate?: () => Promise<void>;
    localPalette?: string;
    localRestore?: string | null;
    localRemovedSeason?: string | null;
    storage?: Map<string, string>;
    loadFailures?: number;
    switched?: () => boolean;
  } = {},
) {
  const { runTimers, closePage } = installWindow(options.storage ?? new Map());
  let loadFailures = options.loadFailures ?? 0;
  const sendOptions: unknown[] = [];
  const host = createReact();
  const saves: SavedPayload[] = [];
  const localeCalls: unknown[] = [];
  let customization = sanitizeCustomization(options.localCustomization);
  let replacedRevision = 0;
  let palette = options.localPalette ?? "standard";
  let restore: string | null = options.localRestore ?? null;
  let removedSeason: string | null = options.localRemovedSeason ?? null;
  const holidayStore = Object.assign(
    (select: (state: { restorePalette: string | null }) => unknown) =>
      select({ restorePalette: restore }),
    {
      getState: () => ({ restorePalette: restore, removedSeason }),
      setState: (next: { restorePalette?: string | null; removedSeason?: string | null }) => {
        if ("restorePalette" in next) restore = next.restorePalette ?? null;
        if ("removedSeason" in next) removedSeason = next.removedSeason ?? null;
      },
    },
  );
  const HOLIDAY = new Set(["evergreen", "candy-cane", "gingerbread", "frost-night", "fireside"]);
  const replaceAll = (next: unknown) => {
    customization = sanitizeCustomization(next);
    replacedRevision += 1;
  };
  const appearanceStore = Object.assign(
    (select: (state: unknown) => unknown) => select({ customization }),
    {
      getState: () => ({ customization, replacedRevision, replaceAll }),
    },
  );
  let profile: Profile = {
    displayName: "",
    nickname: "",
    avatarDataUrl: null,
    avatarShape: "circle",
    ...greeting.DEFAULT_GREETING,
    ...options.localProfile,
  };
  let preference = "auto";
  let releaseLocale!: () => void;
  const localeSettled = new Promise<void>((resolve) => {
    releaseLocale = resolve;
  });

  const profileStore = Object.assign(
    (select: (state: Profile) => unknown) => select(profile),
    {
      getState: () => profile,
      setState: (next: Partial<Profile>) => {
        profile = { ...profile, ...next };
      },
    },
  );

  // The hook imports these from the settings store, theme store and personalization API modules.
  const settings = {
    isDefaultCustomization: (value: unknown) =>
      JSON.stringify(sanitizeCustomization(value)) ===
      JSON.stringify(sanitizeCustomization({})),
    isPalette: (value: unknown) => typeof value === "string",
    loadPersonalization: async () => {
      await options.remoteGate;
      if (loadFailures > 0) {
        loadFailures -= 1;
        throw new Error("server starting");
      }
      return options.remote ?? remotePersonalization("de");
    },
    migrateAppearanceMenuDefault: (value: unknown) => value,
    migrateShippedSidebarNavDefault: (value: unknown) => value,
    sanitizeCustomization,
    PersonalizationRejectedError,
    savePersonalization: (data: SavedPayload, sendOption?: unknown) => {
      saves.push(data);
      sendOptions.push(sendOption);
      return options.saveGate?.() ?? Promise.resolve();
    },
    setPalette: (next: string) => {
      palette = next;
    },
    setTheme: () => undefined,
    useAppearanceCustomStore: appearanceStore,
    usePalette: () => ({ palette }),
    useTheme: () => ({ theme: "system" }),
  };
  const { usePersonalizationSync } = loadWithStubs<{
    usePersonalizationSync: (enabled: boolean) => void;
  }>(HOOK_URL, {
    react: host.react,
    "@/features/settings/stores/appearance-custom-store": settings,
    "@/features/settings/stores/theme-store": settings,
    "@/features/settings/api/personalization": settings,
    "@/i18n": {
      DEFAULT_LOCALE_PREFERENCE: "auto",
      LOCALE_INITIALIZATION_TIMEOUT_MS: 2_000,
      getLocalePreference: () => preference,
      isLocalePreference: (value: unknown) => typeof value === "string",
      setLocale: async (value: unknown, options?: { timeoutMs?: number }) => {
        localeCalls.push(value);
        // A stalled request never rejects; only a caller-passed timeoutMs ends it.
        if (localeResult === "stalled") {
          if (typeof options?.timeoutMs !== "number") {
            return new Promise<string>(() => {});
          }
          return "failed";
        }
        await localeSettled;
        if (localeResult === "superseded") preference = "fr";
        return localeResult;
      },
      useLocalePreference: () => preference,
    },
    "../greeting": greeting,
    "../unsent-personalization": unsent,
    "@/lib/account-transition": {
      BROWSER_ACCOUNT_KEY: "account",
      accountTransitionPending: () => false,
      sameBrowserAccount: () => !options.switched?.(),
    },
    "../personalization-hydrated": { markPersonalizationHydrated: () => {} },
    "@/features/holiday/holiday-store": { useHolidayStore: holidayStore },
    "@/features/settings/lib/color-themes": {
      isColorThemeId: (value: unknown) => typeof value === "string",
      isHolidayThemeId: (value: unknown) => HOLIDAY.has(value as string),
    },
    "../stores/user-profile-store": {
      PROFILE_TEXT_MAX_LENGTH: 200,
      useUserProfileStore: profileStore,
    },
  });

  return {
    host,
    localeCalls,
    releaseLocale,
    runTimers,
    closePage,
    sendOptions,
    saves,
    customization: () => customization,
    profile: () => profile,
    restore: () => restore,
    removedSeason: () => removedSeason,
    pickPalette(next: string, nextRestore: string | null) {
      restore = nextRestore;
      palette = next;
    },
    // What a settings control does: a new customization object in the store.
    edit(next: Record<string, unknown>) {
      customization = sanitizeCustomization({ ...customization, ...next });
    },
    reset() {
      customization = sanitizeCustomization({});
    },
    // What a theme import does: replace the whole customization and set the palette.
    importTheme(next: Record<string, unknown>, nextPalette: string) {
      replaceAll(next);
      palette = nextPalette;
    },
    setGreeting(next: Partial<Profile>) {
      profile = { ...profile, ...next };
    },
    rename(displayName: string) {
      profile = { ...profile, displayName };
    },
    render() {
      host.flush(() => usePersonalizationSync(true));
    },
  };
}

test("a superseded locale hydration does not pause personalization saves", async () => {
  const app = setup("superseded");

  app.render();
  await settle();
  assert.deepEqual(app.localeCalls, ["de"]);

  app.releaseLocale();
  await settle();
  app.render();

  app.rename("Ada");
  app.render();
  app.runTimers();
  await settle();

  assert.equal(app.saves.length, 1);
  assert.equal(app.saves[0]?.profile.displayName, "Ada");
  assert.equal(app.saves[0]?.appearance.language, "fr");
});

test("a cancelled locale hydration stays paused, because it never finished", async () => {
  const app = setup("cancelled");

  app.render();
  await settle();
  app.host.unmount();

  app.releaseLocale();
  await settle();
  app.render();
  app.rename("Ada");
  app.render();
  app.runTimers();
  await settle();

  assert.equal(app.saves.length, 0);
});

test("a stalled locale catalog does not pause personalization saves", async () => {
  const app = setup("stalled");

  app.render();
  await settle();
  assert.deepEqual(app.localeCalls, ["de"]);

  app.render();
  app.rename("Ada");
  app.render();
  app.runTimers();
  await settle();

  assert.equal(app.saves.length, 1);
  assert.equal(app.saves[0]?.profile.displayName, "Ada");
});

function widthRemote(chatWidthSaved?: boolean, chatWidth?: string) {
  const remote = remotePersonalization("auto");
  return {
    ...remote,
    version: 7,
    chatWidthSaved,
    appearance: {
      ...remote.appearance,
      customization: {
        uiFont: "Georgia",
        ...(chatWidth === undefined ? {} : { chatWidth }),
      },
    },
  };
}

for (const localWidth of ["wide", "full"]) {
  test(`legacy chat width preserves and uploads local ${localWidth}`, async () => {
    const app = setup("stalled", {
      localCustomization: { chatWidth: localWidth, uiFont: "Arial" },
      remote: widthRemote(false, "standard"),
    });
    app.render();
    await settle();
    app.render();

    assert.equal(app.customization().chatWidth, localWidth);
    assert.equal(app.customization().uiFont, "Georgia");
    app.runTimers();
    await settle();
    assert.equal(app.saves.length, 1);
    assert.equal(app.saves[0]?.appearance.customization.chatWidth, localWidth);
    app.host.unmount();
  });
}

for (const remoteWidth of ["standard", "wide", "full"]) {
  test(`saved chat width ${remoteWidth} overrides local without another save`, async () => {
    const app = setup("stalled", {
      localCustomization: {
        chatWidth: remoteWidth === "full" ? "wide" : "full",
      },
      remote: widthRemote(true, remoteWidth),
    });
    app.render();
    await settle();
    app.render();
    assert.equal(app.customization().chatWidth, remoteWidth);
    app.runTimers();
    await settle();
    assert.equal(app.saves.length, 0);
    app.host.unmount();
  });
}

test("an older server without chat width metadata preserves local width", async () => {
  const app = setup("stalled", {
    localCustomization: { chatWidth: "wide" },
    remote: widthRemote(),
  });
  app.render();
  await settle();
  app.render();
  assert.equal(app.customization().chatWidth, "wide");
  app.runTimers();
  await settle();
  assert.equal(app.saves.length, 1);
  assert.equal(app.saves[0]?.appearance.customization.chatWidth, "wide");
  app.host.unmount();
});

function attachmentsRemote(saved: boolean | undefined, customization: Record<string, string>) {
  const remote = remotePersonalization("auto");
  return {
    ...remote,
    version: 7,
    chatWidthSaved: true,
    sentAttachmentsSaved: saved,
    appearance: {
      ...remote.appearance,
      customization: { chatWidth: "standard", uiFont: "Georgia", ...customization },
    },
  };
}

test("legacy attachment display preserves and uploads the local choice", async () => {
  const app = setup("stalled", {
    localCustomization: { sentAttachments: "chips" },
    remote: attachmentsRemote(false, { sentAttachments: "auto" }),
  });
  app.render();
  await settle();
  app.render();

  assert.equal(app.customization().sentAttachments, "chips");
  assert.equal(app.customization().uiFont, "Georgia");
  app.runTimers();
  await settle();
  assert.equal(app.saves.length, 1);
  assert.equal(app.saves[0]?.appearance.customization.sentAttachments, "chips");
  app.host.unmount();
});

test("saved attachment display overrides local without another save", async () => {
  const app = setup("stalled", {
    localCustomization: { sentAttachments: "chips" },
    remote: attachmentsRemote(true, { sentAttachments: "list" }),
  });
  app.render();
  await settle();
  app.render();
  assert.equal(app.customization().sentAttachments, "list");
  app.runTimers();
  await settle();
  assert.equal(app.saves.length, 0);
  app.host.unmount();
});

test("an older server without attachment display keys preserves the local choice", async () => {
  const app = setup("stalled", {
    localCustomization: { sentAttachments: "list" },
    remote: attachmentsRemote(undefined, {}),
  });
  app.render();
  await settle();
  app.render();
  assert.equal(app.customization().sentAttachments, "list");
  app.host.unmount();
});

test("an edit made while the personalization request is in flight is not overwritten by it", async () => {
  let releaseRemote!: () => void;
  const remote = remotePersonalization("auto");
  const app = setup("stalled", {
    localCustomization: { uiFontSize: 12 },
    remote: {
      ...remote,
      version: 7,
      appearance: { ...remote.appearance, customization: { uiFontSize: 20 } },
    },
    remoteGate: new Promise<void>((resolve) => {
      releaseRemote = resolve;
    }),
  });
  app.render();
  await settle();

  app.edit({ uiFontSize: 15 });
  app.render();
  releaseRemote();
  await settle();
  app.render();

  assert.equal(app.customization().uiFontSize, 15);
  app.runTimers();
  await settle();
  assert.equal(app.saves.length, 1);
  assert.equal(app.saves[0]?.appearance.customization.uiFontSize, 15);
  app.host.unmount();
});

test("without an edit in flight the saved server customization still wins", async () => {
  const remote = remotePersonalization("auto");
  const app = setup("stalled", {
    localCustomization: { uiFontSize: 12 },
    remote: {
      ...remote,
      version: 7,
      appearance: { ...remote.appearance, customization: { uiFontSize: 20 } },
    },
  });
  app.render();
  await settle();
  app.render();

  assert.equal(app.customization().uiFontSize, 20);
  app.host.unmount();
});

const ICON = "data:image/png;base64,AAAA";

test("a server record from before the custom greeting keeps and re-pushes the local one", async () => {
  const app = setup("stalled", {
    localProfile: { greetingIcon: "custom", greetingIconDataUrl: ICON, greetingText: "Hi" },
    remote: remotePersonalization("auto"),
  });
  app.render();
  await settle();
  app.render();

  assert.equal(app.profile().greetingIcon, "custom");
  assert.equal(app.profile().greetingIconDataUrl, ICON);
  assert.equal(app.profile().greetingText, "Hi");
  app.runTimers();
  await settle();
  assert.equal(app.saves.length, 1);
  assert.equal(app.saves[0]?.profile.greetingIconDataUrl, ICON);
  app.host.unmount();
});

test("a saved server greeting wins over the local one", async () => {
  const remote = remotePersonalization("auto");
  const app = setup("stalled", {
    localProfile: { greetingText: "Local" },
    remote: {
      ...remote,
      version: 7,
      greetingCustomSaved: true,
      profile: {
        ...remote.profile,
        greetingStyle: "image",
        greetingImageDataUrl: ICON,
      },
    },
  });
  app.render();
  await settle();
  app.render();

  assert.equal(app.profile().greetingStyle, "image");
  assert.equal(app.profile().greetingImageDataUrl, ICON);
  assert.equal(app.profile().greetingText, "");
  app.runTimers();
  await settle();
  assert.equal(app.saves.length, 0);
  app.host.unmount();
});

test("an appearance edit uploads only that change, keeping newer values from other devices", async () => {
  const remote = remotePersonalization("auto");
  const app = setup("stalled", {
    remote: {
      ...remote,
      version: 7,
      profile: { ...remote.profile, displayName: "Ada", nickname: "Ada" },
    },
  });
  app.render();
  await settle();
  app.render();

  app.edit({ uiFont: "Arial" });
  app.render();
  app.runTimers();
  await settle();

  assert.equal(app.saves.length, 1);
  assert.deepEqual(app.saves[0], {
    version: 7,
    appearance: {
      customization: { uiFont: "Arial", headingFont: null, chatFont: null, codeFont: null, importedFonts: [] },
    },
  });
  app.host.unmount();
});

test("the steps of a drag are turned into text once, when it rests", async () => {
  const app = setup("stalled", { remote: { ...remotePersonalization("auto"), version: 7 } });
  app.render();
  await settle();
  app.render();
  app.runTimers();
  const stringify = JSON.stringify;
  let whole = 0;
  JSON.stringify = ((value: unknown, ...rest: []) => {
    if (value && typeof value === "object" && "appearance" in value && "profile" in value) whole += 1;
    return stringify(value, ...rest);
  }) as typeof JSON.stringify;
  try {
    for (let step = 1; step <= 20; step++) {
      app.edit({ elementOutline: step });
      app.render();
    }
    assert.equal(whole, 0);
    app.runTimers();
    assert.equal(whole, 1);
  } finally {
    JSON.stringify = stringify;
  }
  await settle();
  assert.deepEqual(app.saves.at(-1)?.appearance, { customization: { elementOutline: 20 } });
  app.host.unmount();
});

test("an edit queued behind a pending save is diffed against what that save stored", async () => {
  const remote = remotePersonalization("auto");
  let releaseSave!: () => void;
  let gated = true;
  const app = setup("stalled", {
    remote: { ...remote, version: 7 },
    saveGate: () =>
      gated
        ? new Promise<void>((resolve) => {
            gated = false;
            releaseSave = resolve;
          })
        : Promise.resolve(),
  });
  app.render();
  await settle();
  app.render();

  app.edit({ uiFont: "Arial" });
  app.render();
  app.runTimers();
  await settle();

  app.edit({ uiFont: null, codeLineNumbers: true });
  app.render();
  app.runTimers();
  await settle();
  assert.equal(app.saves.length, 1);

  releaseSave();
  await settle();
  await settle();

  assert.equal(app.saves.length, 2);
  assert.deepEqual(app.saves[1], {
    version: 7,
    appearance: {
      customization: { uiFont: null, codeLineNumbers: true, headingFont: null, chatFont: null, codeFont: null, importedFonts: [] },
    },
  });
  app.host.unmount();
});

test("a failed save is re-sent as a delta with the next edit, not as a full snapshot", async () => {
  const remote = remotePersonalization("auto");
  let failNext = true;
  const app = setup("stalled", {
    remote: {
      ...remote,
      version: 7,
      profile: { ...remote.profile, displayName: "Ada", nickname: "Ada" },
    },
    saveGate: () => {
      if (!failNext) return Promise.resolve();
      failNext = false;
      return Promise.reject(new Error("offline"));
    },
  });
  app.render();
  await settle();
  app.render();

  app.edit({ uiFont: "Arial" });
  app.render();
  app.runTimers();
  await settle();

  app.edit({ codeLineNumbers: true });
  app.render();
  app.runTimers();
  await settle();

  assert.equal(app.saves.length, 2);
  assert.deepEqual(app.saves[1], {
    version: 7,
    appearance: {
      customization: { uiFont: "Arial", codeLineNumbers: true, headingFont: null, chatFont: null, codeFont: null, importedFonts: [] },
    },
  });
  app.host.unmount();
});

test("a failed save that may have committed is re-sent even when the edit restores the baseline", async () => {
  const remote = remotePersonalization("auto");
  let failNext = true;
  const app = setup("stalled", {
    remote: { ...remote, version: 7 },
    saveGate: () => {
      if (!failNext) return Promise.resolve();
      failNext = false;
      return Promise.reject(new Error("response lost"));
    },
  });
  app.render();
  await settle();
  app.render();

  app.edit({ uiFont: "Arial" });
  app.render();
  app.runTimers();
  await settle();

  app.edit({ uiFont: null, codeLineNumbers: true });
  app.render();
  app.runTimers();
  await settle();

  assert.equal(app.saves.length, 2);
  assert.deepEqual(app.saves[1], {
    version: 7,
    appearance: {
      customization: { uiFont: null, codeLineNumbers: true, headingFont: null, chatFont: null, codeFont: null, importedFonts: [] },
    },
  });
  app.host.unmount();
});

test("the first save of a never-saved record uploads every field", async () => {
  const remote = remotePersonalization("auto");
  const app = setup("stalled", {
    remote: { ...remote, version: 7, saved: false },
  });
  app.render();
  await settle();
  app.render();
  assert.equal(app.saves.length, 0);

  app.rename("Ada");
  app.render();
  app.runTimers();
  await settle();

  assert.equal(app.saves.length, 1);
  assert.equal(app.saves[0].profile.displayName, "Ada");
  assert.equal(
    app.saves[0].profile.greetingStyle,
    greeting.DEFAULT_GREETING.greetingStyle,
  );
  assert.ok(app.saves[0].appearance.customization);
  app.host.unmount();
});

test("the first save over a legacy record uploads every field so its saved markers persist", async () => {
  const remote = remotePersonalization("auto");
  const app = setup("stalled", {
    remote: { ...remote, version: 7, greetingCustomSaved: false },
  });
  app.render();
  await settle();
  app.render();
  assert.equal(app.saves.length, 0);

  app.rename("Ada");
  app.render();
  app.runTimers();
  await settle();
  app.rename("Ada L");
  app.render();
  app.runTimers();
  await settle();

  assert.equal(app.saves.length, 2);
  assert.equal(
    app.saves[0].profile.greetingStyle,
    greeting.DEFAULT_GREETING.greetingStyle,
  );
  assert.deepEqual(app.saves[1], {
    version: 7,
    profile: { displayName: "Ada L" },
  });
  app.host.unmount();
});

test("a font choice also uploads the imported font list it depends on", async () => {
  const remote = remotePersonalization("auto");
  const font = { name: "Inter Local", dataUrl: "data:font/woff2;base64,AAAA" };
  const app = setup("stalled", {
    remote: {
      ...remote,
      version: 7,
      appearance: { ...remote.appearance, customization: { importedFonts: [font] } },
    },
  });
  app.render();
  await settle();
  app.render();

  app.edit({ codeFont: "Inter Local" });
  app.render();
  app.runTimers();
  await settle();

  assert.equal(app.saves.length, 1);
  const saved = app.saves[0].appearance.customization;
  assert.equal(saved.codeFont, "Inter Local");
  assert.equal((saved.importedFonts as unknown[]).length, 1);
  assert.deepEqual(saved.importedFonts, app.customization().importedFonts);
  assert.equal(saved.codeLineNumbers, undefined);
  app.host.unmount();
});

test("resetting customization uploads every default so another device's edits are cleared", async () => {
  const remote = remotePersonalization("auto");
  const app = setup("stalled", {
    remote: {
      ...remote,
      version: 7,
      appearance: { ...remote.appearance, customization: { uiFont: "Arial" } },
    },
  });
  app.render();
  await settle();
  app.render();

  app.reset();
  app.render();
  app.runTimers();
  await settle();

  assert.equal(app.saves.length, 1);
  assert.deepEqual(
    app.saves[0].appearance.customization,
    sanitizeCustomization({}),
  );
  app.host.unmount();
});

test("choosing a greeting mode also uploads the visibility flag it sets", async () => {
  const remote = remotePersonalization("auto");
  const app = setup("stalled", {
    remote: { ...remote, version: 7, greetingCustomSaved: true },
  });
  app.render();
  await settle();
  app.render();

  app.setGreeting({ showGreetingSloth: true, greetingStyle: "image" });
  app.render();
  app.runTimers();
  await settle();

  assert.equal(app.saves.length, 1);
  assert.equal(app.saves[0].profile.greetingStyle, "image");
  assert.equal(app.saves[0].profile.showGreetingSloth, true);
  assert.equal(app.saves[0].profile.displayName, undefined);
  app.host.unmount();
});

test("turning the greeting off also uploads the custom greeting it hides", async () => {
  const remote = remotePersonalization("auto");
  const app = setup("stalled", {
    remote: { ...remote, version: 7, greetingCustomSaved: true },
  });
  app.render();
  await settle();
  app.render();

  app.setGreeting({ showGreetingSloth: false });
  app.render();
  app.runTimers();
  await settle();

  assert.equal(app.saves.length, 1);
  assert.equal(app.saves[0].profile.showGreetingSloth, false);
  assert.equal(
    app.saves[0].profile.greetingStyle,
    greeting.DEFAULT_GREETING.greetingStyle,
  );
  app.host.unmount();
});

test("importing a theme uploads its whole look, including values equal to the baseline", async () => {
  const remote = remotePersonalization("auto");
  const app = setup("stalled", {
    remote: { ...remote, version: 7, greetingCustomSaved: true },
  });
  app.render();
  await settle();
  app.render();

  app.importTheme({ codeLineNumbers: false, uiFont: "Arial" }, "standard");
  app.render();
  app.runTimers();
  await settle();

  assert.equal(app.saves.length, 1);
  assert.deepEqual(
    app.saves[0].appearance.customization,
    app.customization(),
  );
  assert.equal(app.saves[0].appearance.palette, "standard");
  assert.equal(app.saves[0].profile, undefined);

  app.edit({ chatFont: "Arial" });
  app.render();
  app.runTimers();
  await settle();

  assert.equal(app.saves.length, 2);
  assert.equal(app.saves[1].appearance.palette, undefined);
  assert.equal(app.saves[1].appearance.customization.codeLineNumbers, undefined);
  app.host.unmount();
});

test("importing a theme identical to the baseline still uploads it", async () => {
  const remote = remotePersonalization("auto");
  const app = setup("stalled", {
    remote: { ...remote, version: 7, greetingCustomSaved: true },
  });
  app.render();
  await settle();
  app.render();

  app.importTheme(app.customization(), "standard");
  app.render();
  app.runTimers();
  await settle();

  assert.equal(app.saves.length, 1);
  assert.deepEqual(app.saves[0].appearance.customization, app.customization());

  app.render();
  app.runTimers();
  await settle();
  assert.equal(app.saves.length, 1);
  app.host.unmount();
});

test("hydrating the server customization is not treated as a theme import", async () => {
  const remote = remotePersonalization("auto");
  const app = setup("stalled", {
    remote: {
      ...remote,
      version: 7,
      greetingCustomSaved: true,
      appearance: { ...remote.appearance, customization: { uiFont: "Arial" } },
    },
  });
  app.render();
  await settle();
  app.render();
  app.runTimers();
  await settle();
  assert.equal(app.saves.length, 0);

  app.rename("Ada");
  app.render();
  app.runTimers();
  await settle();
  assert.deepEqual(app.saves[0], { version: 7, profile: { displayName: "Ada" } });
  app.host.unmount();
});

test("signing in adopts the account's holiday restore target, never this browser's previous one", async () => {
  const remote = remotePersonalization("auto");
  const app = setup("stalled", {
    localPalette: "evergreen",
    localRestore: "matcha",
    localRemovedSeason: "2026",
    remote: {
      ...remote,
      version: 7,
      appearance: { ...remote.appearance, palette: "evergreen", restorePalette: "espresso" },
    } as never,
  });
  app.render();
  await settle();
  app.render();
  app.runTimers();
  await settle();

  assert.equal(app.restore(), "espresso");
  assert.equal(app.removedSeason(), null, "the previous account's Remove now does not apply");
  assert.equal(app.saves.length, 0, "the previous account's target is never uploaded");
  app.host.unmount();
});

test("a holiday palette change uploads its restore target with it", async () => {
  const remote = remotePersonalization("auto");
  const app = setup("stalled", {
    remote: {
      ...remote,
      version: 7,
      appearance: { ...remote.appearance, palette: "evergreen", restorePalette: "matcha" },
    } as never,
  });
  app.render();
  await settle();
  app.render();

  app.pickPalette("candy-cane", "matcha");
  app.render();
  app.runTimers();
  await settle();

  assert.equal(app.saves.length, 1);
  assert.deepEqual(app.saves[0], {
    version: 7,
    appearance: { palette: "candy-cane", restorePalette: "matcha" },
  });
  app.host.unmount();
});

const HUB_ON = [{ id: "hub", pinned: true }];
const HUB_OFF = [{ id: "hub", pinned: false }];
const nav = (value: unknown) => sanitizeCustomization({ sidebarNav: value }).sidebarNav;

function hubOffRemote(extra: Record<string, unknown> = {}) {
  const remote = remotePersonalization("auto");
  return {
    ...remote,
    version: 7,
    greetingCustomSaved: true,
    appearance: { ...remote.appearance, customization: { sidebarNav: HUB_OFF, ...extra } },
  };
}

async function start(options: Parameters<typeof setup>[1] = {}) {
  const app = setup("stalled", {
    localCustomization: { sidebarNav: HUB_OFF },
    remote: hubOffRemote(),
    ...options,
  });
  app.render();
  await settle();
  app.render();
  return app;
}

test("an edit the server never got survives a restart, other newer server values still win", async () => {
  const storage = new Map<string, string>();
  const first = await start({ storage });
  first.edit({ sidebarNav: HUB_ON });
  first.render();
  first.host.unmount();

  const second = await start({
    storage,
    localCustomization: { sidebarNav: HUB_ON, uiFont: "Arial" },
    remote: hubOffRemote({ uiFont: "Georgia" }),
  });
  assert.deepEqual(second.customization().sidebarNav, nav(HUB_ON));
  assert.equal(second.customization().uiFont, "Georgia");
  second.runTimers();
  await settle();
  assert.equal(second.saves.length, 1);
  assert.deepEqual(second.saves[0].appearance.customization.sidebarNav, nav(HUB_ON));
  assert.equal(storage.has(unsent.UNSENT_PERSONALIZATION_KEY), false);
  second.host.unmount();
});

test("once an edit is saved, the next start takes the server's copy again", async () => {
  const storage = new Map<string, string>();
  const first = await start({ storage });
  first.edit({ sidebarNav: HUB_ON });
  first.render();
  first.runTimers();
  await settle();
  first.host.unmount();

  const second = await start({ storage, localCustomization: { sidebarNav: HUB_ON } });
  assert.deepEqual(second.customization().sidebarNav, nav(HUB_OFF));
  second.host.unmount();
});

test("closing the page sends a waiting edit at once", async () => {
  const app = await start();
  app.runTimers();
  app.closePage();
  assert.equal(app.saves.length, 0, "nothing to send");

  app.edit({ sidebarNav: HUB_ON });
  app.render();
  app.closePage();
  assert.equal(app.saves.length, 1);
  assert.deepEqual(app.sendOptions, [{ keepalive: true }]);
  app.host.unmount();
});

test("a failed save is tried again without another edit", async () => {
  let fail = true;
  const app = await start({
    saveGate: () => (fail ? Promise.reject(new Error("offline")) : Promise.resolve()),
  });
  app.edit({ sidebarNav: HUB_ON });
  app.render();
  app.runTimers();
  await settle();
  fail = false;
  app.runTimers();
  await settle();
  app.runTimers();
  await settle();
  assert.equal(app.saves.length, 2);
  assert.deepEqual(app.saves[1].appearance.customization.sidebarNav, nav(HUB_ON));
  app.host.unmount();
});

test("a save the server rejects is not repeated, now or on the next start", async () => {
  const storage = new Map<string, string>();
  const app = await start({
    storage,
    saveGate: () => Promise.reject(new PersonalizationRejectedError("too large")),
  });
  app.edit({ sidebarNav: HUB_ON });
  app.render();
  app.runTimers();
  await settle();
  app.runTimers();
  await settle();
  assert.equal(app.saves.length, 1);
  assert.equal(storage.has(unsent.UNSENT_PERSONALIZATION_KEY), false);
  app.host.unmount();
});

test("a load that fails is tried again, and keeps an edit made meanwhile", async () => {
  const app = await start({ loadFailures: 2 });
  app.edit({ sidebarNav: HUB_ON });
  app.render();
  for (let i = 0; i < 2; i++) {
    app.runTimers();
    await settle();
  }
  app.render();
  assert.deepEqual(app.customization().sidebarNav, nav(HUB_ON));
  app.runTimers();
  await settle();
  assert.equal(app.saves.length, 1);
  assert.deepEqual(app.saves[0].appearance.customization.sidebarNav, nav(HUB_ON));
  app.host.unmount();
});

test("undoing an edit while its save is under way sends the undo", async () => {
  let release = () => {};
  const app = await start({
    saveGate: () => new Promise<void>((resolve) => { release = resolve; }),
  });
  app.edit({ sidebarNav: HUB_ON });
  app.render();
  app.runTimers();
  app.edit({ sidebarNav: HUB_OFF });
  app.render();
  app.runTimers();
  release();
  await settle();
  assert.equal(app.saves.length, 2);
  assert.deepEqual(app.saves[1].appearance.customization.sidebarNav, nav(HUB_OFF));
  app.host.unmount();
});

test("after an account switch nothing from the previous account is sent or remembered", async () => {
  const storage = new Map<string, string>();
  let switched = false;
  const app = await start({ storage, switched: () => switched });
  app.edit({ sidebarNav: HUB_ON });
  app.render();
  storage.clear();
  switched = true;
  app.edit({ uiFont: "Arial" });
  app.render();
  app.closePage();
  app.runTimers();
  assert.equal(app.saves.length, 0);
  assert.equal(storage.size, 0);
  app.host.unmount();
});
