// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  type AppearanceCustomization,
  isDefaultCustomization,
  migrateAppearanceMenuDefault,
  migrateShippedSidebarNavDefault,
  sanitizeCustomization,
  useAppearanceCustomStore,
} from "@/features/settings/stores/appearance-custom-store";
import {
  type Palette,
  type Theme,
  isPalette,
  setPalette,
  setTheme,
  usePalette,
  useTheme,
} from "@/features/settings/stores/theme-store";
import {
  type Personalization,
  PersonalizationRejectedError,
  type PersonalizationUpdate,
  loadPersonalization,
  savePersonalization,
} from "@/features/settings/api/personalization";
import {
  DEFAULT_LOCALE_PREFERENCE,
  LOCALE_INITIALIZATION_TIMEOUT_MS,
  type LocalePreference,
  getLocalePreference,
  isLocalePreference,
  setLocale,
  useLocalePreference,
} from "@/i18n";
import {
  accountTransitionPending,
  BROWSER_ACCOUNT_KEY,
  sameBrowserAccount,
} from "@/lib/account-transition";
import { useCallback, useEffect, useRef, useState } from "react";
import {
  DEFAULT_GREETING,
  type GreetingSettings,
  sanitizeGreeting,
} from "../greeting";
import {
  PROFILE_TEXT_MAX_LENGTH,
  useUserProfileStore,
} from "../stores/user-profile-store";
import type { AvatarShape } from "../stores/user-profile-store";
import { markPersonalizationHydrated } from "../personalization-hydrated";
import {
  addUnsent,
  changedNames,
  clearUnsent,
  keepUnsent,
  readUnsent,
  retryDelay,
} from "../unsent-personalization";
import { useHolidayStore } from "@/features/holiday/holiday-store";
import {
  isColorThemeId,
  isHolidayThemeId,
} from "@/features/settings/lib/color-themes";

const PUSH_DEBOUNCE_MS = 800;

// Version 1 always saved the resolved locale; later versions store the preference.
const PERSONALIZATION_VERSION = 7;

type ProfileSnapshot = GreetingSettings & {
  displayName: string;
  nickname: string;
  avatarDataUrl: string | null;
  avatarShape: AvatarShape;
};

const CUSTOM_GREETING_KEYS = [
  "greetingStyle",
  "greetingIcon",
  "greetingIconDataUrl",
  "greetingText",
  "greetingImageDataUrl",
] as const;
const GREETING_KEYS = [...CUSTOM_GREETING_KEYS, "showGreetingSloth"] as const;
const LINKED_CUSTOMIZATION_KEYS = [
  ["uiFont", "headingFont", "chatFont", "codeFont", "importedFonts"],
  ["sidebarNav", "sidebarNavAuto"],
] as const satisfies readonly (readonly (keyof AppearanceCustomization)[])[];
// Fields that are sent together are kept together.
const UNSENT_GROUPS: readonly (readonly string[])[] = [
  GREETING_KEYS.map((key) => `profile.${key}`),
  ["appearance.palette", "appearance.restorePalette"],
  ...LINKED_CUSTOMIZATION_KEYS.map((group) =>
    group.map((key) => `customization.${key}`),
  ),
];
type CustomGreeting = Pick<
  GreetingSettings,
  (typeof CUSTOM_GREETING_KEYS)[number]
>;

function customGreeting(profile: GreetingSettings): CustomGreeting {
  const s = sanitizeGreeting(profile);
  return Object.fromEntries(
    CUSTOM_GREETING_KEYS.map((key) => [key, s[key]]),
  ) as CustomGreeting;
}

function isDefaultCustomGreeting(profile: GreetingSettings): boolean {
  const s = sanitizeGreeting(profile);
  return CUSTOM_GREETING_KEYS.every((key) => s[key] === DEFAULT_GREETING[key]);
}

type PersonalizationWrite = Pick<
  Personalization,
  "version" | "profile" | "appearance"
>;
type QueuedSave = {
  data: PersonalizationWrite;
  generation: number;
  serialized: string;
  replacedRevision: number;
  edits: number;
  keepalive: boolean;
};
type RefValue<T> = { current: T };

function profileText(value: string): string {
  return value.slice(0, PROFILE_TEXT_MAX_LENGTH);
}

function normalizeProfile(profile: ProfileSnapshot): ProfileSnapshot {
  return {
    ...profile,
    ...customGreeting(profile),
    displayName: profileText(profile.displayName),
    nickname: profileText(profile.nickname),
  };
}

function sameProfile(a: ProfileSnapshot, b: ProfileSnapshot): boolean {
  return (
    a.displayName === b.displayName &&
    a.nickname === b.nickname &&
    a.avatarDataUrl === b.avatarDataUrl &&
    a.avatarShape === b.avatarShape &&
    a.showGreetingSloth === b.showGreetingSloth &&
    CUSTOM_GREETING_KEYS.every((key) => a[key] === b[key])
  );
}

function drainQueuedSave(
  saveInFlightRef: RefValue<boolean>,
  queuedSaveRef: RefValue<QueuedSave | null>,
  authGenerationRef: RefValue<number>,
  lastSavedRef: RefValue<string>,
  baselineSavedRef: RefValue<boolean>,
  savedRevisionRef: RefValue<number>,
  afterSave: (save: QueuedSave, error?: unknown) => void,
): void {
  if (saveInFlightRef.current) return;
  const next = queuedSaveRef.current;
  if (!next) return;
  queuedSaveRef.current = null;
  const replaced = next.replacedRevision !== savedRevisionRef.current;
  if (next.serialized === lastSavedRef.current && !replaced) return;
  saveInFlightRef.current = true;
  const sent = changedPayload(
    next.data,
    baselineSavedRef.current ? lastSavedRef.current : "",
    replaced,
  );
  void savePersonalization(sent, { keepalive: next.keepalive })
    .then(() => {
      if (authGenerationRef.current === next.generation) {
        lastSavedRef.current = next.serialized;
        baselineSavedRef.current = true;
        savedRevisionRef.current = next.replacedRevision;
        afterSave(next);
      }
    })
    .catch((error: unknown) => {
      // The write may have committed anyway, so drop its fields from the baseline to re-send.
      if (authGenerationRef.current === next.generation && lastSavedRef.current) {
        const fields: Partial<PersonalizationUpdate> = { ...sent };
        delete fields.version;
        lastSavedRef.current = JSON.stringify(
          withoutFields(JSON.parse(lastSavedRef.current), fields),
        );
      }
      if (authGenerationRef.current === next.generation) afterSave(next, error);
    })
    .finally(() => {
      saveInFlightRef.current = false;
      const queued = queuedSaveRef.current;
      if (queued && authGenerationRef.current === queued.generation) {
        drainQueuedSave(
          saveInFlightRef,
          queuedSaveRef,
          authGenerationRef,
          lastSavedRef,
          baselineSavedRef,
          savedRevisionRef,
          afterSave,
        );
      }
    });
}

function profileSnapshot(): ProfileSnapshot {
  const s = useUserProfileStore.getState();
  return {
    displayName: s.displayName,
    nickname: s.nickname,
    avatarDataUrl: s.avatarDataUrl,
    avatarShape: s.avatarShape,
    showGreetingSloth: s.showGreetingSloth,
    greetingStyle: s.greetingStyle,
    greetingIcon: s.greetingIcon,
    greetingIconDataUrl: s.greetingIconDataUrl,
    greetingText: s.greetingText,
    greetingImageDataUrl: s.greetingImageDataUrl,
  };
}

type LiveSettings = {
  profile: ProfileSnapshot;
  appearance: {
    theme: Theme;
    palette: Palette;
    restorePalette: Palette | null;
    language: LocalePreference;
  };
  customization: AppearanceCustomization;
  replacedRevision: number;
};

function liveSettings(theme: Theme, palette: Palette): LiveSettings {
  const { customization, replacedRevision } =
    useAppearanceCustomStore.getState();
  return {
    profile: profileSnapshot(),
    appearance: {
      theme,
      palette,
      restorePalette: useHolidayStore.getState().restorePalette,
      language: getLocalePreference(),
    },
    customization,
    replacedRevision,
  };
}

function editedNames(before: LiveSettings, now: LiveSettings): string[] {
  const names = [
    ...changedNames("profile", before.profile, now.profile),
    ...changedNames("appearance", before.appearance, now.appearance),
    ...(before.customization === now.customization
      ? []
      : changedNames("customization", before.customization, now.customization)),
  ];
  // A theme import picks the whole look, even values it did not change.
  if (before.replacedRevision !== now.replacedRevision) {
    names.push("appearance.palette");
    for (const key of Object.keys(now.customization)) {
      names.push(`customization.${key}`);
    }
  }
  for (const group of UNSENT_GROUPS) {
    if (group.some((name) => names.includes(name))) names.push(...group);
  }
  return [...new Set(names)];
}

function payload(
  profile: ProfileSnapshot,
  theme: Theme,
  palette: Palette,
  customization: AppearanceCustomization,
  language: LocalePreference | null,
): PersonalizationWrite {
  return {
    version: PERSONALIZATION_VERSION,
    profile: normalizeProfile(profile),
    appearance: {
      theme,
      palette,
      restorePalette: useHolidayStore.getState().restorePalette,
      language,
      customization,
    },
  };
}

function serialized(data: PersonalizationWrite): string {
  return JSON.stringify(data);
}

function isPlainObject(value: unknown): value is Record<string, unknown> {
  return !!value && typeof value === "object" && !Array.isArray(value);
}

function withoutFields(saved: unknown, sent: unknown): unknown {
  if (!isPlainObject(saved) || !isPlainObject(sent)) return saved;
  const out = { ...saved };
  for (const [key, value] of Object.entries(sent)) {
    if (isPlainObject(value) && isPlainObject(out[key])) {
      out[key] = withoutFields(out[key], value);
    } else {
      delete out[key];
    }
  }
  return out;
}

function changedFields(current: unknown, saved: unknown): unknown {
  if (
    current &&
    saved &&
    typeof current === "object" &&
    typeof saved === "object" &&
    !Array.isArray(current) &&
    !Array.isArray(saved)
  ) {
    const changed: Record<string, unknown> = {};
    for (const [key, value] of Object.entries(current)) {
      const diff = changedFields(
        value,
        (saved as Record<string, unknown>)[key],
      );
      if (diff !== undefined) changed[key] = diff;
    }
    return Object.keys(changed).length > 0 ? changed : undefined;
  }
  return JSON.stringify(current) === JSON.stringify(saved)
    ? undefined
    : current;
}

// Send only changes, so the server keeps newer values from other devices.
function changedPayload(
  data: PersonalizationWrite,
  lastSaved: string,
  replaced = false,
): PersonalizationUpdate {
  if (!lastSaved) return data;
  const saved = JSON.parse(lastSaved) as PersonalizationWrite;
  if (saved.version !== data.version) return data;
  const changed = (changedFields(data, saved) ?? {}) as Omit<
    PersonalizationUpdate,
    "version"
  >;
  if (changed.profile) {
    changed.profile = withWholeGroups(changed.profile, data.profile, [
      GREETING_KEYS,
    ]);
  }
  // A theme import replaces the whole look, even values equal to the baseline.
  if (replaced) {
    changed.appearance = {
      ...changed.appearance,
      palette: data.appearance.palette,
      customization: data.appearance.customization,
    };
  } else if (
    changed.appearance?.customization &&
    isDefaultCustomization(data.appearance.customization)
  ) {
    changed.appearance.customization = data.appearance.customization;
  } else if (changed.appearance?.customization) {
    changed.appearance.customization = withWholeGroups(
      changed.appearance.customization,
      data.appearance.customization,
      LINKED_CUSTOMIZATION_KEYS,
    );
  }
  // A holiday palette is useless without its restore target, so send both.
  if (changed.appearance) {
    changed.appearance = withWholeGroups(changed.appearance, data.appearance, [
      ["palette", "restorePalette"],
    ]);
  }
  return { ...changed, version: data.version };
}

function withWholeGroups<C extends object, T extends object>(
  changed: C,
  current: T,
  groups: readonly (readonly (keyof T)[])[],
): C {
  const out = { ...changed } as Record<PropertyKey, unknown>;
  for (const group of groups) {
    if (group.some((key) => key in out)) {
      for (const key of group) out[key] = current[key];
    }
  }
  return out as C;
}

// v1 always wrote language, so its "en" maps to auto.
export function remoteLanguagePreference(
  version: unknown,
  language: unknown,
): unknown {
  const isLegacy = typeof version !== "number" || version < 2;
  if (isLegacy && language === "en") return DEFAULT_LOCALE_PREFERENCE;
  return language;
}

function hasLocalSettings(
  profile: ProfileSnapshot,
  theme: Theme,
  palette: Palette,
  customization: AppearanceCustomization,
  language: LocalePreference,
): boolean {
  return Boolean(
    profile.displayName ||
      profile.nickname ||
      profile.avatarDataUrl ||
      profile.avatarShape !== "circle" ||
      !profile.showGreetingSloth ||
      !isDefaultCustomGreeting(profile) ||
      theme !== "system" ||
      palette !== "standard" ||
      !isDefaultCustomization(customization) ||
      language !== DEFAULT_LOCALE_PREFERENCE,
  );
}

export function usePersonalizationSync(enabled: boolean): void {
  const displayName = useUserProfileStore((s) => s.displayName);
  const nickname = useUserProfileStore((s) => s.nickname);
  const avatarDataUrl = useUserProfileStore((s) => s.avatarDataUrl);
  const avatarShape = useUserProfileStore((s) => s.avatarShape);
  const showGreetingSloth = useUserProfileStore((s) => s.showGreetingSloth);
  const greetingStyle = useUserProfileStore((s) => s.greetingStyle);
  const greetingIcon = useUserProfileStore((s) => s.greetingIcon);
  const greetingIconDataUrl = useUserProfileStore((s) => s.greetingIconDataUrl);
  const greetingText = useUserProfileStore((s) => s.greetingText);
  const greetingImageDataUrl = useUserProfileStore(
    (s) => s.greetingImageDataUrl,
  );
  const { theme } = useTheme();
  const restorePalette = useHolidayStore((s) => s.restorePalette);
  const { palette } = usePalette();
  const customization = useAppearanceCustomStore((s) => s.customization);
  const language = useLocalePreference();
  const [hydratedGeneration, setHydratedGeneration] = useState(0);
  const authGenerationRef = useRef(0);
  const latestThemeRef = useRef(theme);
  const latestPaletteRef = useRef(palette);
  const lastSavedRef = useRef("");
  const baselineSavedRef = useRef(true);
  const savedRevisionRef = useRef(0);
  const saveInFlightRef = useRef(false);
  const queuedSaveRef = useRef<QueuedSave | null>(null);
  const hydratedRef = useRef(0);
  const accountRef = useRef<string | null>(null);
  const seenRef = useRef<LiveSettings | null>(null);
  const unsentRef = useRef(new Set<string>());
  const editsRef = useRef(0);
  const adoptingLocaleRef = useRef(false);
  const saveFailuresRef = useRef(0);
  const retryTimerRef = useRef(0);
  const retryPushRef = useRef<() => void>(() => undefined);

  // After an account switch, this page's values must not reach the next account.
  const switchedAccount = useCallback(
    () => accountTransitionPending() || !sameBrowserAccount(accountRef.current),
    [],
  );

  const rememberUnsent = useCallback((names: readonly string[]) => {
    editsRef.current += 1;
    for (const name of names) unsentRef.current.add(name);
    addUnsent(names);
  }, []);

  const forgetUnsent = useCallback(() => {
    unsentRef.current.clear();
    clearUnsent();
  }, []);

  const noteEdits = useCallback(() => {
    const before = seenRef.current;
    const now = liveSettings(latestThemeRef.current, latestPaletteRef.current);
    seenRef.current = now;
    if (!before || switchedAccount()) return;
    if (adoptingLocaleRef.current) {
      before.appearance.language = now.appearance.language;
    }
    const names = editedNames(before, now);
    if (names.length > 0) rememberUnsent(names);
  }, [rememberUnsent, switchedAccount]);

  const pushNow = useCallback(
    (keepalive = false) => {
      window.clearTimeout(retryTimerRef.current);
      if (
        hydratedRef.current !== authGenerationRef.current ||
        switchedAccount()
      ) {
        return;
      }
      noteEdits();
      const live = liveSettings(
        latestThemeRef.current,
        latestPaletteRef.current,
      );
      const current = payload(
        live.profile,
        live.appearance.theme,
        live.appearance.palette,
        live.customization,
        live.appearance.language,
      );
      const currentSerialized = serialized(current);
      if (
        !saveInFlightRef.current &&
        currentSerialized === lastSavedRef.current &&
        live.replacedRevision === savedRevisionRef.current
      ) {
        forgetUnsent();
        return;
      }
      queuedSaveRef.current = {
        data: current,
        generation: authGenerationRef.current,
        serialized: currentSerialized,
        replacedRevision: live.replacedRevision,
        edits: editsRef.current,
        keepalive,
      };
      drainQueuedSave(
        saveInFlightRef,
        queuedSaveRef,
        authGenerationRef,
        lastSavedRef,
        baselineSavedRef,
        savedRevisionRef,
        (save, error) => {
          if (switchedAccount()) return;
          const retry =
            error !== undefined &&
            !(error instanceof PersonalizationRejectedError);
          if (!retry) {
            saveFailuresRef.current = 0;
            if (editsRef.current === save.edits) forgetUnsent();
            return;
          }
          window.clearTimeout(retryTimerRef.current);
          retryTimerRef.current = window.setTimeout(
            () => retryPushRef.current(),
            retryDelay(saveFailuresRef.current),
          );
          saveFailuresRef.current += 1;
        },
      );
    },
    [forgetUnsent, noteEdits, switchedAccount],
  );

  useEffect(() => {
    retryPushRef.current = () => pushNow();
  }, [pushNow]);

  useEffect(() => {
    latestThemeRef.current = theme;
  }, [theme]);

  useEffect(() => {
    latestPaletteRef.current = palette;
  }, [palette]);

  useEffect(() => {
    authGenerationRef.current += 1;
    const generation = authGenerationRef.current;
    lastSavedRef.current = "";
    baselineSavedRef.current = true;
    savedRevisionRef.current =
      useAppearanceCustomStore.getState().replacedRevision;
    queuedSaveRef.current = null;
    seenRef.current = null;
    unsentRef.current.clear();
    adoptingLocaleRef.current = false;
    saveFailuresRef.current = 0;
    window.clearTimeout(retryTimerRef.current);
    markPersonalizationHydrated(false);
    if (!enabled) {
      return;
    }
    accountRef.current = localStorage.getItem(BROWSER_ACCOUNT_KEY);
    let cancelled = false;
    const localeHydrationController = new AbortController();
    const finishHydration = () => {
      hydratedRef.current = generation;
      setHydratedGeneration(generation);
      markPersonalizationHydrated(true);
    };
    // Nothing is saved until this succeeds, so one failed request must not end it.
    const loadUntilDone = async () => {
      for (let failures = 0; !cancelled; failures += 1) {
        try {
          return await loadPersonalization();
        } catch {
          await new Promise<void>((resolve) => {
            window.setTimeout(resolve, retryDelay(failures));
          });
        }
      }
      return null;
    };
    void (async () => {
      try {
        const remote = await loadUntilDone();
        if (!remote || cancelled || switchedAccount()) return;
        noteEdits();
        // Edits the server never got, from this load or an earlier session, beat its copy.
        const unsent = new Set([...readUnsent(), ...unsentRef.current]);
        unsentRef.current = unsent;
        if (remote.saved) {
          // Legacy records return defaults for missing fields, so keep and re-push local values.
          const localGreeting =
            useUserProfileStore.getState().showGreetingSloth;
          const remoteGreeting = remote.profile.showGreetingSloth !== false;
          const keepLocalGreeting =
            remote.greetingSlothSaved === false && localGreeting === false;
          const localProfile = profileSnapshot();
          const remoteCustomGreeting = customGreeting({
            ...DEFAULT_GREETING,
            ...remote.profile,
          });
          const keepLocalCustomGreeting =
            remote.greetingCustomSaved !== true &&
            !isDefaultCustomGreeting(localProfile);
          const savedProfile: ProfileSnapshot = {
            displayName: remote.profile.displayName ?? "",
            nickname: remote.profile.nickname ?? "",
            avatarDataUrl: remote.profile.avatarDataUrl ?? null,
            avatarShape:
              remote.profile.avatarShape === "rounded" ||
              remote.profile.avatarShape === "none"
                ? remote.profile.avatarShape
                : "circle",
            showGreetingSloth: keepLocalGreeting
              ? localGreeting
              : remoteGreeting,
            ...(keepLocalCustomGreeting
              ? customGreeting(localProfile)
              : remoteCustomGreeting),
          };
          const nextProfile = keepUnsent(
            "profile",
            savedProfile,
            localProfile,
            unsent,
          );
          const nextTheme = unsent.has("appearance.theme")
            ? latestThemeRef.current
            : remote.appearance.theme;
          const localPalette = latestPaletteRef.current;
          const remotePalette = isPalette(remote.appearance.palette)
            ? remote.appearance.palette
            : localPalette;
          const keepLocalPalette =
            unsent.has("appearance.palette") ||
            (remote.paletteSaved === false && localPalette !== "standard");
          const nextPalette = keepLocalPalette ? localPalette : remotePalette;
          const storedRemoteCustomization = sanitizeCustomization(
            remote.appearance.customization,
          );
          const remoteCustomization = migrateAppearanceMenuDefault(
            migrateShippedSidebarNavDefault(
              storedRemoteCustomization,
              remote.version,
              7,
            ),
            remote.version,
            6,
          );
          const localCustomization =
            useAppearanceCustomStore.getState().customization;
          const keepLocalCustomization =
            remote.customizationSaved === false &&
            !isDefaultCustomization(localCustomization);
          const keepLocalChatWidth =
            remote.chatWidthSaved === false ||
            remote.appearance.customization?.chatWidth === undefined;
          const keepLocalSentAttachments =
            remote.sentAttachmentsSaved === false ||
            remote.appearance.customization?.sentAttachments === undefined;
          const nextCustomization = keepLocalCustomization
            ? localCustomization
            : keepUnsent(
                "customization",
                {
                  ...remoteCustomization,
                  ...(keepLocalChatWidth && {
                    chatWidth: localCustomization.chatWidth,
                  }),
                  ...(keepLocalSentAttachments && {
                    sentAttachments: localCustomization.sentAttachments,
                  }),
                },
                localCustomization,
                unsent,
              );
          const remoteLanguage = remoteLanguagePreference(
            remote.version,
            remote.appearance.language,
          );
          const keepLocalLanguage = unsent.has("appearance.language");
          const nextLanguage =
            !keepLocalLanguage && isLocalePreference(remoteLanguage)
              ? remoteLanguage
              : getLocalePreference();
          useUserProfileStore.setState(nextProfile);
          if (nextTheme !== latestThemeRef.current) setTheme(nextTheme);
          // Adopt this account's restore target, never a previous account's.
          if (!keepLocalPalette) {
            const remoteRestore = remote.appearance.restorePalette;
            const localRestore = useHolidayStore.getState().restorePalette;
            const restorePalette =
              isColorThemeId(remoteRestore) && !isHolidayThemeId(remoteRestore)
                ? remoteRestore
                : null;
            if (restorePalette !== localRestore) {
              useHolidayStore.setState({ restorePalette });
            }
            if (isHolidayThemeId(nextPalette)) {
              useHolidayStore.setState({ removedSeason: null });
            }
          }
          if (nextPalette !== latestPaletteRef.current) setPalette(nextPalette);
          if (
            !keepLocalCustomization &&
            JSON.stringify(nextCustomization) !==
              JSON.stringify(localCustomization)
          ) {
            useAppearanceCustomStore.getState().replaceAll(nextCustomization);
            savedRevisionRef.current =
              useAppearanceCustomStore.getState().replacedRevision;
          }
          latestThemeRef.current = nextTheme;
          latestPaletteRef.current = nextPalette;
          seenRef.current = liveSettings(nextTheme, nextPalette);
          if (nextLanguage !== getLocalePreference()) {
            adoptingLocaleRef.current = true;
            const localeResult = await setLocale(nextLanguage, {
              signal: localeHydrationController.signal,
              // A failing catalog must not block sync, and adopting keeps the push honest.
              adoptOnFailure: true,
              // A hung request must not hold hydration and all saves open forever.
              timeoutMs: LOCALE_INITIALIZATION_TIMEOUT_MS,
            });
            if (cancelled) return;
            adoptingLocaleRef.current = false;
            seenRef.current.appearance.language = getLocalePreference();
            // "superseded" records no baseline, but hydration must still finish.
            if (localeResult === "cancelled") return;
            if (localeResult === "superseded") {
              if (authGenerationRef.current === generation) {
                lastSavedRef.current = "";
                rememberUnsent(["appearance.language"]);
                finishHydration();
              }
              return;
            }
          }
          // Baseline holds the server's values, so the push re-uploads preserved local ones.
          const remoteBaseline = payload(
            {
              ...savedProfile,
              ...remoteCustomGreeting,
              showGreetingSloth: remoteGreeting,
            },
            remote.appearance.theme,
            remotePalette,
            storedRemoteCustomization,
            !keepLocalLanguage
              ? nextLanguage
              : isLocalePreference(remoteLanguage)
                ? remoteLanguage
                : null,
          );
          remoteBaseline.appearance.restorePalette =
            remote.appearance.restorePalette ?? null;
          lastSavedRef.current = serialized({
            ...remoteBaseline,
            // Keep the server's version so a legacy record is re-saved.
            version: remote.version,
          });
          baselineSavedRef.current = ![
            remote.customizationSaved,
            remote.chatWidthSaved,
            remote.sentAttachmentsSaved,
            remote.paletteSaved,
            remote.greetingSlothSaved,
            remote.greetingCustomSaved,
          ].includes(false);
        } else {
          const rawProfile = profileSnapshot();
          const nextProfile = normalizeProfile(rawProfile);
          if (!sameProfile(rawProfile, nextProfile)) {
            useUserProfileStore.setState(nextProfile);
          }
          const nextTheme = latestThemeRef.current;
          const nextPalette = latestPaletteRef.current;
          const nextCustomization =
            useAppearanceCustomStore.getState().customization;
          const nextLanguage = getLocalePreference();
          const nextPayload = payload(
            nextProfile,
            nextTheme,
            nextPalette,
            nextCustomization,
            nextLanguage,
          );
          const nextSerialized = serialized(nextPayload);
          if (
            hasLocalSettings(
              nextProfile,
              nextTheme,
              nextPalette,
              nextCustomization,
              nextLanguage,
            )
          ) {
            try {
              const edits = editsRef.current;
              await savePersonalization(nextPayload);
              lastSavedRef.current = nextSerialized;
              if (editsRef.current === edits && !switchedAccount()) {
                forgetUnsent();
              }
            } catch {
              lastSavedRef.current = "";
            }
          } else {
            lastSavedRef.current = nextSerialized;
            baselineSavedRef.current = false;
          }
        }
        if (!cancelled && authGenerationRef.current === generation) {
          finishHydration();
        }
      } catch {
        if (!cancelled && authGenerationRef.current === generation) {
          lastSavedRef.current = "";
        }
      }
    })();
    return () => {
      cancelled = true;
      localeHydrationController.abort();
      window.clearTimeout(retryTimerRef.current);
    };
  }, [enabled, forgetUnsent, noteEdits, rememberUnsent, switchedAccount]);

  useEffect(() => {
    if (!enabled) return;
    const sendBeforeClosing = () => {
      noteEdits();
      if (unsentRef.current.size > 0) pushNow(true);
    };
    const onVisibilityChange = () => {
      if (document.visibilityState === "hidden") sendBeforeClosing();
    };
    window.addEventListener("pagehide", sendBeforeClosing);
    document.addEventListener("visibilitychange", onVisibilityChange);
    return () => {
      window.removeEventListener("pagehide", sendBeforeClosing);
      document.removeEventListener("visibilitychange", onVisibilityChange);
    };
  }, [enabled, noteEdits, pushNow]);

  useEffect(() => {
    if (!enabled) return;
    noteEdits();
    if (hydratedGeneration !== authGenerationRef.current) return;
    const id = window.setTimeout(() => pushNow(), PUSH_DEBOUNCE_MS);
    return () => window.clearTimeout(id);
  }, [
    enabled,
    hydratedGeneration,
    displayName,
    nickname,
    avatarDataUrl,
    avatarShape,
    showGreetingSloth,
    greetingStyle,
    greetingIcon,
    greetingIconDataUrl,
    greetingText,
    greetingImageDataUrl,
    theme,
    palette,
    restorePalette,
    customization,
    language,
    noteEdits,
    pushNow,
  ]);
}
