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
import { useHolidayStore } from "@/features/holiday/holiday-store";
import {
  isColorThemeId,
  isHolidayThemeId,
} from "@/features/settings/lib/color-themes";

const PUSH_DEBOUNCE_MS = 800;

// Version 2 payloads store the language preference ("auto" or a pinned locale). Version 1 always
// serialized the resolved locale, so its "en" is usually the old default rather than an explicit
// pick. Version 3 migrates untouched sidebar layouts to keep Video under More. Version 4 pins Video
// Version 6 shows Appearance in the account menu once.
const PERSONALIZATION_VERSION = 6;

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
  void savePersonalization(sent)
    .then(() => {
      if (authGenerationRef.current === next.generation) {
        lastSavedRef.current = next.serialized;
        baselineSavedRef.current = true;
        savedRevisionRef.current = next.replacedRevision;
      }
    })
    .catch(() => {
      // The write may have committed anyway, so drop its fields from the baseline and the next save re-sends them.
      if (authGenerationRef.current === next.generation && lastSavedRef.current) {
        const fields: Partial<PersonalizationUpdate> = { ...sent };
        delete fields.version;
        lastSavedRef.current = JSON.stringify(
          withoutFields(JSON.parse(lastSavedRef.current), fields),
        );
      }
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

// Send only what changed since the last sync, so the server keeps newer values from other devices.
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
  // A theme import replaces the whole look, including values equal to this window's baseline.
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
  // A holiday palette is only restorable with its target, so the two are sent as one group.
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

// v1 wrote language on every save, so a legacy "en" maps to auto; v2 payloads are trusted verbatim.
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
  const latestCustomizationRef = useRef(customization);
  const latestLanguageRef = useRef(language);
  const lastSavedRef = useRef("");
  const baselineSavedRef = useRef(true);
  const savedRevisionRef = useRef(0);
  const saveInFlightRef = useRef(false);
  const queuedSaveRef = useRef<QueuedSave | null>(null);

  const drainSaveQueue = useCallback(() => {
    drainQueuedSave(
      saveInFlightRef,
      queuedSaveRef,
      authGenerationRef,
      lastSavedRef,
      baselineSavedRef,
      savedRevisionRef,
    );
  }, []);

  useEffect(() => {
    latestThemeRef.current = theme;
  }, [theme]);

  useEffect(() => {
    latestPaletteRef.current = palette;
  }, [palette]);

  useEffect(() => {
    latestCustomizationRef.current = customization;
  }, [customization]);

  useEffect(() => {
    latestLanguageRef.current = language;
  }, [language]);

  useEffect(() => {
    authGenerationRef.current += 1;
    const generation = authGenerationRef.current;
    lastSavedRef.current = "";
    baselineSavedRef.current = true;
    savedRevisionRef.current =
      useAppearanceCustomStore.getState().replacedRevision;
    queuedSaveRef.current = null;
    markPersonalizationHydrated(false);
    if (!enabled) {
      return;
    }
    let cancelled = false;
    const localeHydrationController = new AbortController();
    const customizationBeforeLoad =
      useAppearanceCustomStore.getState().customization;
    void (async () => {
      try {
        const remote = await loadPersonalization();
        if (cancelled) return;
        // Changed while the request was in flight: a newer local edit, which the server must not overwrite.
        const editedDuringLoad =
          useAppearanceCustomStore.getState().customization !==
          customizationBeforeLoad;
        if (remote.saved) {
          // Legacy records return server defaults for missing fields: keep and re-push the local value.
          // A record with <field>Saved=true still wins.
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
          const nextProfile: ProfileSnapshot = {
            displayName: remote.profile.displayName ?? "",
            nickname: remote.profile.nickname ?? "",
            avatarDataUrl: remote.profile.avatarDataUrl ?? null,
            avatarShape:
              remote.profile.avatarShape === "rounded" ? "rounded" : "circle",
            showGreetingSloth: keepLocalGreeting
              ? localGreeting
              : remoteGreeting,
            ...(keepLocalCustomGreeting
              ? customGreeting(localProfile)
              : remoteCustomGreeting),
          };
          const nextTheme = remote.appearance.theme;
          const localPalette = latestPaletteRef.current;
          const remotePalette = isPalette(remote.appearance.palette)
            ? remote.appearance.palette
            : localPalette;
          const keepLocalPalette =
            remote.paletteSaved === false && localPalette !== "standard";
          const nextPalette = keepLocalPalette ? localPalette : remotePalette;
          const storedRemoteCustomization = sanitizeCustomization(
            remote.appearance.customization,
          );
          const remoteCustomization = migrateAppearanceMenuDefault(
            migrateShippedSidebarNavDefault(
              storedRemoteCustomization,
              remote.version,
              5,
            ),
            remote.version,
            6,
          );
          const localCustomization =
            useAppearanceCustomStore.getState().customization;
          const keepLocalCustomization =
            editedDuringLoad ||
            (remote.customizationSaved === false &&
              !isDefaultCustomization(localCustomization));
          const keepLocalChatWidth =
            remote.chatWidthSaved === false ||
            remote.appearance.customization?.chatWidth === undefined;
          const keepLocalSentAttachments =
            remote.sentAttachmentsSaved === false ||
            remote.appearance.customization?.sentAttachments === undefined;
          const nextCustomization = keepLocalCustomization
            ? localCustomization
            : {
                ...remoteCustomization,
                ...(keepLocalChatWidth && {
                  chatWidth: localCustomization.chatWidth,
                }),
                ...(keepLocalSentAttachments && {
                  sentAttachments: localCustomization.sentAttachments,
                }),
              };
          const remoteLanguage = remoteLanguagePreference(
            remote.version,
            remote.appearance.language,
          );
          const nextLanguage = isLocalePreference(remoteLanguage)
            ? remoteLanguage
            : latestLanguageRef.current;
          useUserProfileStore.setState(nextProfile);
          if (nextTheme !== latestThemeRef.current) setTheme(nextTheme);
          // The restore target belongs to the account's palette: adopt it with that palette, so a
          // previous account's value in this browser is never kept or uploaded.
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
            // A previous account's Remove now would strip this account's holiday palette.
            if (isHolidayThemeId(nextPalette)) {
              useHolidayStore.setState({ removedSeason: null });
            }
          }
          if (nextPalette !== latestPaletteRef.current) setPalette(nextPalette);
          if (
            !keepLocalCustomization &&
            JSON.stringify(nextCustomization) !==
              JSON.stringify(latestCustomizationRef.current)
          ) {
            useAppearanceCustomStore.getState().replaceAll(nextCustomization);
            savedRevisionRef.current =
              useAppearanceCustomStore.getState().replacedRevision;
          }
          if (nextLanguage !== latestLanguageRef.current) {
            const localeResult = await setLocale(nextLanguage, {
              signal: localeHydrationController.signal,
              // A failing catalog must not block sync; adopting keeps local equal to server so the push is honest.
              adoptOnFailure: true,
              // A request that never completes must not hold hydration (and all saves) open forever.
              timeoutMs: LOCALE_INITIALIZATION_TIMEOUT_MS,
            });
            if (cancelled) return;
            // "superseded" is not the language in effect, so record no baseline; hydration must still finish.
            if (localeResult === "cancelled") return;
            if (localeResult === "superseded") {
              if (authGenerationRef.current === generation) {
                lastSavedRef.current = "";
                setHydratedGeneration(generation);
                markPersonalizationHydrated(true);
              }
              return;
            }
          }
          // lastSaved records the server's actual values so the push re-uploads preserved local values.
          const remoteBaseline = payload(
            {
              ...nextProfile,
              ...remoteCustomGreeting,
              showGreetingSloth: remoteGreeting,
            },
            nextTheme,
            remotePalette,
            storedRemoteCustomization,
            nextLanguage,
          );
          remoteBaseline.appearance.restorePalette =
            remote.appearance.restorePalette ?? null;
          lastSavedRef.current = serialized({
            ...remoteBaseline,
            // Keep the server's version so a legacy record is re-saved even with a customized layout.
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
          const nextCustomization = latestCustomizationRef.current;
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
              await savePersonalization(nextPayload);
              lastSavedRef.current = nextSerialized;
            } catch {
              lastSavedRef.current = "";
            }
          } else {
            lastSavedRef.current = nextSerialized;
            baselineSavedRef.current = false;
          }
        }
        if (!cancelled && authGenerationRef.current === generation) {
          setHydratedGeneration(generation);
          markPersonalizationHydrated(true);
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
    };
  }, [enabled]);

  useEffect(() => {
    if (!enabled || hydratedGeneration !== authGenerationRef.current) return;
    const current = payload(
      {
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
      },
      theme,
      palette,
      customization,
      language,
    );
    const currentSerialized = serialized(current);
    const replacedRevision =
      useAppearanceCustomStore.getState().replacedRevision;
    if (
      currentSerialized === lastSavedRef.current &&
      replacedRevision === savedRevisionRef.current
    ) {
      return;
    }
    const id = window.setTimeout(() => {
      queuedSaveRef.current = {
        data: current,
        generation: authGenerationRef.current,
        serialized: currentSerialized,
        replacedRevision,
      };
      drainSaveQueue();
    }, PUSH_DEBOUNCE_MS);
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
    drainSaveQueue,
  ]);
}
