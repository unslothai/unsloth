// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { toast } from "@/lib/toast";
import {
  useCallback,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import {
  PresetWriteRefused,
  deleteMediaGenerationPreset,
  getMediaGenerationPresetSettings,
  saveMediaGenerationPresetSettings,
  upsertMediaGenerationPreset,
} from "./api";
import {
  DEFAULT_PRESET_NAME,
  configKey,
  getBuiltinVariantName,
  hydratedParams,
  storeChangedRecipe,
  storedByUntouchedPage,
} from "./preset-policy";
import type {
  MediaGenerationKind,
  MediaGenerationPreset,
  MediaGenerationPresetSettings,
  MediaGenerationPresetState,
} from "./types";

function refusalMessage(error: unknown, fallback: string) {
  return error instanceof PresetWriteRefused ? error.message : fallback;
}

function claimForm(claim: { current: number }) {
  claim.current += 1;
  return claim.current;
}

export interface MediaGenerationPresetsOptions<Params extends object> {
  kind: MediaGenerationKind;
  defaultParams: Params;
  currentParams: Params;
  keptParams?: Params;
  // named: a preset the user picked (false: Default); undefined: the recipe of the last visit.
  applyParams: (params: Params, named?: boolean) => Params;
  normalizeParams?: (params: Params) => unknown;
  // false: reopening loads the active named preset, not unsaved edits.
  restoreWorkingParams?: boolean;
  untouchedIsFresh?: boolean;
  // An unconfirmed pick can temporarily replace the recipe on the form.
  deferRecipeSave?: () => boolean;
}

export function useMediaGenerationPresets<Params extends object>({
  kind,
  defaultParams,
  currentParams,
  keptParams = currentParams,
  applyParams,
  normalizeParams,
  restoreWorkingParams = true,
  untouchedIsFresh = false,
  deferRecipeSave,
}: MediaGenerationPresetsOptions<Params>) {
  const paramsKey = useCallback(
    (params: Params) =>
      configKey(normalizeParams ? normalizeParams(params) : params),
    [normalizeParams],
  );
  const [customPresets, setCustomPresets] = useState<
    MediaGenerationPreset<Params>[]
  >([]);
  const [activePreset, setActivePreset] = useState(DEFAULT_PRESET_NAME);
  const [hydrationSource, setHydrationSource] = useState<
    "pending" | "fresh" | "saved" | "claiming" | "claimed" | "unreadable"
  >("pending");
  // `hydrated` means settled, not that the store was readable.
  const hydrated = hydrationSource !== "pending";
  // Model defaults must not seed over a stored recipe.
  const storedRecipe = hydrationSource === "saved";
  const presetsReady =
    hydrationSource === "fresh" ||
    hydrationSource === "saved" ||
    hydrationSource === "claimed";
  const currentParamsRef = useRef(currentParams);
  const emptyParams = useRef(currentParams);
  const latestSettingsRef = useRef<MediaGenerationPresetState<Params> | null>(
    null,
  );
  const deferredSavedSettingsRef =
    useRef<MediaGenerationPresetSettings<Params> | null>(null);
  const deferredFreshSettingsRef = useRef(false);
  const inflightWriteRef = useRef<Promise<unknown>>(Promise.resolve());
  const baselineParamsRef = useRef(defaultParams);
  const activePresetRef = useRef(activePreset);
  // Bumped by every form takeover so late writes do not move a newer selection.
  const formClaim = useRef(0);
  const committedRecipeClaim = useRef(0);
  const unlistedName = useRef<string | null>(null);
  const defaultParamsRef = useRef(defaultParams);
  const applyParamsRef = useRef(applyParams);
  const paramsKeyRef = useRef(paramsKey);
  const restoreWorkingParamsRef = useRef(restoreWorkingParams);
  useLayoutEffect(() => {
    currentParamsRef.current = currentParams;
    activePresetRef.current = activePreset;
    applyParamsRef.current = applyParams;
    defaultParamsRef.current = defaultParams;
    paramsKeyRef.current = paramsKey;
    restoreWorkingParamsRef.current = restoreWorkingParams;
  }, [
    activePreset,
    applyParams,
    currentParams,
    defaultParams,
    hydrated,
    paramsKey,
    restoreWorkingParams,
  ]);

  const presets = useMemo(
    () => [
      { name: DEFAULT_PRESET_NAME, params: defaultParams },
      ...customPresets,
    ],
    [customPresets, defaultParams],
  );

  const hydrateLocalSettings = useCallback(
    (
      source: "fresh" | "unreadable",
      custom: MediaGenerationPreset<Params>[] = [],
    ) => {
      deferredSavedSettingsRef.current = null;
      deferredFreshSettingsRef.current = false;
      baselineParamsRef.current = defaultParamsRef.current;
      setCustomPresets(custom);
      setActivePreset(DEFAULT_PRESET_NAME);
      if (source === "fresh" && formClaim.current !== 0) {
        const committed = committedRecipeClaim.current === formClaim.current;
        deferredFreshSettingsRef.current = !committed;
        setHydrationSource(committed ? "claimed" : "claiming");
        return;
      }
      setHydrationSource(source);
    },
    [],
  );

  const hydrateSavedSettings = useCallback(
    (settings: MediaGenerationPresetSettings<Params>) => {
      const custom = settings.customPresets ?? [];
      deferredFreshSettingsRef.current = false;
      setCustomPresets(custom);
      // A model pick made mid-request is newer than storage: keep its values, still load presets.
      if (formClaim.current !== 0) {
        const committed = committedRecipeClaim.current === formClaim.current;
        deferredSavedSettingsRef.current = committed ? null : settings;
        setHydrationSource(committed ? "claimed" : "claiming");
        return;
      }
      deferredSavedSettingsRef.current = null;
      const available = new Set([
        DEFAULT_PRESET_NAME,
        ...custom.map((preset) => preset.name),
      ]);
      const selected = available.has(settings.activePreset)
        ? settings.activePreset
        : DEFAULT_PRESET_NAME;
      const currentDefaultParams = baselineParamsRef.current;
      const definition = custom.find((preset) => preset.name === selected) ?? {
        name: DEFAULT_PRESET_NAME,
        params: currentDefaultParams,
      };
      baselineParamsRef.current = definition.params;
      setActivePreset(definition.name);
      const restored = hydratedParams(
        settings.currentParams,
        definition,
        restoreWorkingParamsRef.current,
      );
      if (restored) applyParamsRef.current(restored);
      setHydrationSource("saved");
    },
    [],
  );

  useEffect(() => {
    let cancelled = false;
    getMediaGenerationPresetSettings<Params>(kind)
      .then((settings) => {
        if (cancelled) {
          return;
        }
        if (!settings.saved || (untouchedIsFresh && storedByUntouchedPage(settings, emptyParams.current))) {
          hydrateLocalSettings("fresh", settings.customPresets ?? []);
          return;
        }
        hydrateSavedSettings(settings);
      })
      .catch(() => {
        if (cancelled) {
          return;
        }
        // Never write back over a store this session could not read.
        hydrateLocalSettings("unreadable");
        toast.error(`Could not load ${kind} presets`);
      });
    return () => {
      cancelled = true;
    };
  }, [hydrateLocalSettings, hydrateSavedSettings, kind, untouchedIsFresh]);

  // A failed load gives ownership back unless a newer form action superseded the pick.
  const claimRecipe = useCallback(() => {
    const previousClaim = formClaim.current;
    const previousCommittedClaim = committedRecipeClaim.current;
    const claim = claimForm(formClaim);
    let settled = false;
    const ownsClaim = () => !settled && formClaim.current === claim;
    return {
      commit: () => {
        if (!ownsClaim()) {
          return;
        }
        settled = true;
        committedRecipeClaim.current = claim;
        deferredSavedSettingsRef.current = null;
        deferredFreshSettingsRef.current = false;
        setHydrationSource((source) =>
          source === "claiming" ? "claimed" : source,
        );
      },
      release: () => {
        if (!ownsClaim()) {
          return;
        }
        settled = true;
        committedRecipeClaim.current = previousCommittedClaim;
        formClaim.current = previousClaim;
        if (previousClaim !== 0 && previousCommittedClaim === previousClaim) {
          deferredSavedSettingsRef.current = null;
          deferredFreshSettingsRef.current = false;
          setHydrationSource((source) =>
            source === "claiming" ? "claimed" : source,
          );
          return;
        }
        if (previousClaim !== 0 || !deferredSavedSettingsRef.current) {
          if (previousClaim === 0 && deferredFreshSettingsRef.current) {
            deferredFreshSettingsRef.current = false;
            setHydrationSource("fresh");
          }
          return;
        }
        const deferred = deferredSavedSettingsRef.current;
        deferredSavedSettingsRef.current = null;
        hydrateSavedSettings(deferred);
      },
    };
  }, [hydrateSavedSettings]);

  const formClaimId = useCallback(() => formClaim.current, []);

  const settings = useMemo<MediaGenerationPresetState<Params>>(
    () => ({
      currentParams: keptParams,
      activePreset,
    }),
    [activePreset, keptParams],
  );
  useLayoutEffect(() => {
    // The unload flush must use the same snapshot as the timed save.
    if (!deferRecipeSave?.()) latestSettingsRef.current = settings;
  }, [deferRecipeSave, settings]);

  // One write at a time, or an older snapshot could land last and win.
  const storedRef = useRef<string | null>(null);
  const queueWrite = useCallback(
    (recipe: MediaGenerationPresetState<Params>, send: () => Promise<{ saved: boolean } | void>) => {
      const write = () => storeChangedRecipe(storedRef, recipe, send);
      inflightWriteRef.current = inflightWriteRef.current
        .catch(() => undefined)
        .then(write);
    },
    [],
  );

  useEffect(() => {
    if (!presetsReady || deferRecipeSave?.()) {
      return;
    }
    const timer = window.setTimeout(() => {
      queueWrite(settings, () =>
        saveMediaGenerationPresetSettings(kind, settings).catch(() => {
          toast.error(`Could not save ${kind} presets`);
        }),
      );
    }, 400);
    return () => window.clearTimeout(timer);
  }, [deferRecipeSave, kind, presetsReady, queueWrite, settings]);

  useEffect(() => {
    if (!presetsReady) {
      return;
    }
    const flush = () => {
      const latest = latestSettingsRef.current;
      if (latest) {
        queueWrite(latest, () =>
          saveMediaGenerationPresetSettings(kind, latest, true).catch(
            () => undefined,
          ),
        );
      }
    };
    window.addEventListener("beforeunload", flush);
    return () => {
      window.removeEventListener("beforeunload", flush);
      flush();
    };
  }, [kind, presetsReady, queueWrite]);

  const selectPreset = useCallback(
    (name: string) => {
      if (!presetsReady) {
        return;
      }
      const preset =
        name === DEFAULT_PRESET_NAME
          ? { name, params: defaultParamsRef.current }
          : customPresets.find((candidate) => candidate.name === name);
      if (!preset) {
        return;
      }
      claimForm(formClaim);
      baselineParamsRef.current = applyParamsRef.current(preset.params, name !== DEFAULT_PRESET_NAME);
      setActivePreset(preset.name);
    },
    [customPresets, presetsReady],
  );

  const savePreset = useCallback(
    async (rawName: string): Promise<string | null> => {
      if (!presetsReady) {
        return null;
      }
      const trimmed = rawName.trim();
      if (!trimmed) {
        toast.error("Enter a preset name");
        return null;
      }
      const usedNames = new Set([
        DEFAULT_PRESET_NAME,
        ...customPresets.map((preset) => preset.name),
      ]);
      let name =
        trimmed === DEFAULT_PRESET_NAME
          ? getBuiltinVariantName(usedNames)
          : trimmed;
      const overwriting = customPresets.some((preset) => preset.name === name);
      if (!overwriting && customPresets.length >= 100) {
        toast.error("Delete a preset before saving another one");
        return null;
      }
      const preset: MediaGenerationPreset<Params> = {
        name,
        params: currentParamsRef.current,
      };
      const replacing = overwriting || unlistedName.current === name;
      unlistedName.current = null;
      const previousClaim = formClaim.current;
      const claim = claimForm(formClaim);
      try {
        const copy = trimmed === DEFAULT_PRESET_NAME;
        const saved = await upsertMediaGenerationPreset(kind, preset, copy, !copy && !replacing);
        if (saved.name) {
          name = saved.name;
          preset.name = name;
        }
      } catch (error) {
        // A refused write took nothing over, so release its claim.
        if (formClaim.current === claim) formClaim.current = previousClaim;
        toast.error(refusalMessage(error, `Could not save ${kind} preset`));
        if (error instanceof PresetWriteRefused) {
          const stored = await getMediaGenerationPresetSettings<Params>(kind).catch(() => null);
          const listed = stored?.customPresets;
          if (listed) {
            setCustomPresets(listed);
            if (listed.length < 100 && !listed.some((row) => row.name === name)) unlistedName.current = name;
          }
        }
        return null;
      }
      setCustomPresets((current) => [
        ...current.filter((candidate) => candidate.name !== name),
        preset,
      ]);
      if (formClaim.current !== claim) {
        return name;
      }
      baselineParamsRef.current = preset.params;
      setActivePreset(name);
      return name;
    },
    [customPresets, kind, presetsReady],
  );

  // Form values reset to defaults only if this delete still owns the form.
  const restoreDefaultAfterDelete = useCallback(
    (paramsBeforeDelete: Params, ownsForm: boolean) => {
      const formUnchanged =
        ownsForm &&
        paramsKeyRef.current(currentParamsRef.current) ===
          paramsKeyRef.current(paramsBeforeDelete);
      baselineParamsRef.current = formUnchanged
        ? applyParamsRef.current(defaultParamsRef.current, false)
        : defaultParamsRef.current;
      setActivePreset(DEFAULT_PRESET_NAME);
    },
    [],
  );

  const deletePreset = useCallback(async (): Promise<boolean> => {
    if (!presetsReady || activePreset === DEFAULT_PRESET_NAME) {
      return false;
    }
    if (!customPresets.some((preset) => preset.name === activePreset)) {
      return false;
    }
    const deletedName = activePreset;
    const paramsBeforeDelete = currentParamsRef.current;
    const previousClaim = formClaim.current;
    const claim = claimForm(formClaim);
    try {
      await deleteMediaGenerationPreset(kind, deletedName);
    } catch (error) {
      if (formClaim.current === claim) formClaim.current = previousClaim;
      toast.error(refusalMessage(error, `Could not delete ${kind} preset`));
      return false;
    }
    setCustomPresets((current) =>
      current.filter((preset) => preset.name !== deletedName),
    );
    restoreDefaultAfterDelete(paramsBeforeDelete, formClaim.current === claim);
    return true;
  }, [
    activePreset,
    customPresets,
    kind,
    presetsReady,
    restoreDefaultAfterDelete,
  ]);

  const activeDefinition =
    activePreset === DEFAULT_PRESET_NAME
      ? { name: DEFAULT_PRESET_NAME, params: defaultParams }
      : customPresets.find((preset) => preset.name === activePreset);
  const hasUnsavedChanges = activeDefinition
    ? paramsKey(currentParams) !== paramsKey(activeDefinition.params)
    : false;

  return {
    activePreset,
    presets,
    hydrated,
    storedRecipe,
    presetsReady,
    claimRecipe,
    formClaimId,
    hasUnsavedChanges,
    selectPreset,
    savePreset,
    deletePreset,
  };
}
