// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { authFetch } from "@/features/auth";
import { readFastApiError } from "@/lib/format-fastapi-error";

import { SettingsRouteAbsentError } from "./settings-route-absent";

const VRAM_BUDGET_EVENT = "unsloth-vram-budget-change";
const VRAM_BUDGET_LOCK_EVENT = "unsloth-vram-budget-lock";

export type VramBudgetSettings = {
  fraction: number;
  isStored: boolean;
  defaultFraction: number;
  minFraction: number;
  maxFraction: number;
  reloadRequired: boolean;
  moeReserveMib: number | null;
};

type ApiVramBudgetSettings = {
  fraction: number;
  // biome-ignore lint/style/useNamingConvention: API schema
  is_stored: boolean;
  // biome-ignore lint/style/useNamingConvention: API schema
  default_fraction: number;
  // biome-ignore lint/style/useNamingConvention: API schema
  min_fraction: number;
  // biome-ignore lint/style/useNamingConvention: API schema
  max_fraction: number;
  // biome-ignore lint/style/useNamingConvention: API schema
  reload_required: boolean;
  // biome-ignore lint/style/useNamingConvention: API schema
  moe_reserve_mib?: number | null;
};

let inFlightVramBudget: Promise<VramBudgetSettings> | null = null;

let stagedVramBudgetFraction: number | null = null;

let stagedVramBudgetSequence = 0;
let retryVramBudgetSequence = -1;

export function stageVramBudgetSave(fraction: number | null) {
  stagedVramBudgetFraction = fraction;
  stagedVramBudgetSequence += 1;
}

export function hasStagedVramBudgetSave() {
  return stagedVramBudgetFraction !== null;
}

export function dropVramBudgetRetry() {
  if (stagedVramBudgetSequence === retryVramBudgetSequence) {
    stagedVramBudgetFraction = null;
  }
}

export function flushVramBudgetSave(): Promise<VramBudgetSettings> | null {
  const fraction = stagedVramBudgetFraction;
  stagedVramBudgetFraction = null;
  return fraction === null ? null : updateVramBudgetSettings(fraction);
}

export function settleVramBudgetSave(): Promise<unknown> | null {
  return (
    flushVramBudgetSave() ??
    (vramBudgetWritesOpen > 0 ? vramBudgetNewestWrite : null)
  );
}

let vramBudgetLocked = false;

export function setVramBudgetLocked(locked: boolean) {
  vramBudgetLocked = locked;
  window.dispatchEvent(
    new CustomEvent(VRAM_BUDGET_LOCK_EVENT, { detail: locked }),
  );
}

export function isVramBudgetLocked() {
  return vramBudgetLocked;
}

export function subscribeVramBudgetLock(listener: (locked: boolean) => void) {
  const handleChange = (event: Event) => {
    listener((event as CustomEvent<boolean>).detail);
  };
  window.addEventListener(VRAM_BUDGET_LOCK_EVENT, handleChange);
  return () => window.removeEventListener(VRAM_BUDGET_LOCK_EVENT, handleChange);
}

export function subscribeVramBudgetSettings(
  listener: (settings: VramBudgetSettings) => void,
) {
  const handleChange = (event: Event) => {
    listener((event as CustomEvent<VramBudgetSettings>).detail);
  };
  window.addEventListener(VRAM_BUDGET_EVENT, handleChange);
  return () => window.removeEventListener(VRAM_BUDGET_EVENT, handleChange);
}

function fromApi(settings: ApiVramBudgetSettings): VramBudgetSettings {
  return {
    fraction: settings.fraction,
    isStored: settings.is_stored,
    defaultFraction: settings.default_fraction,
    minFraction: settings.min_fraction,
    maxFraction: settings.max_fraction,
    reloadRequired: settings.reload_required,
    moeReserveMib: settings.moe_reserve_mib ?? null,
  };
}

function publishVramBudget(settings: VramBudgetSettings) {
  window.dispatchEvent(
    new CustomEvent(VRAM_BUDGET_EVENT, { detail: settings }),
  );
  return settings;
}

async function fetchVramBudgetSettings(): Promise<VramBudgetSettings> {
  const res = await authFetch("/api/settings/vram-budget");
  if (res.status === 404) {
    throw new SettingsRouteAbsentError("/api/settings/vram-budget");
  }
  if (!res.ok) {
    throw new Error(await readFastApiError(res, "Failed to load VRAM budget"));
  }
  return fromApi(await res.json());
}

export async function loadVramBudgetSettings(
  options: { force?: boolean; rethrow?: boolean } = {},
): Promise<VramBudgetSettings | null> {
  const pendingWrites =
    vramBudgetWritesOpen > 0 ? vramBudgetWriteChain : Promise.resolve();
  const generationAtRead = vramBudgetWriteGeneration;
  if (options.force) {
    inFlightVramBudget = null;
  }
  if (!inFlightVramBudget) {
    const read: Promise<VramBudgetSettings> = pendingWrites
      .then(fetchVramBudgetSettings)
      .then((settings) => {
        if (
          inFlightVramBudget !== read ||
          generationAtRead !== vramBudgetWriteGeneration
        ) {
          throw new Error("superseded");
        }
        return publishVramBudget(settings);
      })
      .finally(() => {
        if (inFlightVramBudget === read) {
          inFlightVramBudget = null;
        }
      });
    inFlightVramBudget = read;
  }
  try {
    return await inFlightVramBudget;
  } catch (error) {
    if (options.rethrow) {
      throw error;
    }
    return null;
  }
}

async function putVramBudget(
  fraction: number | null,
): Promise<VramBudgetSettings> {
  const res = await authFetch("/api/settings/vram-budget", {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ fraction }),
  });
  if (!res.ok) {
    throw new Error(
      await readFastApiError(res, "Failed to update VRAM budget"),
    );
  }
  return fromApi(await res.json());
}

let vramBudgetWriteChain: Promise<unknown> = Promise.resolve();
let vramBudgetNewestWrite: Promise<unknown> = Promise.resolve();
let vramBudgetWriteGeneration = 0;
let vramBudgetWritesOpen = 0;

export function updateVramBudgetSettings(
  fraction: number | null,
): Promise<VramBudgetSettings> {
  vramBudgetWriteGeneration += 1;
  const generation = vramBudgetWriteGeneration;
  vramBudgetWritesOpen += 1;
  const write = vramBudgetWriteChain
    .then(
      () => putVramBudget(fraction),
      () => putVramBudget(fraction),
    )
    .finally(() => {
      vramBudgetWritesOpen -= 1;
    });
  vramBudgetWriteChain = write.catch(() => undefined);
  vramBudgetNewestWrite = write;
  return write.then(
    (settings) =>
      generation === vramBudgetWriteGeneration
        ? publishVramBudget(settings)
        : settings,
    (error: unknown) => {
      if (
        generation === vramBudgetWriteGeneration &&
        stagedVramBudgetFraction === null
      ) {
        stageVramBudgetSave(fraction);
        retryVramBudgetSequence = stagedVramBudgetSequence;
      }
      throw error;
    },
  );
}
