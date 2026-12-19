// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";

export const MODEL_PICKER_SIZE_KEY = "unsloth_model_picker_size";

/** Width and height in on-screen px; `null` keeps the panel's own window-relative size. */
export const MODEL_PICKER_SIZE_RANGE = {
  width: { min: 360, max: 1200, step: 10, auto: 520 },
  height: { min: 320, max: 1100, step: 10, auto: 440 },
  scale: { min: 75, max: 150, step: 5, default: 100 },
} as const;

export interface ModelPickerSize {
  width: number | null;
  height: number | null;
  /** Element size, in percent. */
  scale: number;
}

export const DEFAULT_MODEL_PICKER_SIZE: ModelPickerSize = {
  width: null,
  height: null,
  scale: MODEL_PICKER_SIZE_RANGE.scale.default,
};

function inRange(
  value: unknown,
  range: { min: number; max: number; step: number },
): number | null {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    return null;
  }
  const snapped = Math.round(value / range.step) * range.step;
  return Math.min(range.max, Math.max(range.min, snapped));
}

export function normalizeModelPickerSize(raw: unknown): ModelPickerSize {
  const r =
    raw && typeof raw === "object" ? (raw as Record<string, unknown>) : {};
  return {
    width: inRange(r.width, MODEL_PICKER_SIZE_RANGE.width),
    height: inRange(r.height, MODEL_PICKER_SIZE_RANGE.height),
    scale:
      inRange(r.scale, MODEL_PICKER_SIZE_RANGE.scale) ??
      MODEL_PICKER_SIZE_RANGE.scale.default,
  };
}

export function isDefaultModelPickerSize(size: ModelPickerSize): boolean {
  return (
    size.width === null &&
    size.height === null &&
    size.scale === MODEL_PICKER_SIZE_RANGE.scale.default
  );
}

function load(): ModelPickerSize {
  try {
    return normalizeModelPickerSize(
      JSON.parse(localStorage.getItem(MODEL_PICKER_SIZE_KEY) ?? "null"),
    );
  } catch {
    return DEFAULT_MODEL_PICKER_SIZE;
  }
}

function persist(size: ModelPickerSize): void {
  try {
    if (isDefaultModelPickerSize(size)) {
      localStorage.removeItem(MODEL_PICKER_SIZE_KEY);
    } else {
      localStorage.setItem(MODEL_PICKER_SIZE_KEY, JSON.stringify(size));
    }
  } catch {
    // Storage blocked.
  }
}

interface ModelPickerSizeState {
  size: ModelPickerSize;
  patch: (next: Partial<ModelPickerSize>) => void;
  reset: () => void;
}

export const useModelPickerSizeStore = create<ModelPickerSizeState>(
  (set, get) => ({
    size: typeof window === "undefined" ? DEFAULT_MODEL_PICKER_SIZE : load(),
    patch: (next) => {
      const size = normalizeModelPickerSize({ ...get().size, ...next });
      persist(size);
      set({ size });
    },
    reset: () => {
      persist(DEFAULT_MODEL_PICKER_SIZE);
      set({ size: DEFAULT_MODEL_PICKER_SIZE });
    },
  }),
);
