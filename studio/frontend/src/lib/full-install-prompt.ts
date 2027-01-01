// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";

/** A picked model that only PyTorch runs. `useGguf` picks its GGUF version, if it has one. */
export interface PyTorchModelPick {
  useGguf?: () => void;
}

interface FullInstallPrompt {
  offerable: boolean;
  /** Also true where only training is blocked. */
  offerableForMedia: boolean;
  open: boolean;
  openAfter: string | undefined;
  model: PyTorchModelPick | undefined;
  /** False: what blocks only training does not stop the question. */
  forTraining: boolean;
}

export const useFullInstallPrompt = create<FullInstallPrompt>()(() => ({
  offerable: false,
  offerableForMedia: false,
  open: false,
  openAfter: undefined,
  model: undefined,
  forTraining: true,
}));

export function openFullInstall(openAfter?: string, model?: PyTorchModelPick, forTraining = model === undefined): void {
  useFullInstallPrompt.setState({ open: true, openAfter, model, forTraining });
}

export function closeFullInstall(): void {
  useFullInstallPrompt.setState({ open: false });
}

// core/inference/torch_free.py: every refusal for a missing PyTorch says this.
const MISSING_PYTORCH = /needs PyTorch, which this install does not have/;

export function saysPyTorchIsMissing(text: unknown): boolean {
  return typeof text === "string" && MISSING_PYTORCH.test(text);
}

export function upgradeAction(
  openAfter?: string,
  forTraining = true,
): { label: string; onClick: () => void } | undefined {
  const { offerable, offerableForMedia } = useFullInstallPrompt.getState();
  return (forTraining ? offerable : offerableForMedia)
    ? { label: "Install PyTorch", onClick: () => openFullInstall(openAfter, undefined, forTraining) }
    : undefined;
}
