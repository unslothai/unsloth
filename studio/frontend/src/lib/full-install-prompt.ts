// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";

interface FullInstallPrompt {
  /** This window can add PyTorch: the app that manages the install, or its owner in the web app. */
  offerable: boolean;
  open: boolean;
  /** The page to open once the upgrade has restarted the server. */
  openAfter: string | undefined;
}

export const useFullInstallPrompt = create<FullInstallPrompt>()(() => ({
  offerable: false,
  open: false,
  openAfter: undefined,
}));

export function openFullInstall(openAfter?: string): void {
  useFullInstallPrompt.setState({ open: true, openAfter });
}

export function closeFullInstall(): void {
  useFullInstallPrompt.setState({ open: false });
}

// core/inference/torch_free.py: every refusal for a missing PyTorch says this.
const MISSING_PYTORCH = /needs PyTorch, which this install does not have/;

export function saysPyTorchIsMissing(text: unknown): boolean {
  return typeof text === "string" && MISSING_PYTORCH.test(text);
}

/** The button for a message about something the light install leaves out. */
export function upgradeAction(
  openAfter?: string,
): { label: string; onClick: () => void } | undefined {
  return useFullInstallPrompt.getState().offerable
    ? { label: "Upgrade", onClick: () => openFullInstall(openAfter) }
    : undefined;
}
