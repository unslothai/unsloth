// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { toast } from "@/lib/toast";
import { create } from "zustand";
import { installLatestTransformers } from "../api/transformers-upgrade-api";
import {
  canAutoInstallUpgrade,
  upgradeInstallVersion,
} from "../lib/upgrade-dialog-actions";
import type {
  TransformersUpgradeInfo,
  TransformersUpgradePhase,
} from "../types";

type Resolver = (installed: boolean) => void;

let pendingResolver: Resolver | null = null;

const AUTO_INSTALL_TOAST_ID = "transformers-auto-install";

interface TransformersUpgradeDialogStore {
  open: boolean;
  modelName: string | null;
  upgrade: TransformersUpgradeInfo | null;
  phase: TransformersUpgradePhase;
  errorMessage: string | null;
  autoInstallNotice: string | null;
  installBlocked: boolean;
  trustRemoteCodeFallback: boolean;
  /** Without it, running chats 409 the install. */
  forceCancelActive: boolean;
  installRan: boolean;
  /** Survives resolve; caches key on it. */
  sidecarGeneration: number;
  /** Includes swaps failing after unload: callers must roll back on cancel. */
  serverUnloadedChat: boolean;
  consumeServerUnloadedChat: () => boolean;
  requestConsent: (
    modelName: string,
    upgrade: TransformersUpgradeInfo,
    options?: {
      trustRemoteCodeFallback?: boolean;
      forceCancelActive?: boolean;
    },
  ) => Promise<boolean>;
  install: (options?: { auto?: boolean }) => Promise<void>;
  resolve: (installed: boolean) => void;
}

export const useTransformersUpgradeDialogStore =
  create<TransformersUpgradeDialogStore>()((set, get) => ({
    open: false,
    modelName: null,
    upgrade: null,
    phase: "consent",
    errorMessage: null,
    autoInstallNotice: null,
    installBlocked: false,
    trustRemoteCodeFallback: false,
    forceCancelActive: false,
    installRan: false,
    sidecarGeneration: 0,
    serverUnloadedChat: false,
    requestConsent: (modelName, upgrade, options) =>
      new Promise<boolean>((resolve) => {
        pendingResolver?.(false);
        pendingResolver = resolve;
        const trustRemoteCodeFallback = Boolean(
          options?.trustRemoteCodeFallback,
        );
        const auto = canAutoInstallUpgrade(upgrade, trustRemoteCodeFallback);
        set({
          open: !auto,
          modelName,
          upgrade,
          phase: "consent",
          errorMessage: null,
          autoInstallNotice: null,
          installBlocked: false,
          trustRemoteCodeFallback,
          forceCancelActive: Boolean(options?.forceCancelActive),
          installRan: false,
        });
        if (auto) void get().install({ auto: true });
      }),
    consumeServerUnloadedChat: () => {
      const value = get().serverUnloadedChat;
      if (value) set({ serverUnloadedChat: false });
      return value;
    },
    install: async (options) => {
      const auto = Boolean(options?.auto);
      const { upgrade, phase, forceCancelActive, installBlocked } = get();
      const version = upgradeInstallVersion(upgrade);
      if (!version || phase === "installing" || installBlocked) return;
      const requestResolver = pendingResolver;
      set({ phase: "installing", errorMessage: null });
      if (auto) {
        toast.loading(`Updating transformers to ${version}`, {
          id: AUTO_INSTALL_TOAST_ID,
          description:
            "This model needs a newer transformers. Installing the PyPI release after a package scan.",
        });
      }
      const current = () => pendingResolver === requestResolver;
      const fail = (state: Partial<TransformersUpgradeDialogStore>) => {
        if (auto) toast.dismiss(AUTO_INSTALL_TOAST_ID);
        if (current()) set({ open: true, phase: "error", ...state });
      };
      let result: Awaited<ReturnType<typeof installLatestTransformers>>;
      try {
        result = await installLatestTransformers(
          version,
          forceCancelActive,
          auto,
        );
        // Latch first: a superseded install may still have unloaded chat.
        if (result.model_unloaded) {
          set({ serverUnloadedChat: true });
        }
      } catch (error) {
        fail({
          errorMessage:
            error instanceof Error && error.message
              ? error.message
              : "Failed to install transformers.",
        });
        return;
      }
      if (result.success) {
        if (auto) {
          toast.success(`Updated transformers to ${version}`, {
            id: AUTO_INSTALL_TOAST_ID,
            description: undefined,
          });
        }
        if (current()) {
          // Never reset serverUnloadedChat here: a retry after unload reports false.
          set({
            installRan: true,
            sidecarGeneration: get().sidecarGeneration + 1,
          });
          get().resolve(true);
        }
        return;
      }
      if (result.requires_consent) {
        if (auto) toast.dismiss(AUTO_INSTALL_TOAST_ID);
        if (current()) {
          set({
            open: true,
            phase: "consent",
            autoInstallNotice:
              result.message ||
              "Automatic install skipped: the release could not be scanned.",
          });
        }
        return;
      }
      const latest = get().upgrade;
      fail({
        errorMessage: result.message || "Failed to install transformers.",
        serverUnloadedChat:
          get().serverUnloadedChat || Boolean(result.model_unloaded),
        installBlocked: result.scan_status === "flagged",
        ...(latest && (result.latest_version || result.latest_main_version)
          ? {
              upgrade: {
                ...latest,
                pypi_version: result.latest_version ?? latest.pypi_version,
                main_version: result.latest_main_version ?? latest.main_version,
              },
            }
          : {}),
      });
    },
    resolve: (installed) => {
      const resolver = pendingResolver;
      pendingResolver = null;
      set({
        open: false,
        modelName: null,
        upgrade: null,
        phase: "consent",
        errorMessage: null,
        autoInstallNotice: null,
        installBlocked: false,
        trustRemoteCodeFallback: false,
        forceCancelActive: false,
      });
      resolver?.(installed);
    },
  }));
