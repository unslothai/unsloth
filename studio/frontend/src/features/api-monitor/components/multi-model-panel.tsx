// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import { Switch } from "@/components/ui/switch";
import { useIsAccountOwner } from "@/features/auth";
import {
  resyncInferenceStatusAfterKeptModelsUnload,
  useChatRuntimeStore,
} from "@/features/chat";
import {
  enableSwitchingForMultiModel,
  keepsModelsLoaded,
  loadMultiModelMode,
  updateMultiModelMode,
} from "@/features/settings/api/multi-model";
import { ModelAutoSwitchSection } from "@/features/settings/components/model-auto-switch-section";
import {
  CompactRowsContext,
  SettingsRow,
} from "@/features/settings/components/settings-row";
import { ChevronDownStandardIcon } from "@/lib/chevron-icons";
import { cn } from "@/lib/utils";
import { HugeiconsIcon } from "@hugeicons/react";
import { type ReactElement, useEffect, useState } from "react";

const READ_FAILED = "Failed to read the multiple models setting";
const SAVE_FAILED = "Failed to save the multiple models setting";
const PANEL_OPEN_KEY = "unsloth_api_multi_model_panel_open";

// Closed until opened: the switches sit out of the way on the API screen.
function readPanelOpen(): boolean {
  try {
    return window.localStorage.getItem(PANEL_OPEN_KEY) === "1";
  } catch {
    return false;
  }
}

/**
 * The API screen's one-switch version of Settings > Keep multiple models loaded. Off by default.
 * Turning it on also lets requests pick the model, and lists the switching options beneath it.
 */
export function MultiModelPanel(): ReactElement | null {
  const isOwner = useIsAccountOwner();
  const on = useChatRuntimeStore((state) => state.keepModelsLoaded);
  const [ready, setReady] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [panelOpen, setPanelOpen] = useState(readPanelOpen);

  useEffect(() => {
    let cancelled = false;
    loadMultiModelMode(READ_FAILED).then(
      (loaded) => {
        if (cancelled) return;
        useChatRuntimeStore
          .getState()
          .setKeepModelsLoaded(keepsModelsLoaded(loaded));
        setReady(true);
      },
      () => undefined,
    );
    return () => {
      cancelled = true;
    };
  }, []);

  if (!ready) return null;

  if (!isOwner) {
    return on ? null : (
      <p className="py-3 text-ui-12 text-muted-foreground">
        One model at a time
      </p>
    );
  }

  const togglePanel = () => {
    const next = !panelOpen;
    setPanelOpen(next);
    try {
      window.localStorage.setItem(PANEL_OPEN_KEY, next ? "1" : "0");
    } catch {
      // Not persisted; the choice still holds for this visit.
    }
  };

  const toggle = async (next: boolean) => {
    setBusy(true);
    setError(null);
    try {
      // "When they fit" is the safe on: it never evicts a model to make room for another.
      const saved = await updateMultiModelMode(
        next ? "fit" : "off",
        SAVE_FAILED,
      );
      useChatRuntimeStore
        .getState()
        .setKeepModelsLoaded(keepsModelsLoaded(saved));
      if (on && !keepsModelsLoaded(saved)) {
        void resyncInferenceStatusAfterKeptModelsUnload();
      }
      if (!on && keepsModelsLoaded(saved)) {
        await enableSwitchingForMultiModel().catch(() => undefined);
      }
    } catch (saveError) {
      setError(saveError instanceof Error ? saveError.message : SAVE_FAILED);
    } finally {
      setBusy(false);
    }
  };

  // Always shown, so the options can be read before switching on; off, they show but are inert.
  const expander = (
    <Button
      type="button"
      variant="ghost"
      size="icon-xs"
      onClick={togglePanel}
      aria-expanded={panelOpen}
      aria-label="Switching options"
      className="rounded-full text-muted-foreground hover:text-foreground aria-expanded:bg-transparent aria-expanded:hover:bg-muted"
    >
      <HugeiconsIcon
        icon={ChevronDownStandardIcon}
        strokeWidth={1.75}
        className={cn("size-4 transition-transform", !panelOpen && "-rotate-90 rtl:rotate-90")}
      />
    </Button>
  );

  return (
    <CompactRowsContext.Provider value={true}>
      <div className="flex flex-col">
        <SettingsRow
          label="Load multiple models"
          afterHint={expander}
          hint="Keep several models loaded at once. Off: loading a chat, speech, image or video model unloads the other ones."
          below={
            error ? (
              <span
                role="alert"
                className="text-right text-xs text-destructive"
              >
                {error}
              </span>
            ) : null
          }
        >
          <Switch
            checked={on}
            disabled={busy}
            onCheckedChange={(next) => void toggle(next)}
            aria-label="Load multiple models"
          />
        </SettingsRow>
        {panelOpen ? (
          <div className={cn("mb-3 pl-4", !on && "pointer-events-none opacity-50")} inert={!on} aria-disabled={!on}>
            <ModelAutoSwitchSection compact={true} />
          </div>
        ) : null}
      </div>
    </CompactRowsContext.Provider>
  );
}
