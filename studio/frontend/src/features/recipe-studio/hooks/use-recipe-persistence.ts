// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  BROWSER_ACCOUNT_KEY,
  accountTransitionPending,
  sameBrowserAccount,
} from "@/lib/account-transition";
import { useTimeFormat } from "@/lib/time-format";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useCopyFeedback } from "@/hooks/use-copy-feedback";
import { toastError, toastSuccess } from "@/shared/toast";
import { normalizeNonEmptyName } from "@/utils";
import { removeUnstructuredBlock } from "../api";
import {
  buildSignature,
  formatSavedLabel,
} from "../executions/execution-helpers";
import { useRecipeStudioStore } from "../stores/recipe-studio";
import { importRecipePayload, type RecipeSnapshot } from "../utils/import";
import type { RecipePayloadResult } from "../utils/payload/types";
import { recipeForSharing } from "../utils/share-recipe";

type SaveTone = "success" | "error";

type PersistRecipeFn = (input: {
  id: string | null;
  name: string;
  payload: RecipePayloadResult["payload"];
  keepalive?: boolean;
  recover?: boolean;
}) => Promise<{
  id: string;
  updatedAt: number;
}>;

type UseRecipePersistenceParams = {
  recipeId: string;
  initialRecipeName: string;
  initialPayload: RecipePayloadResult["payload"];
  initialSavedAt: number;
  payloadResult: RecipePayloadResult;
  onPersistRecipe: PersistRecipeFn;
  resetRecipe: () => void;
  loadRecipe: (snapshot: RecipeSnapshot) => void;
  getCurrentPayloadFromStore: () => RecipePayloadResult["payload"];
};

type UseRecipePersistenceResult = {
  initialRecipeReady: boolean;
  loadError: string | null;
  workflowName: string;
  setWorkflowName: (value: string) => void;
  saveLoading: boolean;
  saveTone: SaveTone;
  savedAtLabel: string;
  copied: boolean;
  importOpen: boolean;
  setImportOpen: (open: boolean) => void;
  currentSignature: string;
  persistRecipe: () => Promise<void>;
  copyRecipe: () => Promise<void>;
  importRecipe: (value: string) => string | null;
};

// Delete upload dirs only after the saved recipe drops them.
function drainQueuedUploadCleanups(
  savedPayload: RecipePayloadResult["payload"],
  // A late save drains only what was queued before close.
  pending: readonly string[] = useRecipeStudioStore.getState().pendingUploadCleanups,
): void {
  if (pending.length === 0) {
    return;
  }
  const ui =
    savedPayload && typeof savedPayload === "object"
      ? (savedPayload as { ui?: Record<string, unknown> }).ui
      : undefined;
  const savedUid =
    ui && typeof ui.unstructured_upload_uid === "string"
      ? ui.unstructured_upload_uid
      : "";
  const ready = pending.filter((uid) => uid !== savedUid);
  if (ready.length === 0) {
    return;
  }
  for (const uid of ready) {
    void removeUnstructuredBlock(uid)
      .then(() => {
        useRecipeStudioStore.setState((state) => ({
          pendingUploadCleanups: state.pendingUploadCleanups.filter(
            (pendingUid) => pendingUid !== uid,
          ),
        }));
      })
      .catch((error) => {
        console.warn("Failed to clean up uploaded documents:", error);
      });
  }
}

export function useRecipePersistence({
  recipeId,
  initialRecipeName,
  initialPayload,
  initialSavedAt,
  payloadResult,
  onPersistRecipe,
  resetRecipe,
  loadRecipe,
  getCurrentPayloadFromStore,
}: UseRecipePersistenceParams): UseRecipePersistenceResult {
  const [initialRecipeReady, setInitialRecipeReady] = useState(false);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [workflowName, setWorkflowName] = useState("Unnamed");
  const [lastSavedAt, setLastSavedAt] = useState<number | null>(null);
  const [savedSignature, setSavedSignature] = useState("");
  const [failedSignature, setFailedSignature] = useState<string | null>(null);
  const [saveLoading, setSaveLoading] = useState(false);
  const { copied, copy } = useCopyFeedback();
  const [importOpen, setImportOpen] = useState(false);

  const normalizedWorkflowName = useMemo(
    () => normalizeNonEmptyName(workflowName, "Unnamed"),
    [workflowName],
  );
  const currentPayload = payloadResult.payload;
  const currentSignature = useMemo(
    () => buildSignature(normalizedWorkflowName, currentPayload),
    [currentPayload, normalizedWorkflowName],
  );
  const isDirty =
    savedSignature.length > 0 && currentSignature !== savedSignature;
  const saveTone: SaveTone =
    !isDirty && Boolean(lastSavedAt) ? "success" : "error";
  const savedAtLabel = formatSavedLabel(lastSavedAt);
  useTimeFormat();

  useEffect(() => {
    setInitialRecipeReady(false);
    const nextName = normalizeNonEmptyName(initialRecipeName, "Unnamed");
    resetRecipe();
    setWorkflowName(nextName);
    setLastSavedAt(initialSavedAt);

    const parsed = importRecipePayload(JSON.stringify(initialPayload), {
      preserveUnstructuredUploads: true,
      saved: true,
    });
    if (!parsed.snapshot) {
      // Not ready, so nothing is saved over a recipe that did not open.
      const message = parsed.errors[0] ?? "Invalid payload.";
      console.error("Failed to load recipe payload.", parsed.errors);
      setSavedSignature("");
      setLoadError(message);
      toastError("Could not open recipe", message);
      return;
    }
    setLoadError(null);
    loadRecipe(parsed.snapshot);

    const payload = getCurrentPayloadFromStore();
    setSavedSignature(buildSignature(nextName, payload));
    setInitialRecipeReady(true);
  }, [
    getCurrentPayloadFromStore,
    initialPayload,
    initialRecipeName,
    initialSavedAt,
    loadRecipe,
    recipeId,
    resetRecipe,
  ]);

  const latest = useRef({
    ready: false,
    recipeId,
    onPersistRecipe,
    name: normalizedWorkflowName,
    payload: currentPayload,
    signature: currentSignature,
  });
  useEffect(() => {
    latest.current = {
      ready: initialRecipeReady,
      recipeId,
      onPersistRecipe,
      name: normalizedWorkflowName,
      payload: currentPayload,
      signature: currentSignature,
    };
  });
  const savedRef = useRef({
    saved: "",
    failed: null as string | null,
    seq: 0,
    applied: 0,
    outstanding: 0,
    uncertain: false,
  });
  const inFlight = useRef<{ signature: string; done: Promise<void> } | null>(
    null,
  );
  const closedQueue = useRef<readonly string[] | null>(null);

  useEffect(() => {
    savedRef.current.saved = savedSignature;
  }, [savedSignature]);

  const runSave = useCallback(
    (
      name: string,
      payload: RecipePayloadResult["payload"],
      signature: string,
      keepalive: boolean,
      recover = keepalive,
    ): Promise<void> => {
      const { recipeId: id, onPersistRecipe: persist } = latest.current;
      const seq = ++savedRef.current.seq;
      savedRef.current.outstanding += 1;
      setSaveLoading(true);
      const done: Promise<void> = persist({ id, name, payload, keepalive, recover })
        .then(
          (result) => {
            if (seq < savedRef.current.applied) {
              return;
            }
            savedRef.current.applied = seq;
            savedRef.current.uncertain = false;
            setLastSavedAt(result.updatedAt);
            savedRef.current.failed = null;
            setFailedSignature(null);
            savedRef.current.saved = signature;
            setSavedSignature(signature);
            // A newer pending save may still reference these uploads.
            if (seq === savedRef.current.seq) {
              drainQueuedUploadCleanups(payload, closedQueue.current ?? undefined);
            }
          },
          (error: unknown) => {
            if (seq < savedRef.current.applied) {
              return;
            }
            console.error("Save recipe failed:", error);
            // An HTTP refusal carries a status; anything else may have landed unseen.
            if (typeof (error as { status?: unknown } | null)?.status !== "number") {
              savedRef.current.uncertain = true;
            }
            savedRef.current.failed = signature;
            setFailedSignature(signature);
            toastError(
              "Save failed",
              error instanceof Error ? error.message : "Could not save recipe.",
            );
          },
        )
        .finally(() => {
          if (inFlight.current?.done === done) inFlight.current = null;
          if (--savedRef.current.outstanding === 0) setSaveLoading(false);
        });
      inFlight.current = { signature, done };
      return done;
    },
    [],
  );

  const persistRecipe = useCallback(async (): Promise<void> => {
    if (!initialRecipeReady || inFlight.current) {
      return;
    }
    const nextName = normalizeNonEmptyName(workflowName, "Unnamed");
    if (nextName !== workflowName) {
      setWorkflowName(nextName);
    }
    await runSave(
      nextName,
      currentPayload,
      buildSignature(nextName, currentPayload),
      false,
    );
  }, [currentPayload, initialRecipeReady, runSave, workflowName]);

  useEffect(() => {
    if (!isDirty || saveLoading || failedSignature === currentSignature) {
      return;
    }
    const timeoutId = window.setTimeout(() => {
      void persistRecipe();
    }, 800);
    return () => window.clearTimeout(timeoutId);
  }, [currentSignature, failedSignature, isDirty, persistRecipe, saveLoading]);

  useEffect(() => {
    // Another tab may switch accounts; its tokens must never carry this account's recipe.
    const account = window.localStorage.getItem(BROWSER_ACCOUNT_KEY);
    closedQueue.current = null;
    const flush = (keepalive: boolean, unloading = keepalive): void => {
      const { ready, name, payload, signature } = latest.current;
      const { saved, failed, uncertain } = savedRef.current;
      const running = inFlight.current;
      const settled = running ? running.signature : saved;
      // After a lost answer the server may hold other content, so resend.
      const current = !uncertain && (signature === settled || signature === failed);
      if (!ready || !saved || current || running?.signature === signature) {
        return;
      }
      if (accountTransitionPending() || !sameBrowserAccount(account)) {
        return;
      }
      // Only an unloading page sends on top of an in-flight save.
      if (running && !unloading) {
        void running.done.then(() => flush(keepalive, false));
        return;
      }
      void runSave(name, payload, signature, keepalive, true);
    };
    // A persisted pagehide may return from the back/forward cache.
    const onPageHide = (event: PageTransitionEvent) => flush(true, !event.persisted);
    const onVisibilityChange = () => {
      if (document.visibilityState === "hidden") flush(true, false);
    };
    window.addEventListener("pagehide", onPageHide);
    document.addEventListener("visibilitychange", onVisibilityChange);
    return () => {
      window.removeEventListener("pagehide", onPageHide);
      document.removeEventListener("visibilitychange", onVisibilityChange);
      closedQueue.current = [...useRecipeStudioStore.getState().pendingUploadCleanups];
      flush(false);
    };
  }, [runSave]);

  // Drain even when clean, or a net-zero edit leaks the upload dir.
  useEffect(() => {
    if (!initialRecipeReady || isDirty || saveLoading) {
      return;
    }
    drainQueuedUploadCleanups(currentPayload);
  }, [currentPayload, initialRecipeReady, isDirty, saveLoading]);

  const copyRecipe = useCallback(async (): Promise<void> => {
    try {
      const safePayload = recipeForSharing(payloadResult.payload);
      const ok = await copy(JSON.stringify(safePayload, null, 2));
      if (!ok) {
        throw new Error("Clipboard not available.");
      }
      toastSuccess("👨‍🍳 Recipe copied");
    } catch (error) {
      console.error("Copy failed:", error);
      toastError("Copy failed", "Could not copy payload.");
    }
  }, [copy, payloadResult.payload]);

  const importRecipe = useCallback(
    (value: string): string | null => {
      const result = importRecipePayload(value);
      if (result.errors.length > 0 || !result.snapshot) {
        return result.errors[0] ?? "Invalid payload.";
      }
      loadRecipe(result.snapshot);
      toastSuccess("Recipe imported");
      return null;
    },
    [loadRecipe],
  );

  return {
    initialRecipeReady,
    loadError,
    workflowName,
    setWorkflowName,
    saveLoading,
    saveTone,
    savedAtLabel,
    copied,
    importOpen,
    setImportOpen,
    currentSignature,
    persistRecipe,
    copyRecipe,
    importRecipe,
  };
}
