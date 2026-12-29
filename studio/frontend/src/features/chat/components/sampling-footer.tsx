// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { Button } from "@/components/ui/button";
import type { Checkbox } from "@/components/ui/checkbox";
import { authFetch } from "@/features/auth";
import { type TranslationKey, translate, useT } from "@/i18n";
import { readFastApiError } from "@/lib/format-fastapi-error";
import type { toast } from "@/lib/toast";
import { useEffect, useId, useState } from "react";
import {
  readSavedSampling,
  writeSavedSampling,
} from "../api/model-sampling-defaults-api";
import { readUnloadedRecommendedSampling } from "../api/recommended-sampling";
import {
  type SavedSampling,
  recommendedSampling,
  sameSampling,
  samplingPayload,
  samplingSaveStatus,
} from "../lib/sampling-memory";
import type { modelOnPage } from "../stores/chat-runtime-store";
import type { samplingPlace, threadCapturesSampling, useRunSettingsStore } from "../stores/compare-settings-store";
import type { InferenceStatusResponse } from "../types/api";
import type { InferenceParams } from "../types/runtime";
import type { resolveQwenThinkingParams } from "../utils/qwen-sampling-table";

// Passed in: importing them splits shared modules out of the startup bundle.
type Deps = {
  store: typeof useRunSettingsStore;
  notify: typeof toast;
  Checkbox: typeof Checkbox;
  defaults: InferenceParams;
  qwenThinking: typeof resolveQwenThinkingParams;
  modelOf: typeof modelOnPage;
  chatHoldsSampling: typeof threadCapturesSampling;
  placeOf: typeof samplingPlace;
  readsThinking: (modelId: string) => Promise<boolean | null>;
};

const STATUS_KEYS: Record<string, TranslationKey> = {
  "Saved for this model": "chatExtras.samplingFooter.status.saved",
  "Unsaved changes": "chatExtras.samplingFooter.status.unsaved",
  "Saved settings will be forgotten": "chatExtras.samplingFooter.status.willForget",
};

// Outlives the footer: the panel can be closed and opened again before the load ends.
let waitingSave: { modelId: string; done: Promise<SavedSampling | void> } | null = null;
let pendingReset: Promise<void> | undefined;

export default function SamplingFooter(props: Deps) {
  const modelId = props.store(props.modelOf);
  return <ModelSamplingFooter key={modelId} modelId={modelId} {...props} />;
}

function ModelSamplingFooter({
  modelId,
  store,
  notify,
  Checkbox,
  defaults,
  qwenThinking,
  modelOf,
  chatHoldsSampling,
  placeOf,
  readsThinking,
}: Deps & { modelId: string }) {
  const t = useT();
  const params = store((state) => state.params);
  const remembered = store((state) => (state.rememberParamsPerModel ? state.paramsByModel[modelId] : undefined));
  const loading = modelId !== params.checkpoint;
  const current = samplingPayload(loading ? { ...params, ...remembered } : params);
  const [saved, setSaved] = useState<SavedSampling | null>(null);
  const [remember, setRemember] = useState(false);
  const [busy, setBusy] = useState(false);
  const [saveAfterLoad, setSaveAfterLoad] = useState(waitingSave?.modelId === modelId);
  // Until the first read lands, its older result would overwrite an edit or save.
  const [loaded, setLoaded] = useState(false);
  const rememberId = useId();
  const statusId = useId();

  useEffect(() => {
    const controller = new AbortController();
    const waiting = waitingSave;
    if (waiting?.modelId === modelId) {
      void waiting.done.then((result) => {
        if (controller.signal.aborted || (waitingSave?.modelId === modelId && waitingSave !== waiting)) return;
        setSaveAfterLoad(false);
        if (result) {
          controller.abort();
          setLoaded(true);
          setSaved(result);
          setRemember(true);
        }
      });
    }
    readSavedSampling(modelId, controller.signal)
      .then((value) => {
        if (controller.signal.aborted) return;
        setSaved(value);
        setRemember(value !== null);
      })
      .catch(() => undefined)
      .finally(() => {
        if (!controller.signal.aborted) {
          setLoaded(true);
        }
      });
    return () => controller.abort();
  }, [modelId]);

  const run = <T,>(action: () => Promise<T>) => {
    setBusy(true);
    return action()
      .catch((error: unknown) => {
        notify.error(error instanceof Error ? error.message : String(error));
      })
      .finally(() => setBusy(false));
  };

  const stillOn = () => modelOf(store.getState()) === modelId;

  const whenLoaded = async () => {
    await store.whenIdle();
    return stillOn() && store.getState().params.checkpoint === modelId;
  };

  const save = () =>
    run(async () => {
      const snapshot = store.getState().params;
      const sampling = samplingPayload(snapshot);
      await writeSavedSampling(modelId, sampling);
      if (stillOn()) {
        setSaved(sampling);
      }
      const remembered = {
        temperature: snapshot.temperature,
        topP: snapshot.topP,
        topK: snapshot.topK,
        minP: snapshot.minP,
        minPMode: snapshot.minPMode,
        repetitionPenalty: snapshot.repetitionPenalty,
        presencePenalty: snapshot.presencePenalty,
      };
      // Writing memory sets sliders; skip if one moved mid-save.
      const live = store.getState().params;
      if (
        live.checkpoint === modelId &&
        sameSampling(samplingPayload(live), sampling)
      ) {
        store.getState().setRememberedParamsForModel(modelId, remembered);
      }
      notify.success(translate("chatExtras.samplingFooter.saved"));
      return sampling;
    });

  const readRecommended = async () => {
    const res = await authFetch(
      `/api/inference/status?${new URLSearchParams({ model: modelId })}`,
    );
    if (!res.ok) {
      throw new Error(
        await readFastApiError(
          res,
          translate("chatExtras.samplingFooter.recommendedFailed"),
        ),
      );
    }
    const status = (await res.json()) as InferenceStatusResponse;
    if (!stillOn()) {
      return null;
    }
    const base = recommendedSampling(
      status.inference as Record<string, unknown> | undefined,
      defaults,
    );
    const recommendFor = (reasoningEnabled: boolean) => {
      const qwen = status.supports_reasoning
        ? qwenThinking(
            modelId,
            status.reasoning_always_on === true || reasoningEnabled,
            status.gguf_variant,
          )
        : null;
      return { ...base, ...qwen };
    };
    return { status, recommendFor };
  };

  const forget = () =>
    run(async () => {
      const forgotten = saved;
      store.getState().beginForgetRememberedSampling(modelId);
      await writeSavedSampling(modelId, null);
      if (stillOn()) {
        setSaved(null);
      }
      // The moved-value check needs this account's model memory loaded.
      await store.getState().hydratePersistedSettings().catch(() => undefined);
      store.getState().forgetRememberedSamplingForModel(modelId, forgotten);
      notify.success(translate("chatExtras.samplingFooter.forgotten"));
      const read = forgotten && stillOn() ? await readRecommended() : null;
      // Mid-switch, status still describes the outgoing model.
      if (
        forgotten &&
        read &&
        (read.status.active_model === modelId ||
          read.status.model_identifier === modelId)
      ) {
        await store
          .getState()
          .returnForgottenSamplingToModel(modelId, forgotten, read.recommendFor);
      }
    });

  const reset = () =>
    run(async () => {
      const clicked = placeOf();
      const before = samplingPayload(store.getState().params);
      const read = await readRecommended();
      const state = store.getState();
      if (!read || !samePlace(clicked) || !sameSampling(before, samplingPayload(state.params))) return;
      const recommended = read.recommendFor(state.reasoningEnabled);
      state.setParams({ ...state.params, ...recommended });
      // Release keys, or the next model treats this as the user's pick.
      state.releasePresetEditedKeys(Object.keys(recommended));
    });

  const samePlace = (clicked: ReturnType<typeof samplingPlace>) => {
    const now = placeOf();
    return now.id === clicked.id || !(now.own || clicked.own);
  };

  // What the untouched sliders will show is known only once the model is loaded.
  const saveOnceLoaded = () => {
    const clicked = placeOf();
    setSaveAfterLoad(true);
    const waiting = { modelId, done: finishSave() };
    waitingSave = waiting;
    async function finishSave(): Promise<SavedSampling | void> {
      await store.whenIdle();
      await pendingReset;
      const arrived = await whenLoaded();
      if (waitingSave !== waiting) return;
      try {
        if (arrived && samePlace(clicked)) return await save();
        if (arrived) notify.error(translate("chatExtras.samplingFooter.saveFailed"));
      } finally {
        if (waitingSave === waiting) {
          waitingSave = null;
          setSaveAfterLoad(false);
        }
      }
    }
  };

  const changeRemember = (checked: boolean) => {
    setRemember(checked);
    if (waitingSave?.modelId === modelId) waitingSave = null;
    setSaveAfterLoad(false);
  };

  const resetLoadingModel = async () => {
    const clicked = placeOf();
    const set = await run(async () => {
      const { loadingModelPick, reasoningEnabled } = store.getState();
      const recommended = await readUnloadedRecommendedSampling(modelId, defaults, qwenThinking, {
        reasoningEnabled,
        supportsReasoning: await readsThinking(modelId).catch(() => null),
        variant: loadingModelPick?.ggufVariant,
      });
      if (!stillOn() || !samePlace(clicked) || placeOf().version !== clicked.version) return null;
      const state = store.getState();
      state.setParams({ ...state.params, ...recommended });
      // A slider that already stood there is no edit, but the model may remember another value.
      if (!chatHoldsSampling()) state.setRememberedParamsForModel(modelId, recommended);
      state.releasePresetEditedKeys(Object.keys(recommended));
      return recommended;
    });
    if (!(set && (await whenLoaded()) && samePlace(clicked))) return;
    // Some depend on its thinking mode, known only now. A slider moved since then stays.
    const { params: now } = store.getState();
    if (Object.entries(set).every(([key, value]) => now[key as keyof InferenceParams] === value)) await reset();
  };

  const status = saveAfterLoad ? null : samplingSaveStatus(remember, saved, current);
  const unchanged = saved !== null && sameSampling(saved, current);

  return (
    <div className="flex flex-col gap-3.5 border-t border-[rgb(0_0_0_/_calc(0.13*var(--contrast-edge-gain,1)))] pt-4.75 dark:border-[rgb(255_255_255_/_calc(0.09*var(--contrast-edge-gain,1)))]">
      <div>
        <div className="flex min-w-0 items-center gap-2">
          <Checkbox
            id={rememberId}
            aria-describedby={statusId}
            checked={remember || saveAfterLoad}
            disabled={!loaded}
            onCheckedChange={(checked) => changeRemember(checked === true)}
          />
          <label
            htmlFor={rememberId}
            className="cursor-pointer select-none truncate text-ui-13 text-foreground"
          >
            {t("chatExtras.samplingFooter.remember")}
          </label>
        </div>
        <p
          id={statusId}
          aria-live="polite"
          data-state={status === "Unsaved changes" ? "dirty" : undefined}
          className="pt-1 pl-6 text-ui-11 leading-snug text-muted-foreground empty:pt-0 data-[state=dirty]:text-amber-600 dark:data-[state=dirty]:text-amber-400"
        >
          {saveAfterLoad ? t("chatExtras.samplingFooter.status.afterLoad") : null}
          {status ? t(STATUS_KEYS[status]) : null}
        </p>
      </div>
      <div className="flex flex-wrap items-center gap-2">
        {!saveAfterLoad && (remember ? !unchanged : saved !== null) && (
          <Button
            type="button"
            variant={remember ? "dark" : "outline"}
            size="sm"
            disabled={!loaded || busy}
            onClick={remember ? (loading ? saveOnceLoaded : save) : forget}
          >
            {t(
              remember
                ? "chatExtras.samplingFooter.saveSettings"
                : "chatExtras.samplingFooter.forgetSettings",
            )}
          </Button>
        )}
        <Button
          type="button"
          variant="outline"
          size="sm"
          className="text-muted-foreground"
          disabled={busy}
          onClick={loading ? () => void (pendingReset = resetLoadingModel()) : reset}
        >
          {t("chatExtras.samplingFooter.reset")}
        </Button>
      </div>
    </div>
  );
}
