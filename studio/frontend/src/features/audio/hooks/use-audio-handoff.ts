// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useEffect, useRef } from "react";
import { translate } from "@/i18n";
import { confirmLinkedModel, modelLinkedFromOutside } from "@/lib/linked-model-arrival";
import { takeMediaPick, useHandedMediaPick } from "@/lib/media-pick-handoff";
import { toast } from "@/lib/toast";
import { useNavigate, useSearch } from "@tanstack/react-router";
import {
  type AudioRouteSearch,
  audioRouteIntent,
  audioWorkflowForPick,
  audioWorkflowUrlAction,
} from "../route-search";
import { useAudioWorkspaceStore } from "../stores/audio-workspace-store";
import {
  type AudioWorkflowId,
  clipWorkflow,
  isAudioWorkflowId,
} from "../workflows";
import { type AudioGalleryClip, getAudioClip } from "../api";
import type { AudioHostState } from "./audio-host-state";
import { type AudioGallery, galleryCache } from "./use-audio-gallery";
import type { AudioModelSlot } from "./use-audio-model-slot";

const NO_AUDIO_SEARCH: AudioRouteSearch = {};

export function useAudioHandoff({
  active,
  busy,
  busyRef,
  handleModelSelect,
  openAddress,
  selectClip,
  onItemOpened,
}: {
  onItemOpened: (clip: AudioGalleryClip) => void;
  openAddress: (workflow: AudioWorkflowId, model?: string, asLeft?: boolean) => boolean;
} & Pick<AudioHostState, "active" | "busy" | "busyRef"> &
  Pick<AudioModelSlot, "handleModelSelect"> &
  Pick<AudioGallery, "selectClip">) {
  const navigateSelf = useNavigate();
  // `strict: false` would read the Hub's ?model= while /audio's guard runs.
  const audioSearch = useSearch({ from: "/audio", shouldThrow: false });
  const routeResolved = audioSearch !== undefined;
  const routeSearch: AudioRouteSearch = audioSearch ?? NO_AUDIO_SEARCH;
  const committedWorkflow = useAudioWorkspaceStore((state) => state.workflow);
  const handledRouteModel = useRef<string | null>(null);
  const lastSyncedWorkflow = useRef<AudioWorkflowId | null>(null);
  // Until a URL write renders, the old URL is not a request.
  const pendingWrite = useRef<{ from: AudioWorkflowId | null } | null>(null);
  useEffect(() => {
    if (!active) {
      lastSyncedWorkflow.current = null;
      pendingWrite.current = null;
      return;
    }
    if (!routeResolved) return;
    const wanted = routeSearch.model;
    if (!wanted) {
      handledRouteModel.current = null;
      const urlWorkflow = audioRouteIntent(routeSearch);
      if (pendingWrite.current !== null) {
        if (urlWorkflow === pendingWrite.current.from) return;
        pendingWrite.current = null;
      }
      const action = audioWorkflowUrlAction({
        urlWorkflow,
        lastSynced: lastSyncedWorkflow.current,
        committed: committedWorkflow,
        hasModel: false,
        hasItem: Boolean(routeSearch.item),
      });
      if (action.kind === "none") {
        if (urlWorkflow === committedWorkflow) {
          lastSyncedWorkflow.current = urlWorkflow;
        }
        return;
      }
      if (action.kind === "intent") {
        const asLeft = isAudioWorkflowId(routeSearch.workflow);
        if (!openAddress(action.workflow, undefined, asLeft)) return;
        lastSyncedWorkflow.current = action.workflow;
        void navigateSelf({
          to: "/audio",
          search: { workflow: action.workflow },
          replace: true,
        });
        return;
      }
      lastSyncedWorkflow.current = action.workflow;
      pendingWrite.current = { from: urlWorkflow };
      void navigateSelf({
        to: "/audio",
        search: (prev) => ({ ...prev, workflow: action.workflow }),
        replace: true,
      });
      return;
    }
    pendingWrite.current = null;
    const key = `${wanted}|${routeSearch.quant ?? ""}|${routeSearch.ggufQuant ?? ""}|${routeSearch.task ?? ""}|${routeSearch.audioType ?? ""}|${routeSearch.loadId ?? ""}|${routeSearch.gguf ? "gguf" : ""}|${routeSearch.workflow ?? ""}`;
    if (handledRouteModel.current === key) return;
    if (busyRef.current !== null) return;
    if (modelLinkedFromOutside(wanted)) {
      handledRouteModel.current = key;
      const linked = {
        ...routeSearch,
        workflow: isAudioWorkflowId(routeSearch.workflow) ? routeSearch.workflow : undefined,
      };
      void navigateSelf({ to: "/audio", search: { workflow: committedWorkflow }, replace: true });
      confirmLinkedModel(wanted, () => void navigateSelf({ to: "/audio", search: linked, replace: true }));
      return;
    }
    // Open the named page first, or a staged or failed load strands the user.
    const routedWorkflow = isAudioWorkflowId(routeSearch.workflow)
      ? routeSearch.workflow
      : audioWorkflowForPick({
          id: wanted,
          task: routeSearch.task,
          audioType: routeSearch.audioType,
        });
    if (
      isAudioWorkflowId(routedWorkflow) &&
      !openAddress(routedWorkflow, wanted)
    ) {
      return;
    }
    handledRouteModel.current = key;
    handleModelSelect(wanted, {
      source: "hub",
      isLora: false,
      ggufFilename: routeSearch.quant ?? undefined,
      ggufVariant: routeSearch.ggufQuant ?? undefined,
      loadId: routeSearch.loadId ?? undefined,
      audioType: routeSearch.audioType ?? undefined,
      isGguf: routeSearch.gguf ?? undefined,
      // Chat-to-Audio routing drops the inventory flag, so stage the exact forwarded GGUF.
      isDownloaded: routeSearch.loadId
        ? true
        : routeSearch.quant
          ? false
          : undefined,
      pipelineTag: routeSearch.task ?? null,
    });
    const settledWorkflow = routedWorkflow ?? committedWorkflow;
    lastSyncedWorkflow.current = settledWorkflow;
    void navigateSelf({
      to: "/audio",
      search: { workflow: settledWorkflow },
      replace: true,
    });
  }, [
    active,
    routeResolved,
    busy,
    committedWorkflow,
    routeSearch.model,
    routeSearch.quant,
    routeSearch.ggufQuant,
    routeSearch.task,
    routeSearch.workflow,
    routeSearch.audioType,
    routeSearch.loadId,
    routeSearch.gguf,
    routeSearch.item,
    handleModelSelect,
    navigateSelf,
    openAddress,
  ]);

  // A model of the person's own, picked on the Hub page.
  const handedPick = useHandedMediaPick("audio");
  useEffect(() => {
    if (!(active && routeResolved && handedPick)) return;
    if (!takeMediaPick(handedPick)) return;
    const { id, meta, audioTools } = handedPick;
    const workflow = audioWorkflowForPick({
      id,
      task: meta.pipelineTag,
      audioType: meta.audioType,
      audioTools,
    });
    if (busyRef.current !== null || (workflow !== null && !openAddress(workflow, id))) {
      toast.info("Audio is busy", {
        description: "Wait until it is done, then choose Run again.",
      });
      return;
    }
    void handleModelSelect(id, meta);
    const settled = workflow ?? committedWorkflow;
    lastSyncedWorkflow.current = settled;
    void navigateSelf({ to: "/audio", search: { workflow: settled }, replace: true });
  }, [
    active,
    routeResolved,
    handedPick,
    busyRef,
    committedWorkflow,
    handleModelSelect,
    navigateSelf,
    openAddress,
  ]);

  // A counter, not cleanup: clearing the query must not cancel its own lookup.
  const routedItem = active ? routeSearch.item : undefined;
  const routedLookup = useRef(0);
  useEffect(() => {
    if (!active) routedLookup.current += 1;
  }, [active]);
  useEffect(() => {
    if (!routedItem) return;
    const lookup = ++routedLookup.current;
    void navigateSelf({
      to: "/audio",
      search: (prev) => ({ ...prev, item: undefined }),
      replace: true,
    });
    const live = () => lookup === routedLookup.current;
    const known = galleryCache.clips.find(({ id }) => id === routedItem);
    void (known ? Promise.resolve(known) : getAudioClip(routedItem))
      .catch(() => null)
      .then((clip) => {
        if (!live()) return;
        if (!clip) {
          toast(translate("library.toast.clipNotFound"), {
            description: translate("library.toast.notFoundDescription"),
          });
          return;
        }
        selectClip(clip.id);
        onItemOpened(clip);
        void navigateSelf({
          to: "/audio",
          search: (prev) => ({ ...prev, workflow: clipWorkflow(clip) }),
          replace: true,
        });
      });
  }, [
    routedItem,
    navigateSelf,
    selectClip,
    onItemOpened,
  ]);

  return {
    navigateSelf,
  };
}
