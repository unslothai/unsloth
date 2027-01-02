// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { type ChatSearch, newChatsStartTemporary, useChatRuntimeStore } from "@/features/chat";
import { usePlatformStore } from "@/config/env";
import { toast } from "@/lib/toast";
import { modelConfigDraftKey } from "../model-config/model-config-draft";
import {
  clearModelConfigHandoff,
  requestModelConfigHandoff,
} from "../model-config/model-config-handoff";
import { isServedByMlx } from "../model-config/per-model-config";
import {
  RunConfigResolutionError,
  resolveCachedRunConfigTarget,
} from "./cached-target";
import { type RunConfigRequest, runConfigInbox } from "./inbox";
import { cancelEditedRunConfigImport } from "./receive-link";
import {
  MLX_MACHINE_ERROR,
  resolveRunConfigTarget,
  runConfigFormatError,
} from "./target";

type PlatformVerdict = Pick<
  ReturnType<typeof usePlatformStore.getState>,
  | "deviceType"
  | "chatOnlyReason"
  | "mlxInference"
  | "fetched"
  | "verdictStale"
  | "detectionDeferred"
  | "deviceTypeReported"
>;

/** null until known. Only a Mac serves MLX, so a reported non-Mac platform answers before detection. */
export function platformServesMlx(platform: PlatformVerdict): boolean | null {
  if (platform.verdictStale) {
    return null;
  }
  if (platform.fetched && !platform.detectionDeferred) {
    return isServedByMlx(
      false,
      platform.deviceType,
      platform.chatOnlyReason,
      platform.mlxInference,
      "auto",
    );
  }
  return platform.deviceTypeReported && platform.deviceType !== "mac"
    ? false
    : null;
}

export type RunConfigNavigation = {
  id: string;
  from: string;
  started: boolean;
};
type LinkContext = {
  pending: RunConfigRequest | null;
  canOpen: boolean;
  settingsHydrated: boolean;
  currentModel: string;
  location: { href: string; pathname: string; searchStr: string };
};

const newChatId = (pending: RunConfigRequest) =>
  pending.newChatId === undefined ? pending.id : pending.newChatId;

function isLive(
  context: LinkContext,
): context is LinkContext & { pending: RunConfigRequest } {
  const { pending } = context;
  return Boolean(
    pending &&
      !pending.draftKey &&
      context.canOpen &&
      context.settingsHydrated &&
      runConfigInbox.getSnapshot() === pending,
  );
}

function isOpenable(
  context: LinkContext,
): context is LinkContext & { pending: RunConfigRequest } {
  return (
    isLive(context) &&
    Boolean(
      context.pending.selectedModel ??
        context.pending.value.model ??
        context.currentModel,
    )
  );
}

function atRunConfigDestination(
  pending: RunConfigRequest,
  location: LinkContext["location"],
): boolean {
  const search = new URLSearchParams(location.searchStr);
  return (
    location.pathname === "/chat" &&
    !search.has("thread") &&
    !search.has("compare") &&
    !search.has("project") &&
    search.get("new") === newChatId(pending)
  );
}

export function navigateRunConfig(
  context: LinkContext & {
    navigation: { current: RunConfigNavigation | null };
    navigate: (options: {
      to: "/chat";
      search: { new?: string };
      replace: boolean;
    }) => Promise<unknown>;
  },
): void {
  if (!isOpenable(context)) {
    return;
  }
  const { pending, location, navigation, navigate } = context;
  const atDestination = atRunConfigDestination(pending, location);
  if (navigation.current?.id === pending.id) {
    if (atDestination) {
      navigation.current.from = location.href;
    } else if (location.href !== navigation.current.from) {
      runConfigInbox.clear(pending.id);
    }
    if (navigation.current.started || !pending.target) {
      return;
    }
  }
  navigation.current = {
    id: pending.id,
    from: location.href,
    started: Boolean(pending.target),
  };
  if (
    !pending.target ||
    atDestination ||
    runConfigInbox.getSnapshot() !== pending
  ) {
    return;
  }
  navigate({
    to: "/chat",
    search: { new: newChatId(pending) ?? undefined },
    replace: pending.replaceHistory === true,
  }).catch(() => {
    if (runConfigInbox.getSnapshot()?.id !== pending.id) {
      return;
    }
    clearModelConfigHandoff(pending.id);
    runConfigInbox.clear(pending.id);
    toast.error("Could not open the model’s run settings.");
  });
}

export function openRunConfigTarget(
  context: LinkContext & {
    chatSearch: ChatSearch | null;
    routeReady: boolean;
    hfToken?: string;
    inventoryVersion: number;
    mlxRefused?: boolean;
  },
): (() => void) | undefined {
  if (
    context.mlxRefused &&
    context.pending &&
    runConfigInbox.getSnapshot() === context.pending
  ) {
    runConfigInbox.clear(context.pending.id);
    toast.error(MLX_MACHINE_ERROR);
    return;
  }
  if (!isOpenable(context)) {
    return;
  }
  const { pending, chatSearch, location, routeReady, hfToken } = context;
  if (pending.target) {
    if (!routeReady || !atRunConfigDestination(pending, location)) {
      return;
    }
    if (pending.newChatId === undefined) {
      const runtime = useChatRuntimeStore.getState();
      runtime.setActiveThreadId(null);
      runtime.setActiveProjectId(null);
      runtime.setIncognito(newChatsStartTemporary());
    }
    runConfigInbox.bind(
      pending.id,
      modelConfigDraftKey(pending.target.id, pending.target.meta.ggufVariant),
    );
    requestModelConfigHandoff({
      requestId: pending.id,
      ...(pending.newChatId !== undefined && { newChatId: pending.newChatId }),
      ...pending.target,
      displayName: pending.target.id,
    });
    return;
  }
  const runtime = useChatRuntimeStore.getState();
  const preserveDraft =
    chatSearch !== null &&
    !chatSearch.thread &&
    !chatSearch.compare &&
    !chatSearch.project;
  const target = resolveRunConfigTarget(
    pending.value,
    runtime,
    pending.selectedModel,
  );
  if (!target) {
    return;
  }
  const formatError = runConfigFormatError(
    pending.value,
    target,
    runtime,
    platformServesMlx(usePlatformStore.getState()) !== false,
  );
  if (formatError) {
    runConfigInbox.clear(pending.id);
    toast.error(formatError);
    return;
  }
  const controller = new AbortController();
  const loadingToast = toast.loading("Resolving shared model…");
  resolveCachedRunConfigTarget(target, {
    hfToken,
    inventoryVersion: context.inventoryVersion,
    signal: controller.signal,
    checkLocalPath: !pending.value.model || Boolean(pending.selectedModel),
  })
    .then((resolved) => {
      if (
        controller.signal.aborted ||
        runConfigInbox.getSnapshot() !== pending
      ) {
        return;
      }
      const key = modelConfigDraftKey(resolved.id, resolved.meta.ggufVariant);
      if (runConfigInbox.wasEdited(key)) {
        cancelEditedRunConfigImport(key);
        return;
      }
      runConfigInbox.submit({
        ...pending,
        target: resolved,
        ...(preserveDraft && { newChatId: chatSearch.new ?? null }),
      });
    })
    .catch((error: unknown) => {
      if (
        controller.signal.aborted ||
        runConfigInbox.getSnapshot() !== pending
      ) {
        return;
      }
      runConfigInbox.clear(pending.id);
      toast.error(
        error instanceof RunConfigResolutionError
          ? error.message
          : "Could not resolve the shared model. Reopen the link to try again.",
      );
    })
    .finally(() => toast.dismiss(loadingToast));
  return () => {
    controller.abort();
    toast.dismiss(loadingToast);
  };
}
