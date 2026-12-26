// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export interface ChatTemplateSeedState {
  chatTemplateOverride: string | null;
  loadedChatTemplateOverride: string | null;
}

export type ChatTemplateSeed = Partial<ChatTemplateSeedState>;

/** Blank equals absent: /load normalises "" to null. */
function sameTemplate(a: string | null, b: string | null): boolean {
  return (a?.trim() ? a : null) === (b?.trim() ? b : null);
}

export function resolveChatTemplateSeed(options: {
  incoming: string | null | undefined;
  previous: ChatTemplateSeedState;
  hydratingExistingModel: boolean;
  seedLoadParams: boolean;
}): ChatTemplateSeed {
  const { incoming, previous, hydratingExistingModel, seedLoadParams } =
    options;
  if (incoming === undefined || !seedLoadParams) {
    return {};
  }
  const unseeded =
    previous.loadedChatTemplateOverride === null &&
    previous.chatTemplateOverride === null;
  if (hydratingExistingModel || unseeded) {
    return {
      chatTemplateOverride: incoming,
      loadedChatTemplateOverride: incoming,
    };
  }
  if (sameTemplate(incoming, previous.loadedChatTemplateOverride)) {
    return {};
  }
  const controlIsDirty = !sameTemplate(
    previous.chatTemplateOverride,
    previous.loadedChatTemplateOverride,
  );
  return {
    loadedChatTemplateOverride: incoming,
    ...(controlIsDirty ? {} : { chatTemplateOverride: incoming }),
  };
}
