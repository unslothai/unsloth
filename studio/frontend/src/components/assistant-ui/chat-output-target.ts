// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

function visible(element: HTMLElement): boolean {
  // During the closing animation the contents still have a box, but are being clipped away.
  return (
    element.getClientRects().length > 0 &&
    !element.closest(
      '[data-slot="tool-fallback-content"][data-state="closed"], [data-slot="tool-group-content"][data-state="closed"]',
    )
  );
}

export type ChatOutputLocation = {
  partIndex: number;
  toolCallId?: string;
  edited?: boolean;
};

/** Resolve an output only inside its own rendered assistant message. */
export function findChatOutputTarget(
  message: HTMLElement,
  { partIndex, toolCallId, edited }: ChatOutputLocation,
  sandboxPath?: string,
): HTMLElement | null {
  const tool = toolCallId
    ? message.querySelector<HTMLElement>(
        `[data-chat-tool-call="${CSS.escape(toolCallId)}"]`,
      )
    : null;
  // An edit receipt owns its jump even when the reply also links to the updated file.
  if (sandboxPath && !edited) {
    const selector = `[data-chat-sandbox-path="${CSS.escape(sandboxPath)}"]`;
    const toolFile =
      tool &&
      Array.from(tool.querySelectorAll<HTMLElement>(selector)).find(visible);
    if (toolFile) return toolFile;
    // A reply can also show the same file as a Markdown image or download link.
    const file = Array.from(
      message.querySelectorAll<HTMLElement>(selector),
    ).find(
      (element) =>
        (!toolCallId || !element.closest("[data-chat-tool-call]")) &&
        visible(element),
    );
    if (file) return file;
  }
  if (tool && visible(tool)) {
    const image = tool.querySelector<HTMLElement>("[data-chat-tool-image]");
    return image && visible(image) ? image : tool;
  }
  const imagePart = message.querySelector<HTMLElement>(
    `[data-chat-image-part="${partIndex}"]`,
  );
  if (imagePart && visible(imagePart)) return imagePart;

  // A collapsed group may have unmounted the tool. Scroll to its own trigger.
  const groups = message.querySelectorAll<HTMLElement>(
    "[data-chat-part-start]",
  );
  return (
    Array.from(groups).find(
      (element) =>
        Number(element.dataset.chatPartStart) <= partIndex &&
        partIndex <= Number(element.dataset.chatPartEnd) &&
        visible(element),
    ) ?? null
  );
}
