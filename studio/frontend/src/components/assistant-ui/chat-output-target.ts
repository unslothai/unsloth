// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

function visible(element: HTMLElement): boolean {
  // A closing collapsible still has a box.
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
  // Edit receipts keep their own jump over a file link.
  if (sandboxPath && !edited) {
    const selector = `[data-chat-sandbox-path="${CSS.escape(sandboxPath)}"]`;
    const toolFile =
      tool &&
      Array.from(tool.querySelectorAll<HTMLElement>(selector)).find(visible);
    if (toolFile) return toolFile;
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
