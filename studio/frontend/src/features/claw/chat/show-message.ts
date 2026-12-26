// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { requestJumpToMessage } from "@/components/assistant-ui/message-jump";
import { isMobileViewport } from "@/hooks/use-mobile";
import { useClawStore } from "../store";

const FLASH_MS = 1800;
const LOAD_MS = 8000;
const CONTENT = ".aui-user-message-content, .aui-assistant-message-content";

let searches = 0;

const inView = (selector: string): HTMLElement[] =>
  [...document.querySelectorAll<HTMLElement>(`.aui-thread-viewport ${selector}`)].filter((element) => element.offsetParent);

function flash(message: HTMLElement): void {
  const bubbles = message.querySelectorAll<HTMLElement>("[data-claw-bubble]");
  const targets = bubbles.length ? bubbles : message.querySelectorAll<HTMLElement>(CONTENT);
  const line = (color: string) => ({ outline: `2px solid ${color}`, outlineOffset: bubbles.length ? "2px" : "6px" });
  for (const target of targets) {
    target.animate([line("var(--primary)"), { ...line("var(--primary)"), offset: 0.6 }, line("transparent")], {
      duration: FLASH_MS,
    });
  }
}

export function uncoverChat(): void {
  if (isMobileViewport()) useClawStore.setState({ phonePanelOpen: false });
}

export function showMessage(id: string): void {
  uncoverChat();
  requestJumpToMessage(id);
  const search = ++searches;
  const until = performance.now() + LOAD_MS;
  let missed = false;
  const find = () => {
    if (search !== searches) return;
    const [message] = inView(`[data-message-id="${CSS.escape(id)}"]`);
    if (message) {
      if (missed) requestJumpToMessage(id);
      flash(message);
    } else if (performance.now() < until) {
      missed = true;
      requestAnimationFrame(find);
    }
  };
  requestAnimationFrame(find);
}

export function showLastMessage(): void {
  const id = inView("[data-message-id]").at(-1)?.dataset.messageId;
  if (id) showMessage(id);
}
