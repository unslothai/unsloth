// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { useAui } from "@assistant-ui/react";
import { useCallback } from "react";
import { toast } from "sonner";
import { translate, useT } from "@/i18n";
import { ClawApiError, sendClawMessage } from "./api";
import { CLAW_MAX_FILES } from "./claw-attachments";
import { isClawCommand, isHelpCommand } from "./commands";
import { useClawThread } from "./claw-thread-context";
import { useClawStore } from "./store";

/** The composer's Send in a claw thread: the message (or slash command) goes to the claw, which
 * answers it in its own queue and lane, as a Telegram message would be. Null elsewhere. */
export function useClawComposerSubmit(): (() => void) | null {
  const thread = useClawThread();
  const aui = useAui();
  const name = thread?.name;
  const submit = useCallback(() => {
    const composer = aui.composer();
    const state = composer.getState();
    const text = state.text;
    const files = state.attachments
      .map((attachment) => attachment.file)
      .filter((file): file is File => file instanceof File);
    if (!text.trim() && files.length === 0) return;
    if (files.length > CLAW_MAX_FILES) {
      toast.error(translate("claw.composer.tooManyFiles", { count: CLAW_MAX_FILES }));
      return;
    }
    const clientId = crypto.randomUUID();
    const store = useClawStore.getState();
    const command = isClawCommand(text, files.length);
    composer.setText("");
    void composer.clearAttachments();
    // A new message moves on from the last command's answer.
    store.clearCards();
    if (command && isHelpCommand(text)) {
      // The window has the list, translated, with what each command does: nothing to send.
      store.addCard({ text: "", markdown: false, kind: "help" });
      return;
    }
    if (!command) {
      store.addPending({
        clientId,
        text,
        files: files.length,
        inboundId: null,
        at: Date.now(),
        // Behind a running reply it waits; else the conversation shows it at once.
        queued: store.status?.turn.active === true,
        saved: false,
      });
      // Chat's toast for a send while the model loads; the header's status line keeps saying so.
      if (store.status?.model.state === "loading") toast.info("Waiting for model to finish loading…");
    }
    sendClawMessage(clientId, text, files).then(
      (result) => {
        if (result.command) {
          if (result.reply) {
            store.addCard({ text: result.reply, markdown: result.markdown, kind: "reply" });
          }
          return;
        }
        useClawStore.getState().resolvePending(clientId, result.inbound_id ?? null);
      },
      (error: unknown) => {
        useClawStore.getState().dropPending(clientId);
        // Give the draft back, so nothing typed or attached is lost.
        if (!aui.composer().getState().text) composer.setText(text);
        for (const file of files) void composer.addAttachment(file);
        const message = error instanceof ClawApiError ? error.message : String(error);
        toast.error(
          translate("claw.composer.sendFailed", { name: name || translate("claw.defaultName") }),
          { description: message },
        );
      },
    );
  }, [aui, name]);
  return thread && thread.current && !thread.readOnly ? submit : null;
}

/** "Message Jarvis, or type / for commands" in the claw's current conversation. */
export function useClawComposerPlaceholder(): string | null {
  const thread = useClawThread();
  const t = useT();
  return thread ? t("claw.composer.placeholder", { name: thread.name }) : null;
}

/** Whether the claw is answering now (Stop is offered beside Send). */
export function useClawTurnActive(): boolean {
  const thread = useClawThread();
  const active = useClawStore((state) => state.status?.turn.active ?? false);
  return Boolean(thread) && active;
}
