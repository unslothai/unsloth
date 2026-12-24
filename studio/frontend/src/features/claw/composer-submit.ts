// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { useAui } from "@assistant-ui/react";
import { useCallback } from "react";
import { toast } from "sonner";
import { useIsMobile } from "@/hooks/use-mobile";
import { translate, useT } from "@/i18n";
import { ClawApiError, sendClawMessage } from "./api";
import { CLAW_MAX_FILES } from "./claw-attachments";
import { isClawCommand, isHelpCommand, isSkillsCommand } from "./commands";
import { useClawThread } from "./claw-thread-context";
import { withReplyQuote } from "./chat/claw-reply";
import { useClawStore } from "./store";

export function useClawComposerSubmit(): (() => void) | null {
  const thread = useClawThread();
  const aui = useAui();
  const name = thread?.name;
  const submit = useCallback(() => {
    const composer = aui.composer();
    const state = composer.getState();
    const typed = state.text;
    const files = state.attachments
      .map((attachment) => attachment.file)
      .filter((file): file is File => file instanceof File);
    if (!typed.trim() && files.length === 0) return;
    if (files.length > CLAW_MAX_FILES) {
      toast.error(
        translate("claw.composer.tooManyFiles", { count: CLAW_MAX_FILES }),
      );
      return;
    }
    const clientId = crypto.randomUUID();
    const store = useClawStore.getState();
    const quote = store.replyQuote;
    const command = isClawCommand(typed, files.length);
    const text = command ? typed : withReplyQuote(quote, typed);
    if (!command && quote) {
      useClawStore.setState({ replyQuote: null });
    }
    composer.setText("");
    void composer.clearAttachments();
    store.clearCards();
    if (command && isHelpCommand(text)) {
      store.addCard({ text: "", markdown: false, kind: "help" });
      return;
    }
    if (command && isSkillsCommand(text)) {
      useClawStore.setState({ skillsOpen: true });
      return;
    }
    if (!command) {
      store.addPending({
        clientId,
        text,
        files: files.length,
        inboundId: null,
        at: Date.now(),
        queued: store.status?.turn.active === true,
        saved: false,
      });
      if (store.status?.model.state === "loading")
        toast.info("Waiting for model to finish loading…");
    }
    sendClawMessage(clientId, text, files).then(
      (result) => {
        if (result.command) {
          if (result.reply) {
            store.addCard({
              text: result.reply,
              markdown: result.markdown,
              kind: "reply",
            });
          }
          return;
        }
        useClawStore
          .getState()
          .resolvePending(clientId, result.inbound_id ?? null);
      },
      (error: unknown) => {
        useClawStore.getState().dropPending(clientId);
        if (!aui.composer().getState().text) composer.setText(typed);
        if (!command && quote) {
          useClawStore.setState({ replyQuote: quote });
        }
        for (const file of files) void composer.addAttachment(file);
        const message =
          error instanceof ClawApiError ? error.message : String(error);
        toast.error(
          translate("claw.composer.sendFailed", {
            name: name || translate("claw.defaultName"),
          }),
          { description: message },
        );
      },
    );
  }, [aui, name]);
  return thread && thread.current && !thread.readOnly ? submit : null;
}

/** Sends the message being edited in its own bubble; null outside the Agent. */
export function useClawEditSubmit(): (() => void) | null {
  const thread = useClawThread();
  const aui = useAui();
  const name = thread?.name;
  const submit = useCallback(() => {
    const composer = aui.composer();
    const { text } = composer.getState();
    if (!text.trim()) return;
    const { id } = aui.message().getState();
    const clientId = crypto.randomUUID();
    const store = useClawStore.getState();
    store.clearCards();
    store.addPending({
      clientId,
      text,
      files: 0,
      inboundId: null,
      at: Date.now(),
      queued: false,
      saved: false,
    });
    // Closed first: the chat does not take the new message in while one is being edited.
    composer.cancel();
    sendClawMessage(clientId, text, [], id).then(
      (result) => {
        if (!result.command) useClawStore.getState().resolvePending(clientId, result.inbound_id ?? null);
      },
      (error: unknown) => {
        useClawStore.getState().dropPending(clientId);
        composer.beginEdit();
        composer.setText(text);
        toast.error(
          translate("claw.composer.sendFailed", { name: name || translate("claw.defaultName") }),
          { description: error instanceof ClawApiError ? error.message : String(error) },
        );
      },
    );
  }, [aui, name]);
  return thread?.current && !thread.readOnly ? submit : null;
}

export function useClawComposerPlaceholder(): string | null {
  const thread = useClawThread();
  const t = useT();
  const mobile = useIsMobile();
  // A phone cuts the longer hint off.
  return thread ? t(mobile ? "claw.composer.ask" : "claw.composer.placeholder", { name: thread.name }) : null;
}

export function useClawTurnActive(): boolean {
  const thread = useClawThread();
  const active = useClawStore((state) => state.status?.turn.active ?? false);
  return Boolean(thread) && active;
}
