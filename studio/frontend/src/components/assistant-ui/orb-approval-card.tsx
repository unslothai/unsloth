// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import { useChatRuntimeStore } from "@/features/chat/stores/chat-runtime-store";
import { decideToolCall } from "@/features/chat/tool-decision";
import { toolBrief } from "@/features/chat/voice/approval-brief";
import { useT } from "@/i18n";
import { type FC, useState } from "react";

// No Always allow: this line can be a cut-down view of the call, so a lasting grant is made on the chat card.
export const OrbApprovalCard: FC<{ id: string; more: number }> = ({
  id,
  more,
}) => {
  const t = useT();
  const [pending, setPending] = useState(false);
  const [failure, setFailure] = useState<"retry" | "gone" | null>(null);
  const decide = (decision: "allow" | "deny") => {
    setPending(true);
    setFailure(null);
    void decideToolCall(id, decision)
      .then((result) => {
        if (result === "retry" || result === "gone") setFailure(result);
      })
      .finally(() => setPending(false));
  };
  const brief = toolBrief(id);
  // An image share is decided on the chat card, which carries its disclosure.
  const disclosed = useChatRuntimeStore((s) =>
    Boolean(s.toolConfirmations[id]?.imageDisclosure),
  );
  const setVoiceOrbCollapsed = useChatRuntimeStore(
    (s) => s.setVoiceOrbCollapsed,
  );
  return (
    <div
      data-orb-approval
      className="flex w-[min(calc(36rem*var(--ui-space-scale,1)),calc(100vw-2rem))] flex-wrap items-center justify-end gap-x-3 gap-y-2 rounded-2xl border border-[color-mix(in_oklab,var(--foreground)_calc(10%*var(--contrast-edge-gain,1)),transparent)] bg-[color-mix(in_oklab,var(--foreground)_calc(4%*var(--contrast-wash-gain,1)),transparent)] px-4 py-2.5"
    >
      <span className="flex min-w-[calc(12rem*var(--ui-space-scale,1))] flex-1 items-center gap-2">
        <span
          className="min-w-0 truncate text-ui-13 text-trace-foreground"
          title={brief}
        >
          {brief}
        </span>
        {more > 0 ? (
          <span className="shrink-0 text-ui-11 text-muted-foreground">
            {t("orbWidget.more", { n: String(more) })}
          </span>
        ) : null}
      </span>
      <span className="flex shrink-0 items-center gap-2">
        {disclosed ? (
          <Button type="button" size="xs" onClick={() => setVoiceOrbCollapsed(true)}>
            {t("voiceControls.backToChat")}
          </Button>
        ) : (
          <Button type="button" size="xs" disabled={pending} onClick={() => decide("allow")}>
            {t("browser.agent.allow")}
          </Button>
        )}
        <Button
          type="button"
          size="xs"
          variant="destructive"
          disabled={pending}
          onClick={() => decide("deny")}
        >
          {t("browser.agent.deny")}
        </Button>
      </span>
      {failure ? (
        <p role="alert" className="w-full text-right text-ui-12 text-destructive">
          {t(failure === "gone" ? "voiceOrb.approvalGone" : "voiceOrb.approvalRetry")}
        </p>
      ) : null}
    </div>
  );
};
