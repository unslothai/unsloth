// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useNavigate, useRouterState } from "@tanstack/react-router";
import { useEffect, useRef } from "react";
import { translate } from "@/i18n";
import { isTauri } from "@/lib/api-base";
import { notifyNative } from "@/lib/native-notifications";
import { toast } from "@/lib/toast";
import { approvalAction } from "./approval-text";
import { onClawEffect, useClawStore } from "./store";
import { createTellOnce } from "./tell-once";
import type { ClawEvent } from "./types";

function inBackground(): boolean {
  return (
    document.visibilityState !== "visible" ||
    (typeof document.hasFocus === "function" && !document.hasFocus())
  );
}

function notifyDesktop(key: string, title: string, body: string, onClick: () => void): void {
  if (isTauri) {
    void notifyNative({ key, title, body, requestPermission: false });
    return;
  }
  if (!("Notification" in window) || Notification.permission !== "granted") return;
  try {
    const notification = new Notification(title, { body, tag: key });
    notification.onclick = () => {
      window.focus();
      onClick();
      notification.close();
    };
  } catch {
    // Some browsers only allow notifications from a service worker.
  }
}

const eventKey = (event: ClawEvent | null): string => `${event?.seq ?? ""}:${event?.time ?? Date.now()}`;

let once: ReturnType<typeof createTellOnce> | null = null;

function clawName(): string {
  return useClawStore.getState().status?.name || "Slothy";
}

export function ClawNotifier(): null {
  const navigate = useNavigate();
  const pathname = useRouterState({ select: (state) => state.location.pathname });
  const onClaw = useRef(pathname === "/agent");
  useEffect(() => {
    onClaw.current = pathname === "/agent";
  }, [pathname]);

  useEffect(() => {
    const open = () => void navigate({ to: "/agent" });
    once ??= createTellOnce();
    const { tell, settle } = once;
    return onClawEffect((effect, event) => {
      if (effect.kind === "approval") {
        const { approval } = effect;
        if (approval.outcome !== null) return;
        const id = `claw-approval:${approval.key}`;
        tell(id, () => {
          const hidden = inBackground();
          const title = translate("claw.notify.approvalTitle", { name: clawName() });
          const action = approvalAction(approval);
          const body = `${translate(`claw.approvals.action.${action.id}`, action.values)}: ${approval.summary}`;
          if (!onClaw.current || hidden) {
            toast(title, {
              id: `claw-approval-${approval.key}`,
              description: body,
              duration: 15_000,
              action: { label: translate("claw.notify.approvalOpen"), onClick: open },
            });
          }
          if (hidden) notifyDesktop(id, title, body, open);
        });
      } else if (effect.kind === "approvalSettled") {
        settle(`claw-approval:${effect.key}`);
        toast.dismiss(`claw-approval-${effect.key}`);
      } else if (effect.kind === "delivery") {
        if (effect.telegram) return;
        const { source } = effect;
        const id = `claw-delivery:${eventKey(event)}`;
        tell(id, () => {
          if (!inBackground()) return;
          const title =
            source === "training" || source === "research"
              ? clawName()
              : effect.job && source !== "heartbeat"
                ? translate("claw.notify.deliveryTitle", { name: clawName(), job: effect.job })
                : translate("claw.notify.heartbeatTitle", { name: clawName() });
          notifyDesktop(id, title, effect.text.slice(0, 300), open);
        });
      } else if (effect.kind === "turnFinished" && effect.status === "failed") {
        const id = `claw-failed:${eventKey(event)}`;
        tell(id, () => {
          if (!inBackground()) return;
          const title = translate("claw.notify.turnFailedTitle", { name: clawName() });
          notifyDesktop(id, title, translate("claw.notify.turnFailedBody"), open);
        });
      }
    });
  }, [navigate]);
  return null;
}
