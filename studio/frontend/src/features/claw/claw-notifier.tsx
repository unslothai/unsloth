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

// Each approval is announced once, whatever replays or remounts.
const announced = new Set<string>();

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

function clawName(): string {
  return useClawStore.getState().status?.name || "Claw";
}

/** Tells the owner when the claw needs them or has something, away from the Claw window: a toast
 * for an approval, and a desktop notification when Studio is in the background (deliveries only
 * when Telegram did not get them). Renders nothing. */
export function ClawNotifier(): null {
  const navigate = useNavigate();
  const pathname = useRouterState({ select: (state) => state.location.pathname });
  const onClaw = useRef(pathname === "/claw");
  useEffect(() => {
    onClaw.current = pathname === "/claw";
  }, [pathname]);

  useEffect(() => {
    const open = () => void navigate({ to: "/claw" });
    return onClawEffect((effect) => {
      const hidden = inBackground();
      if (effect.kind === "approval") {
        const { approval } = effect;
        if (approval.outcome !== null || announced.has(approval.key)) return;
        announced.add(approval.key);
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
        if (hidden) notifyDesktop(`claw-approval:${approval.key}`, title, body, open);
      } else if (effect.kind === "approvalSettled") {
        toast.dismiss(`claw-approval-${effect.key}`);
      } else if (effect.kind === "delivery") {
        if (!hidden || effect.telegram) return;
        const title = effect.job
          ? translate("claw.notify.deliveryTitle", { name: clawName(), job: effect.job })
          : translate("claw.notify.heartbeatTitle", { name: clawName() });
        notifyDesktop(`claw-delivery:${Date.now()}`, title, effect.text.slice(0, 300), open);
      } else if (effect.kind === "turnFinished" && effect.status === "failed" && hidden) {
        const title = translate("claw.notify.turnFailedTitle", { name: clawName() });
        notifyDesktop(`claw-failed:${Date.now()}`, title, translate("claw.notify.turnFailedBody"), open);
      }
    });
  }, [navigate]);
  return null;
}
