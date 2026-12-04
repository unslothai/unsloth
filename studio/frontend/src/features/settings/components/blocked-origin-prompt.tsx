// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useIsAccountOwner } from "@/features/auth";
import { toast } from "@/lib/toast";
import { useEffect } from "react";
import { changeCorsOrigins, loadCorsOrigins } from "../api/cors-origins";
import { useSettingsDialogStore } from "../stores/settings-dialog-store";

const POLL_MS = 5000;
const FRESH_SECONDS = 15 * 60;
const toastId = (origin: string) => `cors-blocked:${origin}`;

async function allow(origin: string) {
  try {
    await changeCorsOrigins((current) => ({
      origins: [...new Set([...current.origins, origin])],
      allowLoopback: current.allowLoopback,
    }));
    toast.success(`Allowed ${origin}`, { description: "Try your app again." });
  } catch (cause: unknown) {
    toast.error(
      cause instanceof Error ? cause.message : "Couldn't allow that address.",
    );
  }
}

// The refusal happens in the person's browser, so say so here: one prompt per newly refused page.
export function BlockedOriginPrompt() {
  const isOwner = useIsAccountOwner();

  useEffect(() => {
    if (!isOwner) {
      return;
    }
    const announced = new Map<string, number>();
    let stopped = false;
    let timer: number | undefined;

    const check = async () => {
      if (stopped || document.visibilityState !== "visible") {
        return;
      }
      try {
        const settings = await loadCorsOrigins();
        if (stopped) {
          return;
        }
        if (!settings.restricted) {
          stopped = true;
          return;
        }
        const refused = new Set(settings.blocked.map((item) => item.origin));
        for (const origin of announced.keys()) {
          if (!refused.has(origin)) {
            toast.dismiss(toastId(origin));
            announced.delete(origin);
          }
        }
        const now = Date.now() / 1000;
        // Newest only: a page that cycles through origins must not stack prompts.
        const fresh = settings.blocked.find(
          (item) =>
            now - item.lastSeen < FRESH_SECONDS &&
            (announced.get(item.origin) ?? 0) < item.lastSeen,
        );
        if (fresh) {
          announced.set(fresh.origin, fresh.lastSeen);
          toast("A web page was blocked", {
            id: toastId(fresh.origin),
            className: "toast-action-pair",
            description: `${fresh.origin} tried to call Unsloth. Allow it only if you recognise it.`,
            duration: Number.POSITIVE_INFINITY,
            action: { label: "Allow", onClick: () => void allow(fresh.origin) },
            cancel: {
              label: "Review",
              onClick: () =>
                useSettingsDialogStore.getState().openDialog("remote-lan", {
                  scrollTarget: "remote-lan-cors",
                }),
            },
          });
        }
      } catch {}
    };

    const schedule = () => {
      timer = window.setTimeout(async () => {
        await check();
        if (!stopped) {
          schedule();
        }
      }, POLL_MS);
    };
    const onVisible = () => void check();
    void check();
    schedule();
    window.addEventListener("focus", onVisible);
    document.addEventListener("visibilitychange", onVisible);
    return () => {
      stopped = true;
      window.clearTimeout(timer);
      window.removeEventListener("focus", onVisible);
      document.removeEventListener("visibilitychange", onVisible);
    };
  }, [isOwner]);

  return null;
}
