// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useNavigate } from "@tanstack/react-router";
import { useEffect } from "react";

import { notifyNative } from "@/lib/native-notifications";
import { toast } from "@/lib/toast";
import { onStoryStopped } from "./story-run";
import type { StoryWay } from "./story-stage";

/** Says it when a story stops before its end and its page is closed. */
export function useStoryNews(onPage: boolean, open: (way: StoryWay) => void) {
  const navigate = useNavigate();
  useEffect(() => {
    if (onPage) return;
    return onStoryStopped(({ job, phase, error, failed }) => {
      const title =
        job?.kind === "talk" ? "Your podcast stopped" : "Your story stopped";
      const count = Object.keys(failed).length;
      const why =
        phase !== "trouble"
          ? (error ?? undefined)
          : count === 1
            ? "One line could not be read."
            : `${count} lines could not be read.`;
      toast.error(title, {
        id: "story-stopped",
        description: why,
        action: {
          label: "Open",
          onClick: () => {
            open(job?.kind === "talk" ? "podcast" : "story");
            void navigate({ to: "/audio" });
          },
        },
      });
      void notifyNative({
        key: `story-stopped:${Date.now()}`,
        title,
        body: why ?? "",
        requestPermission: false,
      });
    });
  }, [onPage, open, navigate]);
}
