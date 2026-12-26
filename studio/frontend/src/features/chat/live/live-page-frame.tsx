// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"use client";

import { apiUrl } from "@/lib/api-base";
import { cn } from "@/lib/utils";
import { hexLuminance } from "../../settings/stores/appearance-custom-store";
import { useEffect, useRef, useSyncExternalStore } from "react";
import type { BuiltPage } from "./build-page";
import { readFrameMessage } from "./frame-message";
import { liveColors, subscribeLiveColors } from "./live-colors";
import { mayAsk } from "./message-box";
import type { ManagedPage, PageView } from "./page-manager";

/** The outer frame of a page. Its key is the id of the start, because every start needs a new frame. */
export function LivePageFrame({
  page,
  frame,
  built,
  ground,
  title,
  height,
  animated,
  onAsk,
}: {
  page: ManagedPage;
  frame: NonNullable<PageView["frame"]>;
  built: BuiltPage | null;
  ground: PageView["ground"];
  title: string;
  height: number | "100%";
  animated: boolean;
  onAsk: (text: string) => void;
}) {
  const element = useRef<HTMLIFrameElement>(null);
  const colors = useSyncExternalStore(subscribeLiveColors, liveColors, liveColors);
  const light = built?.light === true;
  // A page with a background of its own is as dark or light as that, whatever the theme is.
  const scheme = ground ? (hexLuminance(ground) < 0.2 ? "dark" : "light") : light ? "light" : colors.scheme;
  const inTheme = scheme === colors.scheme && (scheme === "dark" || !light);
  const theme = inTheme ? colors.page : scheme === "dark" ? colors.dark : colors.white;
  // The sandbox gives the frame an origin of its own, so only "*" reaches it.
  const post = (message: object) => element.current?.contentWindow?.postMessage(message, "*");
  const give = ({ html, light }: BuiltPage) =>
    post({ type: "unsloth:live-page", html, scheme: light ? "light" : liveColors().scheme });

  useEffect(() => {
    const receive = (event: MessageEvent) => {
      if (event.source !== element.current?.contentWindow || event.origin !== "null") return;
      const { built } = page.view();
      const message = built && readFrameMessage(event.data, built);
      if (!message) return;
      if (message.event !== "ask") page.hear(frame.id, message);
      else if (mayAsk(element.current)) onAsk(message.text);
    };
    window.addEventListener("message", receive);
    return () => window.removeEventListener("message", receive);
  }, [page, frame.id, onAsk]);
  useEffect(() => {
    if (built) post({ type: "unsloth:live-command", theme: { scheme, colors: theme } });
  }, [built, scheme, theme]);
  useEffect(() => {
    if (built) post({ type: "unsloth:live-command", animation: animated ? "on" : "off" });
  }, [built, animated]);

  return (
    <iframe
      ref={element}
      title={title}
      src={apiUrl(`/api/inference/artifact-preview-frame?live=1${frame.network ? "&allow_network=1" : ""}`)}
      sandbox="allow-scripts allow-forms"
      referrerPolicy="no-referrer"
      onLoad={() => page.frameLoaded(frame.id, give)}
      className={cn(
        "block w-full border-0 outline-none focus-visible:outline-2 focus-visible:-outline-offset-2 focus-visible:outline-ring",
        ground && "rounded-xl ring-1 ring-black/10 dark:ring-white/10",
      )}
      // Only with the scheme of its page does a frame let the chat show through. The colour is for the
      // strip that a page keeps free for its scroll bar.
      style={{ height, colorScheme: scheme, backgroundColor: ground ?? undefined }}
    />
  );
}
