// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"use client";

import { apiUrl } from "@/lib/api-base";
import { cn } from "@/lib/utils";
import { hexLuminance } from "../../settings/stores/appearance-custom-store";
import { useEffect, useLayoutEffect, useRef, useState, useSyncExternalStore } from "react";
import type { BuiltPage } from "./build-page";
import { readFrameMessage } from "./frame-message";
import { liveColors, subscribeLiveColors } from "./live-colors";
import { mayAsk } from "./message-box";
import type { ManagedPage, PageView } from "./page-manager";

export function LivePageFrame({
  page,
  frame,
  built,
  ground,
  themed,
  title,
  height,
  animated,
  onAsk,
  onLeave,
}: {
  page: ManagedPage;
  frame: NonNullable<PageView["frame"]>;
  built: BuiltPage | null;
  ground: PageView["ground"];
  themed: boolean;
  title: string;
  height: number | "100%";
  animated: boolean;
  onAsk: (text: string) => void;
  /** The page ended while it had the keyboard. */
  onLeave: () => void;
}) {
  const element = useRef<HTMLIFrameElement>(null);
  const colors = useSyncExternalStore(subscribeLiveColors, liveColors, liveColors);
  const light = built?.light === true;
  const scheme = ground && !themed ? (hexLuminance(ground) < 0.2 ? "dark" : "light") : light ? "light" : colors.scheme;
  const inTheme = scheme === colors.scheme && (scheme === "dark" || !light);
  const theme = inTheme ? colors.page : scheme === "dark" ? colors.dark : colors.white;
  // The page hears of a new theme by message. Until then its frame would show the old one's ground.
  const [frameScheme, setFrameScheme] = useState(scheme);
  useEffect(() => {
    const timer = window.setTimeout(() => setFrameScheme(scheme), 50);
    return () => window.clearTimeout(timer);
  }, [scheme]);
  const leave = useRef(onLeave);
  useLayoutEffect(() => {
    leave.current = onLeave;
  });
  useLayoutEffect(() => {
    const frame = element.current;
    return () => {
      if (document.activeElement === frame) leave.current();
    };
  }, []);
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
        "block border-0 outline-none focus-visible:outline-2 focus-visible:-outline-offset-2 focus-visible:outline-ring",
        // A page keeps 3px at its sides for focus rings. Without a ground of its own, its text still lines up.
        height === "100%" || ground ? "w-full" : "-mx-[3px] w-[calc(100%+6px)]",
        ground && "rounded-xl ring-1 ring-black/10 dark:ring-white/10",
      )}
      // Only with the scheme of its page does a frame let the chat show through. The colour is for the
      // strip that a page keeps free for its scroll bar.
      style={{ height, colorScheme: frameScheme, backgroundColor: ground ?? undefined }}
    />
  );
}
