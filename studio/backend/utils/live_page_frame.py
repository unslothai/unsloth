# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0


"""The frame that a page inside a reply runs in, with its policies and headers.

The page sits in a second frame inside it. The policy's ``frame-src 'none'`` keeps that one at its own
address, so a page can't open another program on this computer or the variant with network access."""

from __future__ import annotations

_OFFLINE_CSP = (
    "default-src 'none'; "
    "script-src 'unsafe-inline' 'unsafe-eval' data:; "
    "style-src 'unsafe-inline'; "
    "img-src data: blob:; "
    "font-src data:; "
    "media-src data: blob:; "
    "connect-src 'none'; "
    "frame-src 'none'; "
    "object-src 'none'; "
    "base-uri 'none'; "
    "form-action 'none'; "
    "frame-ancestors {ancestors}; "
    "sandbox allow-scripts allow-forms"
)
_NETWORK_CSP = (
    "default-src http: https: data: blob:; "
    "script-src 'unsafe-inline' 'unsafe-eval' http: https: data: blob:; "
    "script-src-elem 'unsafe-inline' http: https: data: blob:; "
    "style-src 'unsafe-inline' http: https: data: blob:; "
    "style-src-elem 'unsafe-inline' http: https: data: blob:; "
    "img-src http: https: data: blob:; "
    "font-src http: https: data: blob:; "
    "media-src http: https: data: blob:; "
    "connect-src http: https: ws: wss: data: blob:; "
    "worker-src http: https: blob:; "
    "frame-src 'none'; "
    "object-src 'none'; "
    "base-uri 'none'; "
    "form-action 'none'; "
    "frame-ancestors {ancestors}; "
    "sandbox allow-scripts allow-forms"
)

_HTML = """<!doctype html>
<html>
  <head>
    <meta charset="utf-8" />
    <style>
      html, body { margin: 0; height: 100%; overflow: hidden; }
      iframe { display: block; width: 100%; height: 100%; border: 0; }
    </style>
  </head>
  <body>
    <script>
      (() => {
        const studio = parent;
        // All that a page may send. "navigated" is this frame's own.
        const EVENTS = ["loaded", "alive", "height", "ground", "storage", "ask", "error", "blocked"];
        const last = {};
        let page = null;
        const paint = (scheme) => {
          document.documentElement.style.colorScheme = scheme === "dark" ? "dark" : "light";
        };
        const command = (fields) =>
          page?.contentWindow.postMessage({ type: "unsloth:live-command", ...fields }, "*");
        addEventListener("message", ({ source, data }) => {
          if (!data || typeof data !== "object") return;
          if (page && source === page.contentWindow) {
            if (data.type !== "unsloth:live-event" || !EVENTS.includes(data.event)) return;
            // Only after a click or a key in the page. One in Studio's window counts there, but not here.
            if (data.event === "ask" && !navigator.userActivation?.isActive) return;
            studio.postMessage(data, "*");
            return;
          }
          if (source !== studio) return;
          if (data.type === "unsloth:live-command") {
            for (const name of ["theme", "animation"]) {
              if (!(name in data)) continue;
              last[name] = data[name];
              command({ [name]: data[name] });
            }
            if (data.theme) paint(data.theme.scheme);
          } else if (data.type === "unsloth:live-page" && !page && typeof data.html === "string") {
            paint(data.scheme);
            page = document.createElement("iframe");
            page.setAttribute("sandbox", "allow-scripts allow-forms");
            // Again on every load: a page that reloads itself would come back in the old colours, or
            // run while it is hidden.
            page.addEventListener("load", () => {
              for (const name in last) command({ [name]: last[name] });
            });
            page.srcdoc = data.html;
            document.body.append(page);
          }
        });
        document.addEventListener("securitypolicyviolation", (event) => {
          if (event.effectiveDirective !== "frame-src") return;
          studio.postMessage({ type: "unsloth:live-event", event: "navigated", address: event.blockedURI }, "*");
        });
      })();
    </script>
  </body>
</html>"""


def live_page_frame(allow_network: bool, ancestors: str) -> tuple[str, dict[str, str]]:
    """The outer frame of a page and its headers. ``ancestors``: the windows that may hold it."""
    headers = {
        "Cache-Control": "no-store",
        "Content-Security-Policy": (_NETWORK_CSP if allow_network else _OFFLINE_CSP).format(
            ancestors = ancestors
        ),
        "Referrer-Policy": "no-referrer",
        "X-Content-Type-Options": "nosniff",
        # A process of its own in Chromium 137+, so a stuck page doesn't freeze the others. The
        # stricter word blocks scripts and pictures from servers that don't send a matching header.
        "Document-Isolation-Policy": (
            "isolate-and-credentialless" if allow_network else "isolate-and-require-corp"
        ),
    }
    if not allow_network:
        # A CSP does not cover WebRTC. Chromium 152+ closes it on this header.
        headers["Connection-Allowlist"] = "()"
    return _HTML, headers
