# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0


"""The frame that a page inside a reply runs in. The page sits in a second frame inside it."""

LIVE_PAGE_FRAME_HTML = """<!doctype html>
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
