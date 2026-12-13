// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { ElementContent, Root, RootContent } from "hast";
import type { Plugin } from "unified";

const HEADING_TAGS = new Set(["h1", "h2", "h3", "h4", "h5", "h6"]);
// Sanitize puts this in front of every id and name a card writes, as GitHub does.
const ID_PREFIX = "user-content-";
const SETTLE_MS = 1000;
const USER_SCROLL_EVENTS = ["wheel", "touchstart", "keydown", "pointerdown"];

export function readmeSlug(text: string): string {
  return text
    .toLowerCase()
    .replace(/[^\p{L}\p{M}\p{N}\p{Pc} -]/gu, "")
    .replace(/ /g, "-");
}

function textOf(node: ElementContent): string {
  if (node.type === "text") return node.value;
  return node.type === "element" ? node.children.map(textOf).join("") : "";
}

export const rehypeReadmeAnchors: Plugin<[], Root> =
  function rehypeReadmeAnchors() {
    return (tree) => {
      const seen = new Map<string, number>();
      function walk(node: Root | RootContent): void {
        if (node.type === "element") {
          const { properties } = node;
          if (HEADING_TAGS.has(node.tagName) && properties.id == null) {
            const slug = readmeSlug(node.children.map(textOf).join(""));
            let id = slug;
            while (seen.has(id)) {
              const count = (seen.get(slug) ?? 0) + 1;
              seen.set(slug, count);
              id = `${slug}-${count}`;
            }
            seen.set(id, 0);
            properties.id = `${ID_PREFIX}${id}`;
          } else if (
            node.tagName === "a" &&
            properties.href == null &&
            (properties.id ?? properties.name) != null
          ) {
            node.tagName = "span";
            node.properties = { id: properties.id ?? properties.name };
          }
        }
        if ("children" in node) node.children.forEach(walk);
      }
      walk(tree);
    };
  };

function decodeFragment(fragment: string): string {
  try {
    return decodeURIComponent(fragment);
  } catch {
    return fragment;
  }
}

export function scrollToReadmeAnchor(link: Element, href: string): void {
  const readme = link.closest(".hub-readme-prose");
  const anchor = readmeAnchorIds(href)
    .map((id) => readme?.querySelector(`[id="${CSS.escape(id)}"]`))
    .find((element) => element != null);
  if (!readme || !anchor) return;
  for (
    let details = anchor.closest("details");
    details;
    details = details.parentElement?.closest("details") ?? null
  ) {
    details.open = true;
  }
  anchor.scrollIntoView();
  // Code blocks above the target take their real height only once scrolled past.
  const settle = new ResizeObserver(() => anchor.scrollIntoView());
  const done = new AbortController();
  const stop = () => {
    settle.disconnect();
    done.abort();
  };
  settle.observe(readme);
  window.setTimeout(stop, SETTLE_MS);
  for (const type of USER_SCROLL_EVENTS) {
    window.addEventListener(type, stop, {
      capture: true,
      signal: done.signal,
    });
  }
}

export function readmeAnchorIds(href: string): string[] {
  const fragment = decodeFragment(href.slice(1));
  return [
    fragment,
    `${ID_PREFIX}${fragment}`,
    `${ID_PREFIX}${readmeSlug(fragment)}`,
  ];
}
