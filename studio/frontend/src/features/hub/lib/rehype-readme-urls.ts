// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { Root, RootContent } from "hast";
import type { Plugin } from "unified";

const MEDIA_TAGS = new Set(["img", "video", "audio", "source", "track"]);
export const ABSOLUTE_URL_RE =
  /^(?:[a-z][a-z0-9+.-]*:|\/\/|#|data:|mailto:|tel:)/i;
// `/{datasets|spaces}/owner/repo/blob/rev/...` is the HTML file viewer; `resolve` serves the bytes.
const HF_BLOB_PATH_RE = /^(\/(?:datasets\/|spaces\/)?[^/]+\/[^/]+\/)blob\//;
const REPO_RESOLVE_TAIL_RE =
  /\/(?:(?:datasets|spaces)\/)?[^/]+\/[^/]+\/resolve\/[^/]+\/?$/;
const SCHEME_OR_NETWORK_PATH_RE = /^(?:[a-z][a-z0-9+.-]*:|[/\\]{2})/i;
const URL_TAB_NEWLINE_RE = /[\t\n\r]/g;
const HF_HOSTS = new Set(["huggingface.co", "www.huggingface.co", "hf.co"]);

function readmeMountPrefix(base: URL): string {
  const match = REPO_RESOLVE_TAIL_RE.exec(base.pathname);
  return match ? base.pathname.slice(0, match.index) : "";
}

function normalizeUrlProbe(url: string): string {
  let start = 0;
  let end = url.length;
  while (start < end && url.charCodeAt(start) <= 0x20) start += 1;
  while (end > start && url.charCodeAt(end - 1) <= 0x20) end -= 1;
  return url.slice(start, end).replace(URL_TAB_NEWLINE_RE, "");
}

export function resolveReadmeRelativeUrl(url: string, baseUrl: string): URL {
  const base = new URL(baseUrl);
  const prefix = readmeMountPrefix(base);
  const probe = normalizeUrlProbe(url);
  if (!prefix || SCHEME_OR_NETWORK_PATH_RE.test(probe)) {
    return new URL(url, base);
  }
  if (url === prefix || url.startsWith(`${prefix}/`)) {
    const resolved = new URL(url, base.origin);
    if (
      resolved.pathname === prefix ||
      resolved.pathname.startsWith(`${prefix}/`)
    ) {
      return resolved;
    }
    return new URL(
      `${prefix}${resolved.pathname}${resolved.search}${resolved.hash}`,
      base.origin,
    );
  }
  const rawVirtual = base.pathname.slice(prefix.length) || "/";
  const virtualPath = rawVirtual.endsWith("/") ? rawVirtual : `${rawVirtual}/`;
  const virtualBase = new URL(virtualPath, base.origin);
  const resolved = new URL(url, virtualBase);
  if (resolved.origin !== base.origin || resolved.protocol !== base.protocol) {
    return resolved;
  }
  if (
    probe.startsWith("/") &&
    (resolved.pathname === prefix || resolved.pathname.startsWith(`${prefix}/`))
  ) {
    return resolved;
  }
  return new URL(
    `${prefix}${resolved.pathname}${resolved.search}${resolved.hash}`,
    base.origin,
  );
}

export function resolveReadmeUrl(
  url: string,
  baseUrl: string,
  media: boolean,
): string {
  const trimmed = url.trim();
  if (!trimmed || /^(?:#|data:|mailto:|tel:)/i.test(trimmed)) return url;
  let parsed: URL;
  let base: URL;
  try {
    base = new URL(baseUrl);
    parsed = resolveReadmeRelativeUrl(trimmed, baseUrl);
  } catch {
    return url;
  }
  // Other schemes pass through untouched for harden to judge.
  if (!/^https?:$/.test(parsed.protocol)) return url;
  if (media) {
    const prefix = readmeMountPrefix(base);
    if (
      parsed.origin === base.origin &&
      prefix &&
      parsed.pathname.startsWith(`${prefix}/`)
    ) {
      const repoPath = parsed.pathname.slice(prefix.length);
      if (HF_BLOB_PATH_RE.test(repoPath)) {
        parsed.pathname =
          `${prefix}${repoPath.replace(HF_BLOB_PATH_RE, "$1resolve/")}`;
      }
    } else if (
      (parsed.origin === base.origin || HF_HOSTS.has(parsed.hostname)) &&
      HF_BLOB_PATH_RE.test(parsed.pathname)
    ) {
      parsed.pathname = parsed.pathname.replace(HF_BLOB_PATH_RE, "$1resolve/");
    }
  }
  return parsed.toString();
}

/**
 * Harden blocks a relative URL unless it starts with `/`, `./` or `../`, so a card's
 * `<img src="assets/plot.png">` showed "[Image blocked]": `urlTransform` resolves it only after
 * harden has run. This resolves against the repo first; harden still decides every URL.
 */
export const rehypeReadmeUrls: Plugin<[{ baseUrl: string }], Root> =
  function rehypeReadmeUrls({ baseUrl }) {
    return (tree) => {
      function walk(node: Root | RootContent): void {
        if (node.type === "element") {
          const media = MEDIA_TAGS.has(node.tagName);
          for (const key of ["src", "href", "poster"]) {
            const value = node.properties[key];
            if (typeof value === "string") {
              node.properties[key] = resolveReadmeUrl(
                value,
                baseUrl,
                media || key === "poster",
              );
            }
          }
        }
        if ("children" in node) node.children.forEach(walk);
      }
      walk(tree);
    };
  };
