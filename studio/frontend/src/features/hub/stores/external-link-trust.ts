// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export const TRUSTED_LINK_HOSTS_KEY = "unsloth_trusted_link_hosts_v1";

type TrustStorage = Pick<Storage, "getItem" | "setItem" | "removeItem">;

function defaultStorage(): TrustStorage | null {
  try {
    return typeof window !== "undefined" ? window.localStorage : null;
  } catch {
    return null;
  }
}

/** Host a link may be remembered under: http(s) only, so mailto and other schemes always ask. */
export function rememberableLinkHost(url: string): string | null {
  try {
    const { protocol, hostname } = new URL(url.trim());
    if (protocol !== "https:" && protocol !== "http:") return null;
    const host = hostname.toLowerCase().replace(/\.$/, "");
    return host || null;
  } catch {
    return null;
  }
}

export function loadTrustedLinkHosts(
  storage: TrustStorage | null = defaultStorage(),
): string[] {
  if (!storage) return [];
  try {
    const parsed: unknown = JSON.parse(
      storage.getItem(TRUSTED_LINK_HOSTS_KEY) ?? "[]",
    );
    return Array.isArray(parsed)
      ? parsed.filter((h): h is string => typeof h === "string" && h !== "")
      : [];
  } catch {
    return [];
  }
}

/** Exact host match: trusting huggingface.co does not trust evil.huggingface.co.example. */
export function isTrustedLinkHost(
  url: string,
  storage: TrustStorage | null = defaultStorage(),
): boolean {
  const host = rememberableLinkHost(url);
  return host !== null && loadTrustedLinkHosts(storage).includes(host);
}

export function rememberLinkHost(
  url: string,
  storage: TrustStorage | null = defaultStorage(),
): boolean {
  const host = rememberableLinkHost(url);
  if (!host || !storage) return false;
  const hosts = loadTrustedLinkHosts(storage);
  if (hosts.includes(host)) return true;
  try {
    storage.setItem(TRUSTED_LINK_HOSTS_KEY, JSON.stringify([...hosts, host]));
    return true;
  } catch {
    return false;
  }
}

export function forgetTrustedLinkHosts(
  storage: TrustStorage | null = defaultStorage(),
): void {
  try {
    storage?.removeItem(TRUSTED_LINK_HOSTS_KEY);
  } catch {
    // Storage unavailable: nothing was remembered.
  }
}
