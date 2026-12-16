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

/** Origin a link may be remembered under (scheme, host and port). Only http(s) on a
 *  public host name: mailto, local hosts and IP literals always ask. */
export function rememberableLinkHost(url: string): string | null {
  try {
    const { protocol, hostname, origin } = new URL(url.trim());
    if (protocol !== "https:" && protocol !== "http:") return null;
    const host = hostname.toLowerCase();
    if (
      !host ||
      host.endsWith(".") ||
      host.startsWith("[") ||
      /^\d+(\.\d+){3}$/.test(host) ||
      host === "localhost" ||
      host.endsWith(".localhost") ||
      host.endsWith(".local") ||
      !host.includes(".")
    ) {
      return null;
    }
    return origin.toLowerCase();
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

/** Exact origin match: trusting https://huggingface.co trusts neither its subdomains, other ports nor http. */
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
