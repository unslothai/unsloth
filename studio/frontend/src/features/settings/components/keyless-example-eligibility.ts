// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** Mirrors backend keyless_authority_address_allowed. */

import type {
  KeylessApiAccessExposure,
  KeylessApiAccessScope,
} from "../api/keyless-api-access.ts";
import { isLoopbackHost, normalizeHost } from "./agent-command.ts";

// Mirrors _PRIVATE_LAN_NETWORKS in lan_access_settings.py.
export function isPrivateLanHost(hostname: string): boolean {
  const host = normalizeHost(hostname).toLowerCase();
  const ipv4 = host.split(".").map(Number);
  if (
    ipv4.length === 4 &&
    ipv4.every((part) => Number.isInteger(part) && part >= 0 && part <= 255)
  ) {
    return (
      ipv4[0] === 10 ||
      (ipv4[0] === 172 && ipv4[1] >= 16 && ipv4[1] <= 31) ||
      (ipv4[0] === 192 && ipv4[1] === 168) ||
      (ipv4[0] === 169 && ipv4[1] === 254)
    );
  }
  return /^f[cd][0-9a-f]*:/i.test(host) || /^fe[89ab][0-9a-f]*:/i.test(host);
}

function isIpLiteralHost(host: string): boolean {
  const ipv4 = host.split(".");
  if (
    ipv4.length === 4 &&
    ipv4.every((part) => /^\d{1,3}$/.test(part) && Number(part) <= 255)
  ) {
    return true;
  }
  return host.includes(":") && /^[0-9a-f:.]+$/i.test(host);
}

function isUnspecifiedHost(host: string): boolean {
  return host === "0.0.0.0" || (host.includes(":") && /^[0:]+$/.test(host));
}

function isIpv4MappedHost(host: string): boolean {
  return host.startsWith("::ffff:") || /^(?:0{1,4}:){5}ffff:/i.test(host);
}

export function isKeylessAllowedAuthority(hostname: string): boolean {
  const host = normalizeHost(hostname).toLowerCase();
  if (!isIpLiteralHost(host)) return false;
  if (isUnspecifiedHost(host) || isIpv4MappedHost(host)) return false;
  return isLoopbackHost(host) || isPrivateLanHost(host);
}

export function keylessBaseEligible(
  base: string,
  scope: KeylessApiAccessScope,
  exposure: KeylessApiAccessExposure | null,
): boolean {
  if (scope === "off" || exposure === "colab" || exposure === "public_url") {
    return false;
  }
  try {
    const host = normalizeHost(new URL(base).hostname);
    if (isLoopbackHost(host)) return true;
    if (!isKeylessAllowedAuthority(host)) return false;
    // `exposure` must never widen a rejected base.
    return scope === "inference";
  } catch {
    return false;
  }
}
