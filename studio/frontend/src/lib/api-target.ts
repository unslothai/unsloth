// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified 2026-11-28: own remote normalization so api-base stays a leaf import-free module.

import { applyRemoteApiBase } from "./api-base.ts";

export type ApiTarget =
  | { kind: "local"; port: number }
  | { kind: "remote"; profileId: string; baseUrl: string };

export function normalizeHubUrl(input: string): string {
  const value = input.trim();
  if (!/^https?:\/\//i.test(value) || /[?#]/.test(value)) {
    throw new Error(
      "A hub URL must be an absolute HTTP(S) URL without a query or fragment",
    );
  }

  let parsed: URL;
  try {
    parsed = new URL(value);
  } catch {
    throw new Error("Invalid hub URL");
  }
  const authority = /^https?:\/\/([^/?#]*)/i.exec(value)?.[1] ?? "";
  if (
    (parsed.protocol !== "http:" && parsed.protocol !== "https:") ||
    !parsed.hostname ||
    authority.includes("@") ||
    parsed.username ||
    parsed.password
  ) {
    throw new Error("Hub URLs require a host and must not contain credentials");
  }
  return parsed.href.replace(/\/+$/, "");
}

/** Loopback hosts are the only plain-HTTP hubs that never cross a network. */
export function isLoopbackHubUrl(hubUrl: string): boolean {
  try {
    const hostname = new URL(hubUrl).hostname.toLowerCase();
    return (
      hostname === "localhost" ||
      hostname === "127.0.0.1" ||
      hostname === "::1" ||
      hostname === "[::1]"
    );
  } catch {
    return false;
  }
}

/**
 * A non-loopback hub over plain HTTP sends the bearer token and password in
 * cleartext; callers must obtain an explicit trusted-transport confirmation.
 */
export function needsTrustedTransportWarning(hubUrl: string): boolean {
  try {
    return new URL(hubUrl).protocol === "http:" && !isLoopbackHubUrl(hubUrl);
  } catch {
    return false;
  }
}

/** Selects a verified remote target after normalizing its public base URL. */
export function setRemoteApiBase(profileId: string, baseUrl: string): void {
  applyRemoteApiBase(profileId, normalizeHubUrl(baseUrl));
}
