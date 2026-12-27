// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export type ProviderCredentialEdit =
  | { action: "replace"; apiKey: string }
  | { action: "clear" }
  | { action: "keep" }
  | { action: "missing" };

export function resolveProviderCredentialEdit(
  hasExistingCredential: boolean,
  apiKey: string,
  clearRequested: boolean,
): ProviderCredentialEdit {
  const replacement = apiKey.trim();
  if (replacement) return { action: "replace", apiKey: replacement };
  if (clearRequested) return { action: "clear" };
  return hasExistingCredential ? { action: "keep" } : { action: "missing" };
}

export const OTHER_SERVER_MESSAGE =
  "This address is another server. Enter the API key for it, or remove the saved key.";

/** A saved key belongs to one server: only the path of its address may change without a new key. */
export function pointsToAnotherServer(savedUrl: string, nextUrl: string | null): boolean {
  if (!nextUrl) return false;
  try {
    return new URL(savedUrl).origin !== new URL(nextUrl).origin;
  } catch {
    return savedUrl !== nextUrl;
  }
}
