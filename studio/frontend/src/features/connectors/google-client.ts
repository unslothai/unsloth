// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export function googlePersonalSetup(desktop: boolean): string {
  const type = desktop ? "desktop" : "web";
  return `https://console.cloud.google.com/auth/overview/personal?apis=ws%2Cwsmcp%2Ctasksmcp&clientType=${type}&isAgent=true`;
}

// Only the credentials are imported. Issuer, token endpoint and callback are
// selected by Studio, never by a downloaded file.
export function parseGoogleClient(text: string, desktop: boolean, callbackUrl: string) {
  try {
    const { installed, web } = JSON.parse(text);
    if (installed && (!desktop || web)) return null;
    const client = installed ?? web;
    if (web && (!Array.isArray(web.redirect_uris) || !web.redirect_uris.includes(callbackUrl))) return null;
    const id = client?.client_id;
    const secret = client?.client_secret;
    if (
      typeof id !== "string" ||
      !/^[\w-]+\.apps\.googleusercontent\.com$/.test(id) ||
      typeof secret !== "string" || !secret.trim()
    ) return null;
    return { id, secret };
  } catch {
    return null;
  }
}
