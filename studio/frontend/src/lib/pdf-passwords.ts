// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** Passwords typed for locked PDFs, kept in memory until the page closes, so one file asks once. */
const passwords = new Map<string, string>();

// The last bytes hold the trailer, whose /ID differs per file, so a copy of the file finds its password.
async function keyOf(file: Blob): Promise<string> {
  return `${file.size}:${await file.slice(-1024).text()}`;
}

export async function rememberPdfPassword(file: Blob, password: string): Promise<void> {
  passwords.set(await keyOf(file), password);
}

export async function pdfPassword(file: Blob): Promise<string | undefined> {
  return passwords.size === 0 ? undefined : passwords.get(await keyOf(file));
}

/** PDF.js's own name for it; "wrong" when a password was given. */
export function pdfPasswordNeeded(error: unknown): "needed" | "wrong" | null {
  const { name, code } = (error ?? {}) as { name?: string; code?: number };
  if (name !== "PasswordException") return null;
  return code === 2 ? "wrong" : "needed";
}
