// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Windows ignores case and takes either slash; `\\?\` is how its long paths come back from the desktop picker.
function folderKey(path: string): string {
  const plain = path
    .replace(/^\\\\\?\\UNC\\/i, "\\\\")
    .replace(/^\\\\\?\\/, "");
  const windows = /^[A-Za-z]:([\\/]|$)/.test(plain) || plain.startsWith("\\\\");
  return windows
    ? plain.replace(/\//g, "\\").replace(/\\+$/, "").toLowerCase()
    : plain.replace(/\/+$/, "");
}

export function sameFolder(a: string, b: string): boolean {
  return folderKey(a) === folderKey(b);
}
