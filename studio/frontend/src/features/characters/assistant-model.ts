// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export function modelLabel(id: string): string {
  const name = id.trim().replace(/:[^/:]+$/, "");
  return name.slice(name.lastIndexOf("/") + 1) || name;
}
