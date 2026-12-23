// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";

export const useSignInRefused = create<
  Record<string, "push" | "read" | undefined>
>(() => ({}));

export async function onRemote<T>(
  projectId: string,
  kind: "push" | "read",
  run: () => Promise<T>,
): Promise<T> {
  try {
    const done = await run();
    // Anyone can read a public repository, so that proves nothing about a refused push.
    if (kind === "push" || useSignInRefused.getState()[projectId] !== "push")
      useSignInRefused.setState({ [projectId]: undefined });
    return done;
  } catch (error) {
    if ((error as { code?: string }).code === "sign_in")
      useSignInRefused.setState({ [projectId]: kind });
    throw error;
  }
}
