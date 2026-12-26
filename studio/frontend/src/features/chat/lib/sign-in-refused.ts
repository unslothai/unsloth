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
  // Anyone can read a public repository, so a read says nothing about a refused push.
  const record = (refused: typeof kind | undefined) => {
    const previous = useSignInRefused.getState()[projectId];
    if (previous !== refused && (kind === "push" || previous !== "push"))
      useSignInRefused.setState({ [projectId]: refused });
  };
  try {
    const done = await run();
    record(undefined);
    return done;
  } catch (error) {
    if ((error as { code?: string }).code === "sign_in") record(kind);
    throw error;
  }
}
