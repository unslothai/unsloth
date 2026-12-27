// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";
import type { GithubAccount } from "../api/project-git-api";
import { signInDone } from "./git-actions.ts";

export const useSignInRefused = create<
  Record<string, "push" | "read" | undefined>
>(() => ({}));

// The one active CLI login outlives the panel that displayed its code.
let pendingProject: string | undefined;

export function updateSignIn(
  projectId: string,
  account: GithubAccount,
  action?: "start" | "cancel" | "check",
): boolean {
  const pending = pendingProject === projectId;
  if (account.code) pendingProject = projectId;
  else if (pending) pendingProject = undefined;
  const started = action ? action === "start" : pending;
  if (!started || !signInDone(account)) return false;
  useSignInRefused.setState({ [projectId]: undefined });
  return true;
}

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
    if ((error as { code?: string }).code === "sign_in") {
      if (pendingProject === projectId) pendingProject = undefined;
      record(kind);
    }
    throw error;
  }
}
