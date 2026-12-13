// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useAppShellReadySignal } from "@/components/app-readiness";
import { CharactersLibrary } from "../components/characters-library";

/** Task assistants get their own page; they are characters underneath, so chats, export and groups still mix. */
export function AssistantsPage() {
  useAppShellReadySignal();
  return (
    <main className="mx-auto w-full max-w-6xl 4xl:max-w-7xl px-6 pb-16 pt-8 font-heading max-sm:px-4 sm:px-10">
      <CharactersLibrary kind="assistant" />
    </main>
  );
}
