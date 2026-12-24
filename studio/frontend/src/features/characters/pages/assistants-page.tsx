// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useAppShellReadySignal } from "@/components/app-readiness";
import { CharactersLibrary } from "../components/characters-library";
import { CharactersTabs } from "../components/characters-tabs";

export function AssistantsPage() {
  useAppShellReadySignal();
  return (
    <CharactersTabs tab="assistants">
      <CharactersLibrary kind="assistant" />
    </CharactersTabs>
  );
}
