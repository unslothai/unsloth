// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useAppShellReadySignal } from "@/components/app-readiness";
import { useSearch } from "@tanstack/react-router";
import { CharactersLibrary } from "../components/characters-library";
import { CharactersTabs } from "../components/characters-tabs";
import { PersonasList } from "../components/personas-list";

export function CharactersPage() {
  const search = useSearch({ from: "/characters" });
  const tab = search.view === "personas" ? "personas" : "characters";
  useAppShellReadySignal();

  return (
    <CharactersTabs tab={tab}>
      {tab === "personas" ? <PersonasList /> : <CharactersLibrary kind="character" />}
    </CharactersTabs>
  );
}
