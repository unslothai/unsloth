// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Tabs } from "@/components/ui/tabs";
import { useNavigate } from "@tanstack/react-router";
import type { ReactNode } from "react";
import type { CharactersTab } from "./characters-page-header";

/** The page frame Characters, Assistants and Personas share; Assistants keeps its own address. */
export function CharactersTabs({
  tab,
  children,
}: { tab: CharactersTab; children: ReactNode }) {
  const navigate = useNavigate();
  const open = (next: string) => {
    if (next === "assistants") {
      void navigate({ to: "/assistants", replace: true });
      return;
    }
    void navigate({
      to: "/characters",
      search: next === "personas" ? { view: "personas" } : {},
      replace: true,
    });
  };
  return (
    <main className="mx-auto w-full max-w-6xl 4xl:max-w-7xl px-6 pb-16 pt-8 font-heading max-sm:px-4 sm:px-10">
      <Tabs value={tab} onValueChange={open}>
        {children}
      </Tabs>
    </main>
  );
}
