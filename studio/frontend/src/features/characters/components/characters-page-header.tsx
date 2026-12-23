// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { SegmentedTabsList } from "@/components/segmented-tabs";
import { useT } from "@/i18n";
import type { ReactNode } from "react";

export function CharactersPageHeader({
  tab,
  actions,
  description,
}: {
  tab: "characters" | "assistants" | "personas";
  actions: ReactNode;
  description: string;
}) {
  const t = useT();
  return (
    <>
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div className="flex items-center gap-4">
          <h1 className="text-ui-30 font-semibold leading-[1.04] tracking-[-0.028em] text-foreground sm:text-ui-34">
            {tab === "assistants" ? t("characters.assistants.title") : t("characters.title")}
          </h1>
          {tab === "assistants" ? null : (
          <SegmentedTabsList
            value={tab}
            ariaLabel={t("characters.title")}
            className="w-auto [&>*]:px-4"
            options={[
              { value: "characters", label: t("characters.tabs.characters") },
              { value: "personas", label: t("characters.tabs.personas") },
            ]}
          />
          )}
        </div>
        {actions}
      </div>
      <p className="mt-4 max-w-2xl text-ui-15 text-muted-foreground">{description}</p>
    </>
  );
}
