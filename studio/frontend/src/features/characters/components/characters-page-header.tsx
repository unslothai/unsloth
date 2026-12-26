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
      <div className="flex flex-wrap items-center justify-between gap-4 max-sm:gap-x-2 max-sm:gap-y-3">
        <div className="flex items-center gap-4 max-sm:contents">
          <h1 className="page-title min-w-0 max-sm:flex-1 max-sm:truncate">
            {tab === "assistants" ? t("characters.assistants.title") : t("characters.title")}
          </h1>
          {tab === "assistants" ? null : (
          <SegmentedTabsList
            value={tab}
            ariaLabel={t("characters.title")}
            className="w-auto max-sm:order-1 max-sm:w-full [&>*]:px-4"
            options={[
              { value: "characters", label: t("characters.tabs.characters") },
              { value: "personas", label: t("characters.tabs.personas") },
            ]}
          />
          )}
        </div>
        {actions}
      </div>
      <p className="mt-4 max-w-2xl max-sm:mt-3 max-sm:text-ui-14 text-ui-15 text-muted-foreground">{description}</p>
    </>
  );
}
