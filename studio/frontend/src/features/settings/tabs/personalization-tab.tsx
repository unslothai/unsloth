// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useT } from "@/i18n";
import { ChatMemorySection } from "../components/chat-memory-section";
import { GlobalSystemPromptSection } from "../components/global-system-prompt-section";
import { MemoryManagerSection } from "../components/memory-manager-section";

export function PersonalizationTab() {
  const t = useT();
  return (
    <div className="settings-page">
      <header className="flex flex-col gap-1">
        <h1 className="text-xl font-semibold font-heading">
          {t("settings.tabs.personalization")}
        </h1>
      </header>
      <MemoryManagerSection />
      <ChatMemorySection />
      <GlobalSystemPromptSection />
    </div>
  );
}
