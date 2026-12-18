// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { lazy, Suspense, useState, type ComponentProps } from "react";
import type { PromptQueueList as QueueList } from "./prompt-queue-list";
import { loadPromptQueueList, loadedPromptQueueList } from "./prompt-queue-list-loader";
import { useT } from "@/i18n";

const List = lazy(loadPromptQueueList);

export function PromptQueueList(props: ComponentProps<typeof QueueList>) {
  const t = useT();
  // Chosen once per mount, so a list that was waiting for its code is not remounted later.
  const [Loaded] = useState(loadedPromptQueueList);
  if (Loaded) return <Loaded {...props} />;
  return (
    <Suspense
      fallback={
        <div role="status" className="px-5 py-2 text-sm text-muted-foreground">
          {t("promptQueue.loading")}
        </div>
      }
    >
      <List {...props} />
    </Suspense>
  );
}
