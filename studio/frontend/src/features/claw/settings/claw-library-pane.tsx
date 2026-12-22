// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import type { ReactElement } from "react";
import { Spinner } from "@/components/ui/spinner";
import { useT } from "@/i18n";
import { MadeFiles } from "../memory/made-files";
import { useClawStore } from "../store";
import { SaveBadge } from "./claw-settings-pane";
import { LibrarySection } from "./library-section";
import { useClawSettings } from "./use-claw-settings";

/** What the agent knows and can use (memory, skills, apps, MCP servers), then the files it made. */
export function ClawLibraryPane(): ReactElement {
  const t = useT();
  const { settings, loadError, save, saveState } = useClawSettings();
  const name = useClawStore((state) => state.status?.name) || t("claw.defaultName");
  if (!settings) {
    return (
      <div className="flex flex-1 items-center justify-center p-6 text-sm text-muted-foreground">
        {loadError ?? <Spinner className="size-5" />}
      </div>
    );
  }
  return (
    <div
      className="mx-auto w-full max-w-[calc(44rem*var(--ui-space-scale,1))] @container px-6 pb-16"
      data-claw-pane="library"
    >
      <LibrarySection settings={settings} save={save} name={name} />
      <MadeFiles />
      <SaveBadge state={saveState} />
    </div>
  );
}
