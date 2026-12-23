// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { type ReactElement, useEffect, useMemo, useRef, useState } from "react";
import { Spinner } from "@/components/ui/spinner";
import { ChatSkillsDialog } from "@/features/chat";
import { useSettingsDialogStore } from "@/features/settings";
import { useT } from "@/i18n";
import { LibraryFilesLink } from "../memory/made-files";
import { useClawStore } from "../store";
import { ClawSettingsSections, SaveBadge } from "./claw-settings-pane";
import { type LibraryHost, LibraryHostContext } from "./library-host";
import { LibrarySection } from "./library-section";
import { PlainSectionsContext } from "./settings-ui";
import { useClawSettings } from "./use-claw-settings";

export function AgentSettingsTab(): ReactElement {
  const t = useT();
  const { settings, loadError, save, saveState } = useClawSettings();
  const ref = useRef<HTMLDivElement>(null);
  const scrollTarget = useSettingsDialogStore((state) => state.scrollTarget);
  const consumeScrollTarget = useSettingsDialogStore((state) => state.consumeScrollTarget);
  const loaded = settings !== null;
  const name = useClawStore((state) => state.status?.name) || t("claw.defaultName");
  const [skills, setSkills] = useState<{ start: string | null } | null>(null);
  const host = useMemo((): LibraryHost => {
    const section = (id: string) => ref.current?.querySelector(id)?.scrollIntoView({ block: "start" });
    return {
      openSkills: (skill) => setSkills({ start: skill ?? null }),
      showTelegram: () => section('[data-claw-settings-section="telegram"]'),
      leave: () => useSettingsDialogStore.getState().closeDialog(),
    };
  }, []);
  useEffect(() => {
    if (scrollTarget !== "agent-menu" || !loaded) return;
    const frame = window.requestAnimationFrame(() => {
      ref.current?.querySelector('[data-claw-settings-section="menu"]')?.scrollIntoView({ block: "start" });
      consumeScrollTarget("agent-menu");
    });
    return () => window.cancelAnimationFrame(frame);
  }, [consumeScrollTarget, loaded, scrollTarget]);
  return (
    <div ref={ref} className="@container" data-agent-settings-tab="">
      <div className="settings-page">
        <header className="flex flex-col gap-1">
          <h1 className="text-xl font-semibold font-heading">{t("shell.navigation.claw")}</h1>
          <p className="text-sm text-muted-foreground" data-claw-settings-scope="">
            {t("claw.settings.scope", { name })}
          </p>
        </header>
        {settings ? (
          <PlainSectionsContext.Provider value={true}>
            <LibraryHostContext.Provider value={host}>
              <ClawSettingsSections
                settings={settings}
                save={save}
                library={
                  <>
                    <LibrarySection settings={settings} save={save} name={name} />
                    <LibraryFilesLink onOpen={host.leave} />
                  </>
                }
              />
            </LibraryHostContext.Provider>
          </PlainSectionsContext.Provider>
        ) : (
          <div className="flex justify-center p-6 text-sm text-muted-foreground">
            {loadError ?? <Spinner className="size-5" />}
          </div>
        )}
      </div>
      <SaveBadge state={saveState} />
      {skills ? (
        <ChatSkillsDialog open={true} startSkill={skills.start} onOpenChange={(open) => (open ? undefined : setSkills(null))} />
      ) : null}
    </div>
  );
}
