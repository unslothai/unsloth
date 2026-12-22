// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { buttonVariants } from "@/components/ui/button";
import { type McpServerConfig, listMcpServers } from "@/features/chat";
import {
  type ConnectorEntry,
  ConnectorLogo,
  listConnectorCatalog,
  useConnectorsDeepLink,
} from "@/features/connectors";
import { addressName, useUserProfileStore } from "@/features/profile";
import { useSettingsDialogStore } from "@/features/settings";
import { useScrollFades } from "@/hooks/use-scroll-fades";
import { useT } from "@/i18n";
import { cn } from "@/lib/utils";
import {
  type ReactElement,
  type ReactNode,
  useEffect,
  useRef,
  useState,
} from "react";
import { toast } from "sonner";
import { getClawSettings, patchClawSettings } from "../api";
import { useClawStore } from "../store";
import { useClawView } from "./use-claw-view";

const TELEGRAM = "telegram";
// The rest are under Apps in the agent's settings.
const POPULAR = [
  "gmail",
  TELEGRAM,
  "google-calendar",
  "google-drive",
  "slack",
  "notion",
  "github",
];

function Bubble({ children }: { children: ReactNode }): ReactElement {
  return (
    <p className="w-fit max-w-full rounded-[22px] bg-muted/80 px-4 py-2.5 text-ui-15 leading-relaxed wrap-break-word dark:bg-muted/50">
      {children}
    </p>
  );
}

/** The hello stays; what the agent is and the apps to connect show only with `intro`. */
export function ClawGreeting({
  running,
  intro,
}: { running: boolean; intro: boolean }): ReactElement {
  const t = useT();
  const nickname = useUserProfileStore((state) => state.nickname);
  const displayName = useUserProfileStore((state) => state.displayName);
  const agent = useClawStore((state) => state.status?.name);
  const user = addressName({ nickname, displayName }, "");
  return (
    <div
      className="mx-auto flex w-full max-w-xl flex-col items-start gap-1.5"
      data-claw-greeting=""
    >
      <Bubble>
        {user ? t("claw.empty.hi", { name: user }) : t("claw.empty.hiNoName")}
      </Bubble>
      {intro ? (
        <>
          <Bubble>
            {t("claw.empty.about", { name: agent || t("claw.defaultName") })}
          </Bubble>
          <Bubble>{t("claw.empty.can")}</Bubble>
          {running ? (
            <AppSuggestions
              before={<Bubble>{t("claw.empty.apps")}</Bubble>}
            />
          ) : null}
        </>
      ) : null}
    </div>
  );
}

function useUnconnectedApps() {
  const t = useT();
  const [servers, setServers] = useState<McpServerConfig[] | null>(null);
  const [catalog, setCatalog] = useState<ConnectorEntry[]>([]);
  // Set by Connect: apps added from there are also turned on for the agent.
  const before = useRef<Set<string> | null>(null);
  const settingsOpen = useSettingsDialogStore((state) => state.open);
  useEffect(() => {
    listConnectorCatalog().then(setCatalog, () => setCatalog([]));
  }, []);
  useEffect(() => {
    if (settingsOpen) return;
    let stale = false;
    listMcpServers().then(
      async (next) => {
        if (stale) return;
        setServers(next);
        const known = before.current;
        before.current = null;
        const added = known
          ? next.filter((row) => row.connector_id && !known.has(row.id))
          : [];
        if (!added.length) return;
        try {
          const { mcp } = await getClawSettings();
          const chat = new Set([...mcp.chat, ...added.map(({ id }) => id)]);
          await patchClawSettings({ mcp: { chat: [...chat] } });
        } catch (error) {
          toast.error(t("claw.settings.saveFailed"), {
            description: error instanceof Error ? error.message : undefined,
          });
        }
      },
      () => undefined,
    );
    return () => {
      stale = true;
    };
  }, [settingsOpen, t]);
  const { openSettings } = useClawView();
  const paired = useClawStore((state) => state.status?.channels.telegram.paired);
  const name =
    useClawStore((state) => state.status?.name) || t("claw.defaultName");
  const linked = new Set(servers?.map((server) => server.connector_id));
  return {
    apps: servers
      ? POPULAR.flatMap((id) => catalog.filter((app) => app.id === id))
          .filter(({ id }) => (id === TELEGRAM ? !paired : !linked.has(id)))
          .map((app) =>
            app.id === TELEGRAM
              ? { ...app, description: t("claw.empty.telegram", { name }) }
              : app,
          )
      : [],
    connect: (entryId: string) => {
      // Paired with the agent itself: a second reader of the same bot would take its messages.
      if (entryId === TELEGRAM) {
        openSettings("telegram");
        return;
      }
      before.current = new Set(servers?.map(({ id }) => id));
      useConnectorsDeepLink.setState({ entryId });
      useSettingsDialogStore.getState().openDialog("connectors");
    },
  };
}

/** Popular apps not connected yet; a press opens its sign-in. */
export function AppSuggestions({
  before,
  fallback = null,
}: {
  before?: ReactNode;
  /** Shown with nothing to suggest, as while the apps load. */
  fallback?: ReactElement | null;
}): ReactElement | null {
  const t = useT();
  const { apps, connect } = useUnconnectedApps();
  const fades = useScrollFades();
  if (!apps.length) return fallback;
  return (
    <>
      {before}
      <section
        className={cn("w-full overflow-hidden rounded-3xl bg-muted/80 dark:bg-muted/50", before && "mt-2")}
        data-claw-connect=""
      >
        <h2 className="px-5 pt-4 pb-2 font-heading text-ui-16 font-medium">
          {t("claw.empty.connect")}
        </h2>
        <ul
          ref={fades.attach}
          onScroll={fades.onScroll}
          className={cn(
            "panel-scroll-fade-action max-h-[calc(236px*var(--ui-space-scale,1))] overflow-y-auto px-2.5 pb-2.5 [scrollbar-width:none]! [&::-webkit-scrollbar]:hidden!",
            fades.className,
          )}
        >
          {apps.map(({ id, name, description }) => (
            <li key={id} data-claw-app={id}>
              <button
                type="button"
                onClick={() => connect(id)}
                aria-label={`${t("settings.connectors.connect")}: ${name}`}
                className="group/app flex w-full cursor-pointer items-center gap-3 rounded-2xl px-2.5 py-2 text-left transition-colors hover:bg-muted/70 focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring focus-visible:ring-inset"
              >
                <span className="flex size-9 shrink-0 items-center justify-center rounded-full bg-background">
                  <ConnectorLogo connectorId={id} name={name} />
                </span>
                <span className="flex min-w-0 flex-1 flex-col">
                  <span className="truncate text-sm font-medium">{name}</span>
                  <span
                    className="truncate text-xs text-muted-foreground"
                    title={description}
                  >
                    {description.replace(/\.$/, "")}
                  </span>
                </span>
                {/* Drawn as a button: the whole row is the one you press. */}
                <span
                  className={cn(
                    buttonVariants({ variant: "outline", size: "sm" }),
                    "shrink-0 rounded-full",
                  )}
                >
                  {t("settings.connectors.connect")}
                </span>
              </button>
            </li>
          ))}
        </ul>
      </section>
    </>
  );
}
