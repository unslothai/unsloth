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
import { PlusSignIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import {
  type ReactElement,
  type ReactNode,
  useEffect,
  useRef,
  useState,
} from "react";
import { toast } from "sonner";
import { getClawSettings, patchClawSettings } from "../api";
import { CLAW_AGENT_FILL, CLAW_BUBBLE } from "./claw-bubbles";
import { useLibraryHost } from "../settings/library-host";
import { useClawStore } from "../store";
import { useClawView } from "./use-claw-view";

const TELEGRAM = "telegram";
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
    <p className={cn(CLAW_BUBBLE, CLAW_AGENT_FILL)}>
      {children}
    </p>
  );
}

/** Studio's own welcome title (ThreadWelcome in thread.tsx), and the text under it. */
function Title({ children }: { children: ReactNode }): ReactElement {
  return (
    <h1 className="unsloth-welcome-title fade-in slide-in-from-bottom-1 max-w-full animate-in text-center text-2xl tracking-[-0.02em] text-balance duration-200 [overflow-wrap:anywhere] @min-[28rem]:text-3xl">
      {children}
    </h1>
  );
}

function Note({ children }: { children: ReactNode }): ReactElement {
  return <p className="text-center text-sm text-balance text-muted-foreground">{children}</p>;
}

export function ClawGreeting({
  running,
  intro,
}: { running: boolean; intro: boolean }): ReactElement {
  const t = useT();
  const nickname = useUserProfileStore((state) => state.nickname);
  const displayName = useUserProfileStore((state) => state.displayName);
  const agent = useClawStore((state) => state.status?.name);
  const bubbles = useClawStore((state) => state.status?.chat_view !== "advanced");
  const address = addressName({ nickname, displayName }, "");
  const user = !bubbles && address.length > 20 ? `${address.slice(0, 20)}…` : address;
  const Opening = bubbles ? Bubble : Title;
  const Line = bubbles ? Bubble : Note;
  return (
    <div
      className={cn(
        "mx-auto flex w-full flex-col",
        bubbles
            ? "max-w-[calc(var(--custom-chat-max-width,48rem)-1.5rem)] items-start gap-1.5 text-ui-15p5 [font-weight:410] tracking-[0.01em] dark:tracking-[0.02em]"
            : "@container max-w-xl items-center gap-2",
        // Measured from the top, so it holds still while the message box grows or the apps load:
        // the greeting sits where Chat's does, the introduction where the setup card was.
        !bubbles && (intro ? "mt-[6vh]" : "mt-[max(0px,calc(50svh-10.5rem))]"),
      )}
      data-claw-greeting=""
    >
      <Opening>
        {user ? t("claw.empty.hi", { name: user }) : t("claw.empty.hiNoName")}
      </Opening>
      {intro ? (
        <>
          <Line>
            {t("claw.empty.about", { name: agent || t("claw.defaultName") })}
          </Line>
          <Line>{t("claw.empty.can")}</Line>
          {running ? (
            <AppSuggestions
              before={<Line>{t("claw.empty.apps")}</Line>}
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
  const before = useRef<Set<string> | null>(null);
  const host = useLibraryHost();
  const settingsOpen = useSettingsDialogStore((state) => state.open) && !host;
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
        if (host) host.showTelegram();
        else openSettings("telegram");
        return;
      }
      before.current = new Set(servers?.map(({ id }) => id));
      useConnectorsDeepLink.setState({ entryId });
      useSettingsDialogStore.getState().openDialog("connectors");
    },
  };
}

export function AppSuggestions({
  before,
  fallback = null,
}: {
  before?: ReactNode;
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
        className={cn("w-full overflow-hidden rounded-3xl", CLAW_AGENT_FILL, before && "mt-2 max-w-xl")}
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
                title={`${t("settings.connectors.connect")}: ${name}`}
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
                <span
                  className={cn(
                    buttonVariants({ variant: "outline", size: before ? "sm" : "icon-sm" }),
                    "shrink-0 rounded-full",
                  )}
                  data-claw-app-connect=""
                >
                  {before ? (
                    t("settings.connectors.connect")
                  ) : (
                    <HugeiconsIcon icon={PlusSignIcon} strokeWidth={2} className="size-4" />
                  )}
                </span>
              </button>
            </li>
          ))}
        </ul>
      </section>
    </>
  );
}
