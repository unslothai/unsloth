// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import {
  Brain03Icon,
  BubbleChatSearchIcon,
  Clock01Icon,
  CodeIcon,
  FlimSlateIcon,
  ImageIcon,
  Scroll01Icon,
  Telescope02Icon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon, type IconSvgElement } from "@hugeicons/react";
import { type ReactElement, useEffect, useState } from "react";
import { type McpServerConfig, listMcpServers } from "@/features/chat";
import { ConnectorLogo } from "@/features/connectors";
import type { TranslationKey, useT } from "@/i18n";
import { CursorInWindowIcon } from "@/lib/browser-use-icon";
import { FileGlyph } from "@/lib/file-icon";
import { FileSearchIcon } from "@/lib/hugeicons-derived";
import { InternetGlyph } from "@/lib/internet-icon";
import { cn } from "@/lib/utils";
import { WrenchIcon } from "@/lib/wrench-icon";
import { SlothIcon } from "../sloth-icon";
import type { ReplyStep, ReplyStepId } from "./reply-steps";

const ICONS: Partial<Record<ReplyStepId, IconSvgElement>> = {
  browser: CursorInWindowIcon,
  code: CodeIcon,
  memory: Brain03Icon,
  image: ImageIcon,
  video: FlimSlateIcon,
  jobs: Clock01Icon,
  skills: Scroll01Icon,
  knowledge: FileSearchIcon,
  past: BubbleChatSearchIcon,
  unsloth: SlothIcon,
  research: Telescope02Icon,
};

const LABELS: Record<Exclude<ReplyStepId, "app">, TranslationKey> = {
  web: "settings.chat.menu.webSearch",
  browser: "browser.title",
  code: "chatFiles.summary.code",
  files: "claw.panel.files",
  memory: "claw.tabs.memory",
  image: "library.tabs.images",
  video: "library.tabs.videos",
  jobs: "claw.tabs.jobs",
  skills: "claw.settings.studio.skills",
  knowledge: "claw.settings.studio.knowledge",
  past: "claw.replies.past",
  unsloth: "claw.settings.studio.label",
  research: "claw.delivery.research",
  other: "settings.chat.menu.tools",
};

export function stepLabel(step: ReplyStep, t: ReturnType<typeof useT>): string {
  return step.id === "app" ? (step.name ?? "") : t(LABELS[step.id]);
}

let servers: Promise<McpServerConfig[]> | null = null;

function AppIcon({ step, className }: { step: ReplyStep; className?: string }): ReactElement {
  const [connector, setConnector] = useState<string | null>(null);
  useEffect(() => {
    let left = false;
    servers ??= listMcpServers().catch(() => {
      servers = null;
      return [];
    });
    void servers.then((list) => {
      if (!left) setConnector(list.find((server) => server.id === step.server)?.connector_id ?? null);
    });
    return () => {
      left = true;
    };
  }, [step.server]);
  return <ConnectorLogo connectorId={connector} name={step.name ?? ""} serverId={step.server} className={className} />;
}

export function StepIcon({ step, className }: { step: ReplyStep; className?: string }): ReactElement {
  const size = cn("size-4 shrink-0", className);
  if (step.id === "app") return <AppIcon step={step} className={size} />;
  if (step.id === "web") return <InternetGlyph strokeWidth={1.75} className={size} />;
  if (step.id === "files") return <FileGlyph strokeWidth={1.75} className={size} />;
  return <HugeiconsIcon icon={ICONS[step.id] ?? WrenchIcon} strokeWidth={1.75} className={size} />;
}
