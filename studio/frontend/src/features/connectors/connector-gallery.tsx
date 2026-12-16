// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useT } from "@/i18n";
import { cn } from "@/lib/utils";
import { ChevronRightIcon, PlusIcon, SearchXIcon } from "lucide-react";
import type { ConnectorEntry, WorkspaceProvider } from "./api";
import { ConnectorLogo } from "./connector-layout";
import { buildConnectorGallery, workspaceTiles } from "./connector-model";

function Tile({ id, label, description, onClick, workspace = false }: {
  workspace?: boolean;
  id: string;
  label: string;
  description: string;
  onClick: () => void;
}) {
  const Icon = workspace ? ChevronRightIcon : PlusIcon;
  return (
    <button
      type="button"
      onClick={onClick}
      data-connector-tile={id}
      className={cn(
        "group/tile flex min-w-0 items-center gap-3 rounded-xl border border-border/75 bg-background px-4 py-3.5 text-start transition-colors hover:border-border hover:bg-muted/40 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring",
        workspace && "col-span-full",
      )}
    >
      <ConnectorLogo connectorId={id} name={label} className="size-5" />
      <span className="flex min-w-0 flex-1 flex-col gap-0.5">
        <span className="text-sm font-medium">{label}</span>
        <span className="text-xs leading-relaxed text-muted-foreground">{description}</span>
      </span>
      <Icon
        aria-hidden
        className="size-4 shrink-0 text-muted-foreground transition-colors group-hover/tile:text-foreground rtl:rotate-180"
      />
    </button>
  );
}

export function ConnectorGallery({ catalog, addedIds, query, hasSavedResults, onPick, onWorkspace }: {
  catalog: readonly ConnectorEntry[];
  addedIds: ReadonlySet<string>;
  query: string;
  hasSavedResults: boolean;
  onPick: (entry: ConnectorEntry) => void;
  onWorkspace: (provider: WorkspaceProvider) => void;
}) {
  const t = useT();
  const groups = buildConnectorGallery(
    catalog.filter((entry) => !addedIds.has(entry.id)),
    query,
  );
  const workspaces = workspaceTiles(catalog, query);
  if (!groups.length && !workspaces.length && !hasSavedResults) {
    return (
      <div role="status" className="flex flex-col items-center gap-2 py-12 text-sm text-muted-foreground">
        <SearchXIcon aria-hidden className="size-6" />
        {t("shell.commandPalette.noResults")}
      </div>
    );
  }
  if (workspaces.length && !groups.some((group) => group.id === "popular")) {
    groups.unshift({ id: "popular", items: [] });
  }
  return groups.map((group) => {
    const title =
      group.id === "popular" ? t("settings.connectors.popular") : t("settings.connectors.work");
    return (
      <section key={group.id} data-settings-label={title} className="flex flex-col gap-3">
        <h2 className="font-heading text-base font-semibold">{title}</h2>
        <div className="grid grid-cols-1 gap-2.5 @min-[570px]:grid-cols-2">
          {group.id === "popular" && workspaces.map((item) => (
            <Tile
              key={item.id}
              workspace
              id={item.id}
              label={item.name}
              description={item.description}
              onClick={() => onWorkspace(item.provider)}
            />
          ))}
          {group.items.map((entry) => (
            <Tile
              key={entry.id}
              id={entry.id}
              label={entry.name}
              description={entry.description}
              onClick={() => onPick(entry)}
            />
          ))}
        </div>
      </section>
    );
  });
}
