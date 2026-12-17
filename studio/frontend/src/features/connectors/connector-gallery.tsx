// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useT } from "@/i18n";
import { PlusSignIcon, Search01Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import type { ConnectorEntry } from "./api";
import { AppIcon } from "./connector-layout";
import { buildConnectorGallery, googleAppTiles, googleWorkspaceMatches } from "./connector-model";
import { GOOGLE_WORKSPACE_ID } from "./google-workspace";
import { ChevronRightStandardIcon } from "@/lib/chevron-icons";

const GOOGLE_PREFIX = /^Google /;

export const APP_ROW_CLASS =
  "group/tile flex min-w-0 items-center gap-4 rounded-xl px-3 py-4 text-start transition-colors hover:bg-muted/70 focus-visible:bg-muted/70 focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring dark:hover:bg-[rgb(255_255_255_/_calc(0.06*var(--contrast-wash-gain,1)))] dark:focus-visible:bg-[rgb(255_255_255_/_calc(0.06*var(--contrast-wash-gain,1)))]";

function Tile({ id, label, description, onClick }: {
  id: string;
  label: string;
  description: string;
  onClick: () => void;
}) {
  return (
    <button type="button" onClick={onClick} data-connector-tile={id} className={APP_ROW_CLASS}>
      <AppIcon connectorId={id} name={label} />
      {/* Two 20px lines beside the 40px icon keep every row at 72px. */}
      <span className="flex min-w-0 flex-1 flex-col">
        <span className="truncate text-[15px] leading-5 font-medium text-foreground">{label}</span>
        <span className="truncate text-sm leading-5 text-muted-foreground">{description}</span>
      </span>
      <HugeiconsIcon
        icon={id === GOOGLE_WORKSPACE_ID ? ChevronRightStandardIcon : PlusSignIcon}
        aria-hidden={true}
        strokeWidth={2}
        className="size-4 shrink-0 text-muted-foreground transition-colors group-hover/tile:text-foreground rtl:rotate-180"
      />
    </button>
  );
}

export function AppSectionHeading({ title }: { title: string }) {
  return <h2 className="font-heading text-lg font-medium text-foreground">{title}</h2>;
}

export function ConnectorGallery({ catalog, addedIds, query, hasSavedResults, onPick, onGoogle }: {
  catalog: readonly ConnectorEntry[];
  addedIds: ReadonlySet<string>;
  query: string;
  hasSavedResults: boolean;
  onPick: (entry: ConnectorEntry) => void;
  onGoogle: () => void;
}) {
  const t = useT();
  const groups = buildConnectorGallery(
    catalog.filter((entry) => !addedIds.has(entry.id)),
    query,
  );
  const google = googleAppTiles(catalog, query).filter((entry) => !addedIds.has(entry.id));
  const workspace = googleWorkspaceMatches(catalog, query)
    ? [{
        id: GOOGLE_WORKSPACE_ID,
        label: "Google Workspace",
        description: catalog.filter((entry) => entry.category === "google").map((entry) => entry.name.replace(GOOGLE_PREFIX, "")).join(" · "),
        onClick: onGoogle,
      }]
    : [];
  if (groups.length === 0 && workspace.length === 0 && google.length === 0 && !hasSavedResults) {
    return (
      <div role="status" className="flex flex-col items-center gap-2 py-12 text-sm text-muted-foreground">
        <HugeiconsIcon icon={Search01Icon} aria-hidden={true} className="size-6" />
        {t("shell.commandPalette.noResults")}
      </div>
    );
  }
  if ((workspace.length > 0 || google.length > 0) && !groups.some((group) => group.id === "popular")) {
    groups.unshift({ id: "popular", items: [] });
  }
  return groups.map((group) => {
    const title =
      group.id === "popular" ? t("settings.connectors.popular") : t("settings.connectors.work");
    const tiles = [
      ...(group.id === "popular" ? workspace : []),
      ...(group.id === "popular"
        ? google.map((entry) => ({ id: entry.id, label: entry.name, description: entry.description, onClick: onGoogle }))
        : []),
      ...group.items.map((entry) => ({
        id: entry.id, label: entry.name, description: entry.description, onClick: () => onPick(entry),
      })),
    ];
    return (
      <section key={group.id} data-settings-label={title} className="flex flex-col gap-3 pt-3">
        <AppSectionHeading title={title} />
        <div className="-mx-3 grid grid-cols-1 gap-x-6 @min-[570px]:grid-cols-2">
          {tiles.map((tile) => (
            <Tile key={tile.id} {...tile} />
          ))}
        </div>
      </section>
    );
  });
}
