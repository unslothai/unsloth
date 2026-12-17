// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useT } from "@/i18n";
import { PlusSignIcon, Search01Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import type { ConnectorEntry } from "./api";
import { AppIcon } from "./connector-layout";
import { buildConnectorGallery, googleAppTiles } from "./connector-model";

export const APP_ROW_CLASS =
  "group/tile flex min-w-0 items-center gap-3.5 rounded-xl px-3 py-2.5 text-start transition-colors hover:bg-muted/70 focus-visible:bg-muted/70 focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring dark:hover:bg-[rgb(255_255_255_/_calc(0.06*var(--contrast-wash-gain,1)))] dark:focus-visible:bg-[rgb(255_255_255_/_calc(0.06*var(--contrast-wash-gain,1)))]";

function Tile({ id, label, description, onClick }: {
  id: string;
  label: string;
  description: string;
  onClick: () => void;
}) {
  return (
    <button type="button" onClick={onClick} data-connector-tile={id} className={APP_ROW_CLASS}>
      <AppIcon connectorId={id} name={label} />
      <span className="flex min-w-0 flex-1 flex-col gap-0.5">
        <span className="truncate text-sm font-medium text-foreground">{label}</span>
        <span className="truncate text-sm text-muted-foreground">{description}</span>
      </span>
      <HugeiconsIcon
        icon={PlusSignIcon}
        aria-hidden={true}
        className="size-5 shrink-0 text-muted-foreground transition-colors group-hover/tile:text-foreground"
      />
    </button>
  );
}

export function AppSectionHeading({ title }: { title: string }) {
  return <h2 className="font-heading text-lg font-semibold text-foreground">{title}</h2>;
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
  if (groups.length === 0 && google.length === 0 && !hasSavedResults) {
    return (
      <div role="status" className="flex flex-col items-center gap-2 py-12 text-sm text-muted-foreground">
        <HugeiconsIcon icon={Search01Icon} aria-hidden={true} className="size-6" />
        {t("shell.commandPalette.noResults")}
      </div>
    );
  }
  if (google.length > 0 && !groups.some((group) => group.id === "popular")) {
    groups.unshift({ id: "popular", items: [] });
  }
  return groups.map((group) => {
    const title =
      group.id === "popular" ? t("settings.connectors.popular") : t("settings.connectors.work");
    const tiles = [
      ...(group.id === "popular"
        ? google.map((entry) => ({ id: entry.id, label: entry.name, description: entry.description, onClick: onGoogle }))
        : []),
      ...group.items.map((entry) => ({
        id: entry.id, label: entry.name, description: entry.description, onClick: () => onPick(entry),
      })),
    ];
    return (
      <section key={group.id} data-settings-label={title} className="flex flex-col gap-2">
        <AppSectionHeading title={title} />
        <div className="-mx-3 grid grid-cols-1 gap-x-4 gap-y-1 @min-[570px]:grid-cols-2">
          {tiles.map((tile) => (
            <Tile key={tile.id} {...tile} />
          ))}
        </div>
      </section>
    );
  });
}
