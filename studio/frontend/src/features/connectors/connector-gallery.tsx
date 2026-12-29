// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import { useT } from "@/i18n";
import { cn } from "@/lib/utils";
import { PlusSignIcon, Search01Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon, type IconSvgElement } from "@hugeicons/react";
import type { ComponentProps, ReactNode } from "react";
import type { ConnectorEntry } from "./api";
import { AppIcon, UNSLOTH_APP_ID } from "./connector-layout";
import { buildConnectorGallery, googleAppTiles, googleWorkspaceMatches } from "./connector-model";
import { GOOGLE_WORKSPACE_ID } from "./google-workspace";
import { ChevronRightStandardIcon } from "@/lib/chevron-icons";

export const APP_ROW_CLASS =
  "group/tile flex min-w-0 items-center gap-4 rounded-xl px-3 py-[calc(15px*var(--ui-space-scale,1))] text-start transition-colors hover:bg-muted/70 focus-visible:bg-muted/70 focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring dark:hover:bg-[rgb(255_255_255_/_calc(0.06*var(--contrast-wash-gain,1)))] dark:focus-visible:bg-[rgb(255_255_255_/_calc(0.06*var(--contrast-wash-gain,1)))]";

export interface GalleryTile {
  id: string;
  label: string;
  description: string;
  icon?: ReactNode;
  onClick: () => void;
}

function Tile({ id, label, description, icon, onClick }: GalleryTile) {
  return (
    <button type="button" onClick={onClick} data-connector-tile={id} className={APP_ROW_CLASS}>
      {icon ?? <AppIcon connectorId={id} name={label} />}
      <span className="flex min-w-0 flex-1 flex-col gap-[calc(2px*var(--ui-space-scale,1))]">
        <span className="truncate text-ui-15 leading-ui-20 font-medium text-foreground">{label}</span>
        <span className="line-clamp-2 text-sm leading-ui-20 text-muted-foreground">{description}</span>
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

export function AddButton({ icon, children, ...props }: { icon: IconSvgElement } & ComponentProps<typeof Button>) {
  return (
    <Button type="button" variant="dark" className="shrink-0" data-add-button="" {...props}>
      <HugeiconsIcon icon={icon} strokeWidth={2} data-icon="inline-start" />
      {children}
    </Button>
  );
}

export function AppSectionHeading({ title, quiet }: { title: string; quiet?: boolean }) {
  if (quiet) return <h3 className="text-sm font-medium text-muted-foreground">{title}</h3>;
  return <h2 className="font-heading text-lg font-medium text-foreground">{title}</h2>;
}

export function TileSection({ title, tiles, quiet }: { title: string; tiles: readonly GalleryTile[]; quiet?: boolean }) {
  return (
    <section data-settings-label={title} className={cn("flex flex-col", quiet ? "gap-1" : "gap-3 pt-3")}>
      <AppSectionHeading title={title} quiet={quiet} />
      <div className="-mx-3 grid grid-cols-1 gap-x-6 @min-[570px]:grid-cols-2">
        {tiles.map((tile) => (
          <Tile key={tile.id} {...tile} />
        ))}
      </div>
    </section>
  );
}

const UNSLOTH_APP = {
  label: "Unsloth (this app)",
  description: "Ask it to load models, make images, train and export.",
};

export function ConnectorGallery({ catalog, addedIds, query, hasSavedResults, quiet, onPick, onGoogle, onAddUnsloth }: {
  catalog: readonly ConnectorEntry[];
  addedIds: ReadonlySet<string>;
  query: string;
  hasSavedResults: boolean;
  quiet?: boolean;
  onPick: (entry: ConnectorEntry) => void;
  onGoogle: () => void;
  /** Null once this Studio's own server is on. */
  onAddUnsloth?: (() => void) | null;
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
        description: "Gmail · Drive · Calendar · Docs",
        onClick: onGoogle,
      }]
    : [];
  const needle = query.trim().toLowerCase();
  const unsloth =
    onAddUnsloth && (!needle || `${UNSLOTH_APP.label} ${UNSLOTH_APP.description}`.toLowerCase().includes(needle))
      ? [{ id: UNSLOTH_APP_ID, ...UNSLOTH_APP, onClick: onAddUnsloth }]
      : [];
  if (groups.length === 0 && workspace.length === 0 && google.length === 0 && unsloth.length === 0 && !hasSavedResults) {
    return (
      <div role="status" className="flex flex-col items-center gap-2 py-12 text-sm text-muted-foreground">
        <HugeiconsIcon icon={Search01Icon} aria-hidden={true} className="size-6" />
        {t("shell.commandPalette.noResults")}
      </div>
    );
  }
  if ((workspace.length > 0 || google.length > 0 || unsloth.length > 0) && !groups.some((group) => group.id === "popular")) {
    groups.unshift({ id: "popular", items: [] });
  }
  return groups.map((group) => {
    const title =
      group.id === "popular" ? t("settings.connectors.popular") : t("settings.connectors.work");
    const tiles: GalleryTile[] = [
      ...(group.id === "popular" ? workspace : []),
      ...(group.id === "popular"
        ? google.map((entry) => ({ id: entry.id, label: entry.name, description: entry.description, onClick: onGoogle }))
        : []),
      ...group.items.map((entry) => ({
        id: entry.id, label: entry.name, description: entry.description, onClick: () => onPick(entry),
      })),
    ];
    if (group.id === "popular" && unsloth.length > 0) {
      tiles.splice(tiles.findIndex((tile) => tile.id === "gmail") + 1, 0, ...unsloth);
    }
    return <TileSection key={group.id} quiet={quiet} title={title} tiles={tiles} />;
  });
}
