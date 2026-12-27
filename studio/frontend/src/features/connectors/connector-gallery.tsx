// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { useT } from "@/i18n";
import { Tick02Icon } from "@/lib/tick-icon";
import { cn } from "@/lib/utils";
import { PlusSignIcon, Search01Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon, type IconSvgElement } from "@hugeicons/react";
import type { ComponentProps, ReactNode } from "react";
import type { ConnectorEntry } from "./api";
import { AppIcon, UNSLOTH_APP_ID } from "./connector-layout";
import { buildConnectorGallery, googleAppTiles, googleWorkspaceMatches } from "./connector-model";
import { GOOGLE_WORKSPACE_ID } from "./google-workspace";
import { UNSLOTH_APP, UNSLOTH_TEXT } from "./search-words";
import { ChevronRightStandardIcon } from "@/lib/chevron-icons";

export const APP_ROW_CLASS =
  "group/tile flex min-w-0 items-center gap-4 rounded-xl px-3 py-[calc(15px*var(--ui-space-scale,1))] text-start transition-colors hover:bg-muted/70 focus-visible:bg-muted/70 focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring dark:hover:bg-[rgb(255_255_255_/_calc(0.06*var(--contrast-wash-gain,1)))] dark:focus-visible:bg-[rgb(255_255_255_/_calc(0.06*var(--contrast-wash-gain,1)))]";

export interface GalleryTile {
  id: string;
  label: string;
  description: string;
  icon?: ReactNode;
  added?: boolean;
  onClick: () => void;
}

function Tile({ id, label, description, icon, added, onClick }: GalleryTile) {
  const t = useT();
  return (
    <button type="button" onClick={onClick} data-connector-tile={id} className={APP_ROW_CLASS}>
      {icon ?? <AppIcon connectorId={id} name={label} />}
      <span className="flex min-w-0 flex-1 flex-col gap-[calc(2px*var(--ui-space-scale,1))]">
        <span className="truncate text-ui-15 leading-ui-20 font-medium text-foreground">{label}</span>
        <span className="line-clamp-2 text-sm leading-ui-20 text-muted-foreground">{description}</span>
      </span>
      {added ? (
        <span className="flex shrink-0 items-center gap-1 text-xs text-muted-foreground">
          <HugeiconsIcon icon={Tick02Icon} aria-hidden={true} strokeWidth={2} className="size-3.5 text-primary" />
          {t("chatExtras.projectFiles.added")}
        </span>
      ) : <HugeiconsIcon
        icon={id === GOOGLE_WORKSPACE_ID ? ChevronRightStandardIcon : PlusSignIcon}
        aria-hidden={true}
        strokeWidth={2}
        className="size-4 shrink-0 text-muted-foreground transition-colors group-hover/tile:text-foreground rtl:rotate-180"
      />}
    </button>
  );
}

export function OwnCard({ icon, title, hint, onClick, ...props }: { icon: IconSvgElement; title: string; hint: string } & ComponentProps<"button">) {
  return (
    <button
      type="button" onClick={onClick}
      className="group/own flex w-full min-w-0 items-center gap-4 rounded-2xl border border-primary/25 bg-primary/8 px-4 py-3.5 text-start transition-colors hover:border-primary/45 hover:bg-primary/12 focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring"
      {...props}
    >
      <span className="flex size-10 shrink-0 items-center justify-center rounded-[10px] bg-primary/15 text-primary">
        <HugeiconsIcon icon={icon} aria-hidden={true} strokeWidth={1.75} className="size-5" />
      </span>
      <span className="flex min-w-0 flex-1 flex-col gap-0.5">
        <span className="text-ui-15 leading-ui-20 font-medium text-foreground">{title}</span>
        <span className="text-sm leading-ui-20 text-pretty text-muted-foreground">{hint}</span>
      </span>
      <HugeiconsIcon icon={ChevronRightStandardIcon} aria-hidden={true} strokeWidth={2} className="size-4 shrink-0 text-muted-foreground transition-colors group-hover/own:text-foreground rtl:rotate-180" />
    </button>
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

export function ConnectorGallery({ catalog, addedIds, query, matches, hasSavedResults, empty, quiet, onPick, onGoogle, onAddUnsloth }: {
  catalog: readonly ConnectorEntry[];
  addedIds: ReadonlySet<string>;
  query: string;
  matches?: (text: string) => boolean;
  hasSavedResults: boolean;
  empty?: ReactNode;
  quiet?: boolean;
  onPick: (entry: ConnectorEntry) => void;
  onGoogle: () => void;
  /** Null once this Studio's own server is on. */
  onAddUnsloth?: (() => void) | null;
}) {
  const t = useT();
  const wanted = matches ?? query;
  const groups = buildConnectorGallery(
    catalog.filter((entry) => !addedIds.has(entry.id)),
    wanted,
  );
  const google = googleAppTiles(catalog, wanted).filter((entry) => !addedIds.has(entry.id));
  const workspace = googleWorkspaceMatches(catalog, wanted)
    ? [{
        id: GOOGLE_WORKSPACE_ID,
        label: "Google Workspace",
        description: "Gmail · Drive · Calendar · Docs",
        onClick: onGoogle,
      }]
    : [];
  const needle = query.trim().toLowerCase();
  const unsloth =
    onAddUnsloth && (matches ? matches(UNSLOTH_TEXT) : UNSLOTH_TEXT.includes(needle))
      ? [{ id: UNSLOTH_APP_ID, ...UNSLOTH_APP, onClick: onAddUnsloth }]
      : [];
  if (groups.length === 0 && workspace.length === 0 && google.length === 0 && unsloth.length === 0 && !hasSavedResults) {
    return empty ?? (
      <div role="status" className="flex flex-col items-center gap-2 py-12 text-sm text-muted-foreground">
        <HugeiconsIcon icon={Search01Icon} aria-hidden={true} className="size-6" />
        {t("shell.commandPalette.noResults")}
      </div>
    );
  }
  if ((workspace.length > 0 || google.length > 0 || unsloth.length > 0) && !groups.some((group) => group.id === "popular")) {
    groups.unshift({ id: "popular", items: [] });
  }
  const sections = groups.map((group) => {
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
    return { title, tiles };
  });
  const shown = quiet && needle ? [{ title: t("settings.connectors.apps"), tiles: sections.flatMap((section) => section.tiles) }] : sections;
  return shown.filter((section) => section.tiles.length > 0).map((section) => <TileSection key={section.title} quiet={quiet} {...section} />);
}
