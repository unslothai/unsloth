// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useT } from "@/i18n";
import { cn } from "@/lib/utils";
import { ChevronRightStandardIcon } from "@/lib/chevron-icons";
import { PlusSignIcon, Search01Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useState } from "react";
import type { ConnectorEntry } from "./api";
import { AppIcon } from "./connector-layout";
import { buildConnectorGallery, googleWorkspaceMatches } from "./connector-model";
import { GOOGLE_WORKSPACE_ID } from "./google-workspace";

// Each section opens on this many apps; its heading shows the rest.
const PREVIEW = 6;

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
        icon={id === GOOGLE_WORKSPACE_ID ? ChevronRightStandardIcon : PlusSignIcon}
        aria-hidden={true}
        className="size-5 shrink-0 text-muted-foreground transition-colors group-hover/tile:text-foreground rtl:rotate-180"
      />
    </button>
  );
}

export function AppSectionHeading({ title, expanded, onToggle }: {
  title: string;
  expanded?: boolean;
  onToggle?: () => void;
}) {
  if (!onToggle) {
    return <h2 className="font-heading text-lg font-semibold text-foreground">{title}</h2>;
  }
  return (
    <h2>
      <button
        type="button"
        aria-expanded={expanded}
        onClick={onToggle}
        className="flex items-center gap-1.5 rounded-sm font-heading text-lg font-semibold text-foreground focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring"
      >
        {title}
        <HugeiconsIcon
          icon={ChevronRightStandardIcon}
          aria-hidden={true}
          className={cn("size-4 text-muted-foreground transition-transform rtl:rotate-180", expanded && "rotate-90 rtl:rotate-90")}
        />
      </button>
    </h2>
  );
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
  const [expanded, setExpanded] = useState<ReadonlySet<string>>(new Set());
  const groups = buildConnectorGallery(
    catalog.filter((entry) => !addedIds.has(entry.id)),
    query,
  );
  const google = catalog.filter((entry) => entry.category === "google");
  const showGoogle = googleWorkspaceMatches(catalog, query);
  if (!groups.length && !showGoogle && !hasSavedResults) {
    return (
      <div role="status" className="flex flex-col items-center gap-2 py-12 text-sm text-muted-foreground">
        <HugeiconsIcon icon={Search01Icon} aria-hidden className="size-6" />
        {t("shell.commandPalette.noResults")}
      </div>
    );
  }
  if (showGoogle && !groups.some((group) => group.id === "popular")) {
    groups.unshift({ id: "popular", items: [] });
  }
  const searching = query.trim().length > 0;
  return groups.map((group) => {
    const title =
      group.id === "popular" ? t("settings.connectors.popular") : t("settings.connectors.work");
    const tiles = [
      ...(group.id === "popular" && showGoogle
        ? [{
            id: GOOGLE_WORKSPACE_ID,
            label: "Google Workspace",
            description: google.map((entry) => entry.name.replace(/^Google /, "")).join(" · "),
            onClick: onGoogle,
          }]
        : []),
      ...group.items.map((entry) => ({
        id: entry.id, label: entry.name, description: entry.description, onClick: () => onPick(entry),
      })),
    ];
    const open = searching || expanded.has(group.id);
    const toggle = searching || tiles.length <= PREVIEW ? undefined : () =>
      setExpanded((current) => {
        const next = new Set(current);
        if (next.has(group.id)) next.delete(group.id);
        else next.add(group.id);
        return next;
      });
    return (
      <section key={group.id} data-settings-label={title} className="flex flex-col gap-2">
        <AppSectionHeading title={title} expanded={open} onToggle={toggle} />
        <div className="-mx-3 grid grid-cols-1 gap-x-4 gap-y-1 @min-[570px]:grid-cols-2">
          {(open ? tiles : tiles.slice(0, PREVIEW)).map((tile) => (
            <Tile key={tile.id} {...tile} />
          ))}
        </div>
      </section>
    );
  });
}
