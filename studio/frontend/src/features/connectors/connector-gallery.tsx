// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useT } from "@/i18n";
import { cn } from "@/lib/utils";
import { ChevronRightStandardIcon } from "@/lib/chevron-icons";
import { PlusSignIcon, Search01Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import type { ConnectorEntry } from "./api";
import { ConnectorLogo } from "./connector-layout";
import { buildConnectorGallery, googleWorkspaceMatches } from "./connector-model";
import { GOOGLE_WORKSPACE_ID } from "./google-workspace";

function Tile({ id, label, description, onClick }: {
  id: string;
  label: string;
  description: string;
  onClick: () => void;
}) {
  return (
    <button
      type="button"
      onClick={onClick}
      data-connector-tile={id}
      className={cn(
        "group/tile flex min-w-0 items-center gap-3 rounded-xl border border-border/75 bg-background px-4 py-3.5 text-start transition-colors hover:border-border hover:bg-muted/40 dark:border-transparent dark:bg-[rgb(255_255_255_/_calc(0.06*var(--contrast-wash-gain,1)))] dark:hover:bg-[rgb(255_255_255_/_calc(0.1*var(--contrast-wash-gain,1)))] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring",
        id === GOOGLE_WORKSPACE_ID && "col-span-full",
      )}
    >
      <ConnectorLogo connectorId={id} name={label} className="size-5" />
      <span className="flex min-w-0 flex-1 flex-col gap-0.5">
        <span className="text-sm font-medium">{label}</span>
        <span className="text-xs leading-relaxed text-muted-foreground">{description}</span>
      </span>
      <HugeiconsIcon
        icon={id === GOOGLE_WORKSPACE_ID ? ChevronRightStandardIcon : PlusSignIcon}
        aria-hidden
        className="size-4 shrink-0 text-muted-foreground transition-colors group-hover/tile:text-foreground rtl:rotate-180"
      />
    </button>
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
  return groups.map((group) => {
    const title =
      group.id === "popular" ? t("settings.connectors.popular") : t("settings.connectors.work");
    return (
      <section key={group.id} data-settings-label={title} className="flex flex-col gap-3">
        <h2 className="settings-heading font-heading text-base font-semibold">{title}</h2>
        <div className="grid grid-cols-1 gap-2.5 @min-[570px]:grid-cols-2">
          {group.id === "popular" && showGoogle && (
            <Tile
              id={GOOGLE_WORKSPACE_ID}
              label="Google Workspace"
              description={google.map((entry) => entry.name.replace(/^Google /, "")).join(" · ")}
              onClick={onGoogle}
            />
          )}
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
