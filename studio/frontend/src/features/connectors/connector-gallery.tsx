// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Input } from "@/components/ui/input";
import { SettingsSection } from "@/features/settings/components/settings-section";
import { Tick02Icon } from "@/lib/tick-icon";
import { cn } from "@/lib/utils";
import { DashboardSquare01Icon, PlusSignIcon, Search01Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { type ReactNode, useMemo, useState } from "react";
import type { ConnectorEntry } from "./api";
import { ConnectorLogo } from "./connector-logo";
import { buildConnectorGallery, googleWorkspaceMatches } from "./connector-model";
import { GOOGLE_WORKSPACE_ID } from "./google-workspace";

function Tile({
  label,
  description,
  added,
  logo,
  onClick,
  testId,
}: {
  label: string;
  description: string;
  added: boolean;
  logo: ReactNode;
  onClick: () => void;
  testId: string;
}) {
  return (
    <button
      type="button"
      onClick={onClick}
      data-connector-tile={testId}
      className="group/tile flex min-w-0 items-center gap-3 rounded-2xl px-3 py-2.5 text-left transition-colors hover:bg-accent focus-visible:bg-accent focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring"
    >
      <span className="flex size-5 shrink-0 items-center justify-center">{logo}</span>
      <span className="flex min-w-0 flex-1 flex-col">
        <span className="truncate text-sm font-medium text-foreground">{label}</span>
        <span className="truncate text-xs text-muted-foreground" title={description}>
          {description}
        </span>
      </span>
      <span
        className={cn(
          "flex h-5 min-w-5 shrink-0 items-center justify-center gap-1 text-ui-11 text-muted-foreground",
          !added &&
            "opacity-0 transition-opacity group-hover/tile:opacity-100 group-focus-visible/tile:opacity-100",
        )}
      >
        <HugeiconsIcon icon={added ? Tick02Icon : PlusSignIcon} className="size-3.5" />
        {added ? "Added" : null}
      </span>
    </button>
  );
}

export function ConnectorGallery({
  catalog,
  addedIds,
  loading,
  onPick,
  onCustom,
  onGoogle,
  googleConnected,
}: {
  catalog: readonly ConnectorEntry[];
  addedIds: ReadonlySet<string>;
  loading: boolean;
  onPick: (entry: ConnectorEntry) => void;
  onCustom: () => void;
  onGoogle: () => void;
  googleConnected: number;
}) {
  const [query, setQuery] = useState("");
  const groups = useMemo(() => buildConnectorGallery(catalog, query), [catalog, query]);
  const showCustom = !query.trim() || "custom connector url mcp server".includes(query.trim().toLowerCase());
  const showGoogle = googleWorkspaceMatches(catalog, query);
  const googleTile = (
    <Tile
      testId={GOOGLE_WORKSPACE_ID}
      label="Google Workspace"
      description="Gmail, Drive, Calendar, Sheets, Docs and Slides."
      added={googleConnected > 0}
      logo={<ConnectorLogo connectorId={GOOGLE_WORKSPACE_ID} name="Google Workspace" />}
      onClick={onGoogle}
    />
  );
  return (
    <SettingsSection
      title="Add a connector"
      action={
        <div className="relative w-80 max-sm:w-44">
          <HugeiconsIcon
            icon={Search01Icon}
            className="pointer-events-none absolute top-1/2 left-3 size-4 -translate-y-1/2 text-muted-foreground"
            aria-hidden="true"
          />
          <Input
            value={query}
            onChange={(event) => setQuery(event.target.value)}
            placeholder="Search connectors"
            aria-label="Search connectors"
            className="h-control pl-9"
          />
        </div>
      }
    >
      {groups.length === 0 && !showCustom && !showGoogle ? (
        <p className="py-3 text-xs text-muted-foreground">
          {loading
            ? "Loading connectors"
            : "No connector matches. Custom connector works with any remote MCP server."}
        </p>
      ) : (
        <div className="-mx-3 flex flex-col gap-4 pt-3">
          {groups.map((group, index) => (
            <div key={group.id} className="flex flex-col gap-0.5">
              {index === 0 && group.id === "popular" ? null : (
                <span className="px-3 pb-1 text-ui-11 font-medium text-muted-foreground/80">
                  {group.label}
                </span>
              )}
              <div className="grid grid-cols-2 gap-x-2 gap-y-1 max-sm:grid-cols-1">
                {group.id === "popular" && showGoogle ? googleTile : null}
                {group.items.map((entry) => (
                  <Tile
                    key={entry.id}
                    testId={entry.id}
                    label={entry.name}
                    description={entry.description}
                    added={addedIds.has(entry.id)}
                    logo={<ConnectorLogo connectorId={entry.id} name={entry.name} />}
                    onClick={() => onPick(entry)}
                  />
                ))}
                {group.id === "popular" && showCustom ? (
                  <Tile
                    testId="custom"
                    label="Custom connector"
                    description="Any remote MCP server by URL."
                    added={false}
                    logo={
                      <HugeiconsIcon
                        icon={DashboardSquare01Icon}
                        className="size-5 text-muted-foreground"
                      />
                    }
                    onClick={onCustom}
                  />
                ) : null}
              </div>
            </div>
          ))}
          {groups.every((group) => group.id !== "popular") && (showCustom || showGoogle) ? (
            <div className="grid grid-cols-2 gap-x-2 gap-y-1 max-sm:grid-cols-1">
              {showGoogle ? googleTile : null}
              {showCustom ? (
              <Tile
                testId="custom"
                label="Custom connector"
                description="Any remote MCP server by URL."
                added={false}
                logo={
                  <HugeiconsIcon icon={DashboardSquare01Icon} className="size-5 text-muted-foreground" />
                }
                onClick={onCustom}
              />
              ) : null}
            </div>
          ) : null}
        </div>
      )}
    </SettingsSection>
  );
}
