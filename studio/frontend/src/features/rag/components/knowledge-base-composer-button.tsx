// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { ChevronDownStandardIcon } from "@/lib/chevron-icons";
import { Tick02Icon } from "@/lib/tick-icon";
import { HugeiconsIcon } from "@hugeicons/react";
import { FileSearchIcon } from "@/lib/hugeicons-derived";
import { Cancel01Icon } from "@hugeicons/core-free-icons";
import { FileGlyph } from "@/lib/file-icon";
import { DropdownMenu as DropdownMenuPrimitive } from "radix-ui";
import { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";

import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { useIsAccountOwner } from "@/features/auth";
import { useRagToolDisabled } from "@/features/chat/hooks/use-rag-tool-disabled";
import { useSettingsDialogStore } from "@/features/settings";
import { useChatRuntimeStore } from "@/features/chat/stores/chat-runtime-store";
import { pickedKbIds, ragSourceFor } from "@/features/chat/utils/rag-source";
import { cn } from "@/lib/utils";

import {
  listKnowledgeBases,
  subscribeKnowledgeBasesChanged,
} from "../api/rag-api";
import type { KnowledgeBase } from "../types/rag";
import { EmbeddingModelMenuChip, EmbeddingModelMenuList } from "./embedding-model-menu-picker";
import { KnowledgeBaseDialog } from "./knowledge-base-dialog";

/** The name picks this knowledge base alone; the box adds it to the ones picked, or takes it out. */
function KnowledgeBaseMenuRow({
  name,
  picked,
  several,
  onPick,
  onToggle,
}: {
  name: string;
  picked: boolean;
  /** With one knowledge base there is nothing to combine. */
  several: boolean;
  onPick: () => void;
  onToggle: () => void;
}) {
  const tick = (
    <HugeiconsIcon icon={Tick02Icon} strokeWidth={2} className="ml-auto" />
  );
  const item = (
    <DropdownMenuItem
      onSelect={onPick}
      className={cn(
        "relative",
        several && "pr-9",
        picked && "text-primary font-medium",
      )}
    >
      <span className="truncate">{name}</span>
      {picked && !several ? tick : null}
    </DropdownMenuItem>
  );
  if (!several) return item;
  return (
    <div className="menu-row-with-action relative">
      {item}
      <DropdownMenuPrimitive.CheckboxItem
        checked={picked}
        data-row-action={true}
        aria-label={`Also search ${name}`}
        title={picked ? "Stop searching this one" : "Search this one too"}
        onSelect={(event) => {
          // Stay open: several are picked one after another.
          event.preventDefault();
          onToggle();
        }}
        className="group/pick absolute top-1/2 right-1.5 m-0! flex size-6 -translate-y-1/2 cursor-pointer items-center justify-center rounded-md outline-hidden"
      >
        <span
          className={cn(
            "flex size-4 items-center justify-center rounded-[6px] border border-input transition-colors group-data-[highlighted]/pick:border-primary",
            picked && "border-primary bg-primary text-primary-foreground",
          )}
        >
          {picked ? (
            <HugeiconsIcon icon={Tick02Icon} strokeWidth={2} className="size-3.5!" />
          ) : null}
        </span>
      </DropdownMenuPrimitive.CheckboxItem>
    </div>
  );
}

// Dims but stays interactive (so retrieval can be turned off) while the model cannot run it.
export function KnowledgeBaseComposerButton({
  side = "bottom",
  hasFilesPanel = true,
}: {
  side?: "top" | "bottom";
  /** False in Compare, which renders no files panel to show. */
  hasFilesPanel?: boolean;
} = {}) {
  const ragEnabled = useChatRuntimeStore((s) => s.ragEnabled);
  const setRagEnabled = useChatRuntimeStore((s) => s.setRagEnabled);
  const ragDisabled = useRagToolDisabled();
  const ragSource = useChatRuntimeStore((s) => s.ragSource);
  const setRagSource = useChatRuntimeStore((s) => s.setRagSource);
  const ragPanelHidden = useChatRuntimeStore((s) => s.ragPanelHidden);
  const setRagPanelHidden = useChatRuntimeStore((s) => s.setRagPanelHidden);
  const ragPanelFileCount = useChatRuntimeStore((s) => s.ragPanelFileCount);
  // The embedding model is a server setting only the owner can change.
  const isOwner = useIsAccountOwner();

  const [kbs, setKbs] = useState<KnowledgeBase[]>([]);
  const [kbsLoaded, setKbsLoaded] = useState(false);
  const [menuOpen, setMenuOpen] = useState(false);
  // The embedding list replaces the source list in the same menu.
  const [view, setView] = useState<"source" | "embedding">("source");
  const contentRef = useRef<HTMLDivElement>(null);
  const shownViewRef = useRef(view);
  // A swap unmounts the focused item while the menu stays open, which strands focus outside it and
  // kills arrow keys. Focus the new view's first item, as Radix does on open.
  useLayoutEffect(() => {
    if (shownViewRef.current === view) return;
    shownViewRef.current = view;
    contentRef.current
      ?.querySelector<HTMLElement>('[role^="menuitem"]:not([data-disabled])')
      ?.focus();
  }, [view]);
  const [dialogOpen, setDialogOpen] = useState(false);

  // Refreshes overlap; an older answer landing last would restore a deleted KB.
  const latestRefreshRef = useRef(0);
  const refresh = useCallback(async () => {
    const request = ++latestRefreshRef.current;
    try {
      const rows = await listKnowledgeBases();
      if (request === latestRefreshRef.current) setKbs(rows);
    } catch {
      // Keep prior state on failure.
    } finally {
      if (request === latestRefreshRef.current) setKbsLoaded(true);
    }
  }, []);

  useEffect(() => {
    void refresh();
    return subscribeKnowledgeBasesChanged(() => void refresh());
  }, [refresh]);

  // Gate on kbsLoaded, not kbs.length: deleting the last KB empties the list and would leave a
  // ghost kb_id selected.
  useEffect(() => {
    if (!kbsLoaded) return;
    const picked = pickedKbIds(ragSource);
    const left = picked.filter((id) => kbs.some((kb) => kb.id === id));
    if (left.length < picked.length) setRagSource(ragSourceFor(left));
  }, [kbs, kbsLoaded, ragSource, setRagSource]);

  if (!ragEnabled) return null;
  const picked = pickedKbIds(ragSource);

  return (
    <>
      <DropdownMenu
        open={menuOpen}
        onOpenChange={(open) => {
          setMenuOpen(open);
          if (open) void refresh();
          else setView("source");
        }}
      >
        <DropdownMenuTrigger asChild={true}>
          <button
            type="button"
            className="composer-pill-btn"
            data-pill-label="Files"
            data-active={ragDisabled ? "false" : "true"}
            aria-label="Retrieval source"
          >
            <span
              role="button"
              aria-label="Turn off retrieval"
              tabIndex={-1}
              onPointerDown={(e) => {
                if (e.currentTarget.closest('[data-pill-compact="true"]')) return;
                e.stopPropagation();
              }}
              onClick={(e) => {
                if (e.currentTarget.closest('[data-pill-compact="true"]')) return;
                e.stopPropagation();
                setRagEnabled(false);
              }}
              className="composer-pill-glyph cursor-pointer"
            >
              <HugeiconsIcon
                icon={FileSearchIcon}
                strokeWidth={2}
                className="size-[calc(15px*var(--ui-space-scale,1))]"
              />
              <HugeiconsIcon icon={Cancel01Icon} className="composer-pill-x" />
            </span>
            <span>Files</span>
            <HugeiconsIcon icon={ChevronDownStandardIcon} strokeWidth={1.5} className="composer-pill-caret size-[calc(15px*var(--ui-space-scale,1))]" />
          </button>
        </DropdownMenuTrigger>
        <DropdownMenuContent
          ref={contentRef}
          side={side}
          align="start"
          sideOffset={2}
          avoidCollisions={true}
          className={
            isOwner
              ? "unsloth-plus-menu mcp-menu w-[calc(320px*var(--ui-space-scale,1))]"
              : "unsloth-plus-menu mcp-menu w-[calc(232px*var(--ui-space-scale,1))]"
          }
        >
          {isOwner && view === "embedding" ? (
            <EmbeddingModelMenuList onBack={() => setView("source")} />
          ) : (
            <>
            {/* The way back to a panel its X hid, while retrieval carries on. */}
            {ragPanelHidden && hasFilesPanel ? (
              <>
                <DropdownMenuItem onSelect={() => setRagPanelHidden(false)} className="gap-2.5">
                  <FileGlyph strokeWidth={1.75} />
                  <span className="truncate">Show files</span>
                  {ragPanelFileCount > 0 ? (
                    <span className="inline-flex h-5 min-w-5 shrink-0 items-center justify-center rounded-full bg-muted px-1.5 text-ui-12 font-medium tabular-nums text-muted-foreground">
                      {ragPanelFileCount}
                    </span>
                  ) : null}
                </DropdownMenuItem>
                <DropdownMenuSeparator />
              </>
            ) : null}
            <DropdownMenuLabel className="flex items-center justify-between gap-3">
              <span className="shrink-0">Retrieve from</span>
              {isOwner ? <EmbeddingModelMenuChip onOpen={() => setView("embedding")} /> : null}
            </DropdownMenuLabel>
            <DropdownMenuItem
              onSelect={() => setRagSource({ type: "thread" })}
              className={
                ragSource.type === "thread"
                  ? "relative text-primary font-medium"
                  : "relative"
              }
            >
              <span className="truncate">This thread's documents</span>
              {ragSource.type === "thread" ? (
                <HugeiconsIcon
                  icon={Tick02Icon}
                  strokeWidth={2}
                  className="ml-auto"
                />
              ) : null}
            </DropdownMenuItem>
            {kbs.length > 0 ? <DropdownMenuSeparator /> : null}
            {kbs.map((kb) => (
              <KnowledgeBaseMenuRow
                key={kb.id}
                name={kb.name}
                picked={picked.includes(kb.id)}
                several={kbs.length > 1}
                onPick={() => setRagSource(ragSourceFor([kb.id]))}
                onToggle={() =>
                  setRagSource(
                    ragSourceFor(
                      picked.includes(kb.id)
                        ? picked.filter((id) => id !== kb.id)
                        : [...picked, kb.id],
                    ),
                  )
                }
              />
            ))}
            <DropdownMenuSeparator />
            <DropdownMenuItem
              onSelect={() => {
                setMenuOpen(false);
                setDialogOpen(true);
              }}
            >
              Manage knowledge bases…
            </DropdownMenuItem>
            <DropdownMenuItem
              onSelect={() => {
                setMenuOpen(false);
                useSettingsDialogStore.getState().openDialog("knowledge");
              }}
            >
              Open Knowledge in Settings
            </DropdownMenuItem>
            </>
          )}
        </DropdownMenuContent>
      </DropdownMenu>
      <KnowledgeBaseDialog
        open={dialogOpen}
        onOpenChange={setDialogOpen}
      />
    </>
  );
}
