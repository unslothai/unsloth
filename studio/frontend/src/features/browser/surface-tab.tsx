// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  DropdownMenuItem,
  DropdownMenuShortcut,
} from "@/components/ui/dropdown-menu";
import { useShortcutLabel } from "@/features/settings/hooks/use-shortcut";
import type { ShortcutId } from "@/features/settings/lib/keyboard-shortcuts";
import { useT } from "@/i18n";
import { ChevronRightStandardIcon } from "@/lib/chevron-icons";
import { cn } from "@/lib/utils";
import { HugeiconsIcon } from "@hugeicons/react";
import { useBrowserStore } from "./store";
import {
  SURFACE_ORDER,
  type SurfaceEntry,
  type SurfaceId,
  type SurfaceView,
  useSurfaceViews,
} from "./surfaces";

export function SurfaceTabView({
  entry,
  active,
}: { entry: SurfaceEntry; active: boolean }) {
  const view = useSurfaceViews((state) => state.views[entry.surface]);
  if (!view) return null;
  const { component: Body } = view;
  return <Body entry={entry} active={active} />;
}

function ShortcutHint({ id }: { id: ShortcutId }) {
  const label = useShortcutLabel(id);
  return label ? (
    <span className="shrink-0 text-ui-12 text-muted-foreground">{label}</span>
  ) : null;
}

function SurfaceCard({ view, tabId }: { view: SurfaceView; tabId: string }) {
  const t = useT();
  const target = view.useTarget();
  return (
    <button
      type="button"
      disabled={!target}
      onClick={() => {
        if (target) useBrowserStore.getState().openSurface(target, tabId);
      }}
      className={cn(
        "flex min-w-0 items-center gap-3 rounded-lg bg-[color-mix(in_oklab,var(--foreground)_calc(4%*var(--contrast-wash-gain,1)),transparent)] px-5 py-3 text-start transition-colors focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring",
        target
          ? "cursor-pointer hover:bg-[color-mix(in_oklab,var(--foreground)_calc(7%*var(--contrast-wash-gain,1)),transparent)]"
          : "cursor-default opacity-60",
      )}
    >
      <HugeiconsIcon
        icon={view.icon}
        strokeWidth={1.75}
        className="me-1 size-6 shrink-0 text-muted-foreground"
      />
      <span className="min-w-0 flex-1">
        <span className="block text-ui-15 text-foreground">
          {t(view.title)}
        </span>
        <span className="block text-ui-13 text-muted-foreground">
          {t(target ? view.description : view.empty)}
        </span>
      </span>
      {target && view.shortcut ? <ShortcutHint id={view.shortcut} /> : null}
      {target ? (
        <HugeiconsIcon
          icon={ChevronRightStandardIcon}
          strokeWidth={2}
          className="size-4 shrink-0 text-muted-foreground rtl:-scale-x-100"
        />
      ) : null}
    </button>
  );
}

/** The new tab's Open list: each Studio view this chat can show, greyed out while it has nothing yet. */
export function SurfaceLaunchers({
  tabId,
  title,
}: { tabId: string; title: string }) {
  const views = useSurfaceViews((state) => state.views);
  const shown = SURFACE_ORDER.flatMap((id): [SurfaceId, SurfaceView][] => {
    const view = views[id];
    return view ? [[id, view]] : [];
  });
  if (shown.length === 0) return null;
  return (
    <section className="flex flex-col gap-3">
      <div className="flex h-8 items-center">
        <h2 className="text-ui-15 font-medium text-foreground">{title}</h2>
      </div>
      <div className="grid grid-cols-1 gap-3 @lg/browser:grid-cols-2">
        {shown.map(([id, view]) => (
          <SurfaceCard key={id} view={view} tabId={tabId} />
        ))}
      </div>
    </section>
  );
}

function MenuShortcut({ id }: { id: ShortcutId }) {
  const label = useShortcutLabel(id);
  return label ? (
    <DropdownMenuShortcut className="text-ui-11">{label}</DropdownMenuShortcut>
  ) : null;
}

function SurfaceMenuItem({ view }: { view: SurfaceView }) {
  const t = useT();
  const target = view.useTarget();
  if (!target) return null;
  return (
    <DropdownMenuItem
      onSelect={() => useBrowserStore.getState().openSurface(target)}
    >
      <HugeiconsIcon
        icon={view.icon}
        strokeWidth={1.75}
        className="size-icon"
      />
      {t(view.title)}
      {view.shortcut ? <MenuShortcut id={view.shortcut} /> : null}
    </DropdownMenuItem>
  );
}

export function SurfaceMenuItems() {
  const views = useSurfaceViews((state) => state.views);
  return (
    <>
      {SURFACE_ORDER.map((id) => {
        const view = views[id];
        return view ? <SurfaceMenuItem key={id} view={view} /> : null;
      })}
    </>
  );
}
