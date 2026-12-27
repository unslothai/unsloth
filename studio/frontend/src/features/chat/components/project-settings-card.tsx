// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import { FOLDER_CARD_CLASS, FOLDER_ROW_CLASS } from "@/features/rag/components/linked-folders-manager";
import { useT } from "@/i18n";
import { cn } from "@/lib/utils";
import { Children, type ReactNode, type Ref, useState } from "react";

const SHOWN_ROWS = 6;

export function ProjectSettingsSection({ title, hint, action, children, ref }: {
  title: string;
  hint?: string;
  action?: { label: string; run: () => void };
  children: ReactNode;
  ref?: Ref<HTMLElement>;
}) {
  return (
    <section ref={ref} aria-label={title} className="flex min-w-0 flex-col gap-2.5">
      <div className="flex min-h-8 items-end justify-between gap-4">
        <div className="flex min-w-0 flex-col gap-0.5">
          <h3 className="text-ui-15 font-medium text-foreground">{title}</h3>
          {hint && <p className="text-ui-13 text-muted-foreground">{hint}</p>}
        </div>
        {action && (
          <Button type="button" variant="ghost" size="sm" className="-me-2 shrink-0 text-muted-foreground" onClick={action.run}>
            {action.label}
          </Button>
        )}
      </div>
      {children}
    </section>
  );
}

export function ProjectSettingsMore({ count, onClick }: { count: number; onClick: () => void }) {
  const t = useT();
  return (
    <button
      type="button"
      className={cn(FOLDER_ROW_CLASS, "w-full justify-center text-ui-13 text-muted-foreground transition-colors hover:text-foreground focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-inset focus-visible:ring-ring")}
      onClick={onClick}
    >
      {t("shell.navigation.showMore")} ({count})
    </button>
  );
}

export function ProjectSettingsCard({ limit = SHOWN_ROWS, children }: { limit?: number | null; children: ReactNode }) {
  const [all, setAll] = useState(false);
  const rows = Children.toArray(children);
  const cut = limit !== null && !all && rows.length > limit + 1;
  return (
    <div className={FOLDER_CARD_CLASS}>
      {cut ? rows.slice(0, limit) : rows}
      {cut && <ProjectSettingsMore count={rows.length - limit} onClick={() => setAll(true)} />}
    </div>
  );
}

export function ProjectSettingsRow({ icon, label, detail, badge, title, children }: {
  icon?: ReactNode;
  label: ReactNode;
  detail?: string;
  badge?: ReactNode;
  title?: string;
  children?: ReactNode;
}) {
  return (
    <div className={cn(FOLDER_ROW_CLASS, "min-h-13 px-4")} title={title}>
      {icon}
      <div className="flex min-w-0 flex-1 flex-col">
        <span className="flex min-w-0 items-center gap-2">
          <span className="min-w-0 truncate text-sm text-foreground">{label}</span>
          {badge}
        </span>
        {detail && <span className="text-ui-12p5 text-muted-foreground">{detail}</span>}
      </div>
      {children && <div className="flex shrink-0 items-center gap-3">{children}</div>}
    </div>
  );
}

export function ProjectSettingsEmpty({ text, action }: { text: string; action?: { label: string; run: () => void } }) {
  return (
    <div className={cn(FOLDER_ROW_CLASS, "min-h-13 justify-between px-4 text-ui-13 text-muted-foreground")}>
      {text}
      {action && (
        <Button type="button" variant="outline" size="sm" className="shrink-0" onClick={action.run}>
          {action.label}
        </Button>
      )}
    </div>
  );
}
