// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useT } from "@/i18n";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Tick02Icon } from "@/lib/tick-icon";
import { Copy01Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { ArrowLeftIcon } from "lucide-react";
import { type ReactNode, useState } from "react";

export function SubpageHeader({ title, onBack }: { title: string; onBack: () => void }) {
  const t = useT();
  return (
    <header className="flex items-center gap-2 pr-8">
      <Button
        type="button"
        variant="ghost"
        size="icon-sm"
        className="-ml-2 size-8"
        onClick={onBack}
        aria-label={t("tour.back")}
        title={t("tour.back")}
      >
        <ArrowLeftIcon className="size-4 rtl:rotate-180" />
      </Button>
      <div className="flex min-w-0 items-center gap-2 leading-none">
        <span className="text-xs font-medium text-muted-foreground">{t("settings.tabs.connectors")}</span>
        <span className="size-1 rounded-full bg-muted-foreground/35" />
        <span className="truncate text-xs font-medium text-muted-foreground" title={title}>
          {title}
        </span>
      </div>
    </header>
  );
}

export function FieldRow({
  id,
  label,
  description,
  children,
}: {
  id?: string;
  label: string;
  description?: ReactNode;
  children: ReactNode;
}) {
  return (
    <div className="grid grid-cols-[minmax(140px,1fr)_minmax(0,calc(320px*var(--ui-space-scale,1)))] items-start gap-4 py-3 @max-[520px]:grid-cols-1">
      <div className="flex min-w-0 flex-col gap-0.5">
        <Label htmlFor={id} className="text-sm font-medium">
          {label}
        </Label>
        {description ? (
          <p className="text-xs leading-snug text-muted-foreground">{description}</p>
        ) : null}
      </div>
      <div className="mt-[var(--ui-title-cap-inset)] min-w-0 @max-[520px]:mt-0">{children}</div>
    </div>
  );
}

export function CopyField({ id, value }: { id: string; value: string }) {
  const t = useT();
  const [copied, setCopied] = useState(false);
  return (
    <div className="relative">
      <Input id={id} readOnly={true} value={value} className="h-9 pr-9 font-mono text-xs" />
      <button
        type="button"
        onClick={() => {
          void navigator.clipboard?.writeText(value).then(() => {
            setCopied(true);
            window.setTimeout(() => setCopied(false), 1500);
          });
        }}
        className="absolute top-1/2 right-1.5 flex size-6 -translate-y-1/2 items-center justify-center rounded-full text-muted-foreground transition-colors hover:text-foreground focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring"
        aria-label={copied ? t("settings.agents.copied") : t("settings.agents.copy")}
        title={copied ? t("settings.agents.copied") : t("settings.agents.copy")}
      >
        <HugeiconsIcon icon={copied ? Tick02Icon : Copy01Icon} className="size-3.5" />
      </button>
    </div>
  );
}
