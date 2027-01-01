// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { ChevronLeftStandardIcon } from "@/lib/chevron-icons";
import { useT } from "@/i18n";
import "@/i18n/en/surfaces";
import { useInFlow } from "@/components/flow-dialog";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { ApiProviderLogo } from "@/features/chat";
import {
  CUSTOM_ICON_SHAPE_CLASS,
  appIconKey,
  useProviderIcon,
  useProviderIconShape,
} from "@/features/chat/stores/provider-icons-store";
import { useCopyFeedback } from "@/hooks/use-copy-feedback";
import { cn } from "@/lib/utils";
import { openExternalLink } from "@/lib/open-link";
import { Tick02Icon } from "@/lib/tick-icon";
import { Alert02Icon, ArrowUpRight01Icon, Cancel01Icon, Copy01Icon, Search01Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { toast } from "sonner";
import { serverHost } from "./connector-model";
import { pickForUrl, serverPicks } from "./server-picks";
import { type ReactNode, useEffect, useRef } from "react";

export function SetupStep({ n, title, children, link }: {
  n: number;
  title: string;
  children?: ReactNode;
  link?: { label: string; url: string };
}) {
  return (
    <li className={cn("flex flex-wrap justify-end gap-x-6 gap-y-2 py-4", children ? "items-start" : "items-center")}>
      <div className="flex min-w-[calc(11rem*var(--ui-space-scale,1))] flex-1 basis-0 gap-3">
        {/* -my-0.5 centres the 24px badge on the title's 20px line without moving that line. */}
        <span className="-my-0.5 flex size-6 shrink-0 items-center justify-center rounded-full bg-muted text-xs font-medium text-foreground">
          {n}
        </span>
        <div className="flex min-w-0 flex-1 flex-col gap-1">
          <span className="text-sm font-medium text-foreground">{title}</span>
          {children && (
            <div className="flex min-w-0 flex-col items-stretch gap-2 text-xs leading-relaxed text-muted-foreground">
              {children}
            </div>
          )}
        </div>
      </div>
      {link && (
        <div data-title-line-control={children ? true : undefined} className="flex shrink-0">
          <Button type="button" size="sm" variant="outline" onClick={() => openExternalLink(link.url)}>
            {link.label}
            <HugeiconsIcon icon={ArrowUpRight01Icon} data-icon="inline-end" />
          </Button>
        </div>
      )}
    </li>
  );
}

export function ConnectorSearch({ value, onChange, label }: {
  value: string;
  onChange: (value: string) => void;
  label: string;
}) {
  const t = useT();
  const input = useRef<HTMLInputElement>(null);
  return (
    <div className="relative min-w-0 flex-1">
      <HugeiconsIcon icon={Search01Icon}
        aria-hidden
        className="pointer-events-none absolute start-3.5 top-1/2 size-4 -translate-y-1/2 text-muted-foreground"
      />
      <Input
        ref={input}
        data-connector-search=""
        value={value}
        onChange={(event) => onChange(event.target.value)}
        placeholder={label}
        aria-label={label}
        autoComplete="off"
        onKeyDown={(event) => {
          if (event.key === "Escape" && value && !event.nativeEvent.isComposing) {
            event.stopPropagation();
            event.preventDefault();
            onChange("");
          }
        }}
        className="h-9 px-10 text-sm text-ellipsis"
      />
      {value && (
        <Button
          type="button"
          variant="ghost"
          size="icon-sm"
          className="absolute end-1 top-1/2 size-7 -translate-y-1/2 text-muted-foreground"
          aria-label={t("skills.clearSearch")}
          onClick={() => {
            onChange("");
            input.current?.focus();
          }}
        >
          <HugeiconsIcon icon={Cancel01Icon} className="size-3.5" />
        </Button>
      )}
    </div>
  );
}

export function ConnectorError({ children }: { children: ReactNode }) {
  const inFlow = useInFlow();
  const box = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (inFlow) box.current?.scrollIntoView({ block: "nearest" });
  }, [inFlow]);
  return (
    <div
      ref={box}
      role="alert"
      data-connector-error=""
      className="flex scroll-mb-4 items-start gap-2 rounded-lg bg-destructive/5 px-3 py-2.5 text-sm text-destructive [overflow-wrap:anywhere]"
    >
      <HugeiconsIcon icon={Alert02Icon} className="mt-0.5 size-4 shrink-0" />
      {children}
    </div>
  );
}

export function SubpageHeader({ onBack, parent }: { onBack: () => void; parent?: string }) {
  const t = useT();
  return (
    <header className="flex pe-8 group-data-stacked/settings:pe-0">
      <Button
        type="button"
        variant="ghost"
        size="sm"
        className="-ms-2 h-8 gap-2 px-2 text-xs text-muted-foreground"
        onClick={onBack}
        aria-label={t("tour.back")}
      >
        <HugeiconsIcon icon={ChevronLeftStandardIcon} className="size-4 rtl:rotate-180" />
        {parent ?? t("settings.tabs.connectors")}
      </Button>
    </header>
  );
}

export function ConnectorAddress({ url, docs }: { url: string; docs?: string | null }) {
  const t = useT();
  return (
    <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-muted-foreground">
      <span className="font-mono [overflow-wrap:anywhere]">{serverHost(url)}</span>
      {docs && (
        <button
          type="button"
          onClick={() => openExternalLink(docs)}
          className="inline-flex items-center gap-0.5 rounded-sm font-medium text-foreground underline-offset-2 hover:underline focus-visible:outline-ring"
        >
          {t("settings.agents.docs")}
          <HugeiconsIcon icon={ArrowUpRight01Icon} className="size-3.5" />
        </button>
      )}
    </div>
  );
}

export function FieldRow({ id, label, description, stacked, children }: {
  id?: string;
  label: string;
  description?: ReactNode;
  stacked?: boolean;
  children: ReactNode;
}) {
  return (
    <div
      className={
        stacked
          ? "flex min-w-0 flex-col gap-2"
          : "grid min-w-0 grid-cols-[minmax(0,1fr)_auto] items-center gap-x-4 gap-y-2 py-3 @max-[480px]:grid-cols-1"
      }
    >
      <div className="flex min-w-0 flex-col gap-0.5 empty:hidden">
        {label && (
          <Label htmlFor={id} className="text-sm font-medium">
            {label}
          </Label>
        )}
        {description && (
          <p className="text-xs leading-relaxed text-muted-foreground [overflow-wrap:anywhere]">{description}</p>
        )}
      </div>
      <div className="min-w-0">{children}</div>
    </div>
  );
}

export function CopyField({ id, value, label }: { id: string; value: string; label?: string }) {
  const t = useT();
  const { copied, copy } = useCopyFeedback();
  return (
    <div className="relative">
      <Input
        id={id}
        readOnly
        value={value}
        aria-label={label ?? t("settings.connectors.redirect")}
        onFocus={(event) => event.target.select()}
        dir="ltr"
        className="h-9 pr-10 font-mono text-xs md:text-xs"
      />
      <button
        type="button"
        onClick={async () => {
          if (!(await copy(value))) {
            document.getElementById(id)?.focus();
            toast.error(t("linkMenu.copyFailed"));
          }
        }}
        className="absolute top-1/2 right-1.5 flex size-7 -translate-y-1/2 items-center justify-center rounded-full text-muted-foreground transition-colors hover:text-foreground focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring"
        aria-label={copied ? t("settings.agents.copied") : t("settings.agents.copy")}
        title={copied ? t("settings.agents.copied") : t("settings.agents.copy")}
      >
        <HugeiconsIcon icon={copied ? Tick02Icon : Copy01Icon} className="size-3.5" />
      </button>
    </div>
  );
}

const SVG_LOGO_IDS = new Set([
  "slack", "notion", "hubspot", "zapier", "github", "atlassian", "airtable", "clickup", "intercom",
  "webflow", "stripe", "supabase", "discord", "dropbox", "canva", "monday", "linear", "posthog", "telegram",
  "gmail", "google-drive", "google-calendar", "google-sheets", "google-docs", "google-slides", "context7",
]);

// Google publishes the gradient G only as a PNG.
const PNG_LOGO_IDS = new Set(["google-workspace", "kling-ai", "kling-ai-cn"]);

const DARK_INVERT = new Set(["notion", "github", "intercom"]);
// Multi-colour marks with a black part: `<id>-dark.svg` swaps it for white.
const DARK_VARIANT = new Set(["posthog"]);

export const UNSLOTH_APP_ID = "unsloth-studio";

export function serverLogoId(url: string, connectorId?: string | null): string | null {
  if (connectorId) return connectorId;
  return url.trim().replace(/\/+$/, "") === "https://huggingface.co/mcp" ? "huggingface" : (pickForUrl(url)?.id ?? null);
}

// Bump when replacing a file under connector-logos: Studio serves them with max-age=86400.
const LOGO_VERSION = 6;

function connectorLogoSrc(connectorId: string | null | undefined): string | undefined {
  const base = import.meta.env.BASE_URL;
  if (!connectorId) return undefined;
  if (connectorId === "huggingface") return `${base}hub/profile/logo/hf.svg`;
  if (connectorId === UNSLOTH_APP_ID) return `${base}rounded.png`;
  if (connectorId === "unsloth-docs") return `${base}sticker.png`;
  if (connectorId === "kling-ai" || connectorId === "kling-ai-cn") {
    return `${base}connector-logos/kling-ai.png?v=${LOGO_VERSION}`;
  }
  if (PNG_LOGO_IDS.has(connectorId)) return `${base}connector-logos/${connectorId}.png?v=${LOGO_VERSION}`;
  return SVG_LOGO_IDS.has(connectorId) ? `${base}connector-logos/${connectorId}.svg?v=${LOGO_VERSION}` : undefined;
}

export function AppIcon({ connectorId, name, serverId, large }: {
  connectorId?: string | null;
  name: string;
  serverId?: string | null;
  large?: boolean;
}) {
  const custom = useCustomAppIcon(serverId);
  if (custom) {
    return <img src={custom.src} alt="" title={name} draggable={false} className={cn("shrink-0", large ? "size-16" : "size-10", CUSTOM_ICON_SHAPE_CLASS[custom.shape])} />;
  }
  return <AppIconFrame large={large}><ConnectorLogo connectorId={connectorId} name={name} className={large ? "size-9" : "size-6"} /></AppIconFrame>;
}

export function AppIconFrame({ children, large }: { children: ReactNode; large?: boolean }) {
  return (
    <span className={cn("flex shrink-0 items-center justify-center border border-border/70 bg-background dark:border-white/10 dark:bg-[rgb(255_255_255_/_calc(0.04*var(--contrast-wash-gain,1)))]", large ? "size-16 rounded-2xl" : "size-10 rounded-[10px]")}>
      {children}
    </span>
  );
}

function useCustomAppIcon(serverId: string | null | undefined) {
  const key = serverId ? appIconKey(serverId) : null;
  const src = useProviderIcon(key);
  const shape = useProviderIconShape(key);
  return src ? { src, shape } : null;
}

export function ConnectorLogo({ connectorId, name, className, serverId }: {
  connectorId?: string | null;
  name: string;
  className?: string;
  serverId?: string | null;
}) {
  const custom = useCustomAppIcon(serverId);
  const src = connectorLogoSrc(connectorId);
  if (custom) {
    return (
      <img
        src={custom.src}
        alt=""
        title={name}
        draggable={false}
        className={cn("size-5 shrink-0", CUSTOM_ICON_SHAPE_CLASS[custom.shape], className)}
      />
    );
  }
  const drawn = src ? undefined : serverPicks().find((pick) => pick.id === connectorId)?.icon;
  if (drawn) return <HugeiconsIcon icon={drawn} aria-hidden={true} strokeWidth={1.75} className={cn("size-5 shrink-0", className)} />;
  if (!src) {
    return (
      <ApiProviderLogo
        providerType={`connector:${connectorId ?? name}`}
        name={name}
        title={name}
        className={cn("size-5", className)}
      />
    );
  }
  const imgClass = cn(
    "size-5 shrink-0 object-contain",
    connectorId === "dropbox" && "scale-[1.4]",
    connectorId === "huggingface" && "scale-[1.25]",
    connectorId === UNSLOTH_APP_ID && "rounded-[35%]",
    connectorId && DARK_INVERT.has(connectorId) && "dark:invert",
    className,
  );
  if (connectorId && DARK_VARIANT.has(connectorId)) {
    return (
      <>
        <img src={src} alt="" title={name} draggable={false} className={cn(imgClass, "dark:hidden")} />
        <img
          src={src.replace(".svg?", "-dark.svg?")}
          alt=""
          title={name}
          draggable={false}
          className={cn(imgClass, "hidden dark:block")}
        />
      </>
    );
  }
  return <img src={src} alt="" title={name} draggable={false} className={imgClass} />;
}
