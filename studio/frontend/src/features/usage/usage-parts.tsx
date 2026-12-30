// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { RecordedModelMark } from "@/components/assistant-ui/composer-model-picker/composer-model-picker";
import { ApiProviderLogo } from "@/features/chat/api-provider-logo";
import {
  formatCompactNumber,
  formatFullNumber,
} from "@/features/profile/utils/stats-format";
import { resolveOwnerProviderLogo } from "@/features/hub";
import { type Locale, useLocale } from "@/i18n";
import { cn } from "@/lib/utils";
import { ComputerIcon, UnavailableIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import type { ReactElement, ReactNode } from "react";
import {
  LOCAL_PROVIDER,
  TOKEN_KINDS,
  type UsageMetric,
  type UsageModel,
  type UsageProvider,
  type UsageTokens,
  amountsByKind,
  formatCost,
} from "./usage-report";

export const SURFACE = "elevated-card bg-card";

export function formatAmount(
  value: number,
  metric: UsageMetric,
  locale: Locale,
  exact = false,
): string {
  if (metric === "cost") {
    return formatCost(value, locale);
  }
  return exact
    ? formatFullNumber(value, locale)
    : formatCompactNumber(value, locale);
}

export function costLabel(
  tokens: UsageTokens,
  provider: string | undefined,
  locale: Locale,
): string {
  if (tokens.cost) {
    return formatCost(tokens.cost.total, locale);
  }
  return provider === LOCAL_PROVIDER ? "Free" : "No price";
}

export function ProviderMark({
  provider,
  className = "size-4",
}: {
  provider: Pick<UsageProvider, "id" | "kind" | "label"> | undefined;
  className?: string;
}): ReactElement {
  if (provider?.kind && provider.kind !== LOCAL_PROVIDER) {
    return (
      <ApiProviderLogo
        providerType={provider.kind}
        providerId={provider.id}
        name={provider.label}
        className={className}
      />
    );
  }
  return (
    <HugeiconsIcon
      icon={provider?.kind === LOCAL_PROVIDER ? ComputerIcon : UnavailableIcon}
      strokeWidth={1.75}
      className={cn("shrink-0 text-muted-foreground", className)}
      aria-hidden={true}
    />
  );
}

export function ModelMark({
  model,
  provider,
}: {
  model: UsageModel;
  provider: UsageProvider | undefined;
}): ReactElement {
  const id = model.detail ?? model.label;
  const name = (id.split("/").pop() ?? id).split(":")[0];
  const maker = resolveOwnerProviderLogo("unsloth", name);
  if (!maker && model.provider !== LOCAL_PROVIDER) {
    return <ProviderMark provider={provider} className="size-4.5" />;
  }
  return (
    <span className="flex size-4.5 shrink-0 items-center justify-center [&>*]:size-4.5!">
      <RecordedModelMark
        modelId={maker ? `unsloth/${name}` : id}
        label={model.label}
      />
    </span>
  );
}

export function UsageStat({
  label,
  value,
  title,
  hint,
}: {
  label: string;
  value: string;
  title?: string;
  hint?: ReactNode;
}): ReactElement {
  return (
    <div className="flex min-w-0 flex-col gap-0.5" title={title}>
      <span className="truncate text-ui-12 text-muted-foreground">{label}</span>
      <span className="truncate font-heading text-ui-21 font-semibold leading-tight tracking-[-0.02em] tabular-nums text-foreground">
        {value}
      </span>
      {hint ? (
        <span className="truncate text-ui-11 text-muted-foreground">
          {hint}
        </span>
      ) : null}
    </div>
  );
}

export function KindBar({
  tokens,
  metric,
}: {
  tokens: UsageTokens;
  metric: UsageMetric;
}): ReactElement | null {
  const locale = useLocale();
  const parts = amountsByKind(tokens, metric);
  if (parts.length === 0) {
    return null;
  }
  return (
    <div className="flex min-w-0 flex-col gap-3">
      <h3 className="text-ui-13 font-medium text-foreground">
        {metric === "cost" ? "Cost by type" : "Tokens by type"}
      </h3>
      <div className="flex h-2.5 gap-0.5 overflow-hidden rounded-full">
        {parts.map(({ kind, value }) => (
          <span
            key={kind}
            className="h-full min-w-1 rounded-[2px]"
            style={{
              flexGrow: value,
              flexBasis: 0,
              backgroundColor: TOKEN_KINDS[kind].color,
            }}
          />
        ))}
      </div>
      <ul className="flex flex-wrap gap-x-5 gap-y-1 text-ui-12">
        {parts.map(({ kind, value }) => (
          <li key={kind} className="flex items-center gap-1.5">
            <span
              className="size-2 rounded-[2px]"
              style={{ backgroundColor: TOKEN_KINDS[kind].color }}
            />
            <span className="text-muted-foreground">
              {TOKEN_KINDS[kind].label}
            </span>
            <span
              className="tabular-nums text-foreground"
              title={formatAmount(value, metric, locale, true)}
            >
              {formatAmount(value, metric, locale)}
            </span>
          </li>
        ))}
      </ul>
    </div>
  );
}
