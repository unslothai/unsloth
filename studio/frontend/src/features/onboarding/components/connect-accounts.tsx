// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import { ApiProviderLogo } from "@/features/chat/api-provider-logo";
import {
  type ExternalProviderConfig,
  newConnectionRequest,
} from "@/features/chat/external-providers";
import { useExternalProvidersStore } from "@/features/chat/stores/external-providers-store";
import { useSettingsDialogStore } from "@/features/settings/stores/settings-dialog-store";
import { type TranslationKey, useT } from "@/i18n";
import { Tick02Icon } from "@/lib/tick-icon";
import { HugeiconsIcon } from "@hugeicons/react";
import type { ReactNode } from "react";
import { cn } from "@/lib/utils";
import { LIGHT_CARD } from "../lib/card";

const ACCOUNTS: {
  type: string;
  label: TranslationKey;
}[] = [
  {
    type: "openai_codex",
    label: "onboarding.connect.chatgpt",
  },
  {
    type: "anthropic",
    label: "onboarding.connect.claude",
  },
];

function isConnected(provider: ExternalProviderConfig | undefined): boolean {
  if (!provider) return false;
  return provider.authKind === "chatgpt_oauth"
    ? provider.authStatus === "connected"
    : provider.hasApiKey === true;
}

export function ConnectAccounts({ children }: { children?: ReactNode }) {
  const t = useT();
  const providers = useExternalProvidersStore((s) => s.providers);
  return (
    <div className="mt-8">
      <div className="mb-4">
        <div className="text-sm font-semibold">
          {t("onboarding.done.more")}
        </div>
        <div className="text-muted-foreground mt-1 text-xs leading-relaxed">
          {t("onboarding.done.moreBody")}
        </div>
      </div>
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
        {ACCOUNTS.map((account) => {
          const provider = providers.find(
            (p) => (p.backendProviderType ?? p.providerType) === account.type,
          );
          const connected = isConnected(provider);
          return (
            <div key={account.type} className={cn("flex items-center gap-2.5 rounded-2xl px-3.5 py-2.5 dark:bg-muted/40 dark:shadow-none", LIGHT_CARD)}>
              <ApiProviderLogo
                providerType={account.type}
                className="size-5 shrink-0"
              />
              {/* Up 1px: centred on capitals, mostly lowercase labels read low. */}
              <div className="min-w-0 flex-1 -translate-y-px truncate text-[0.9375rem] font-medium">
                {t(account.label)}
              </div>
              {connected ? (
                <span className="text-muted-foreground flex shrink-0 items-center gap-1.5 text-sm font-medium">
                  <HugeiconsIcon
                    icon={Tick02Icon}
                    className="size-3.5"
                    strokeWidth={2.5}
                  />
                  {t("onboarding.connect.connected")}
                </span>
              ) : (
                <Button
                  variant="muted"
                  size="sm"
                  className="h-8 shrink-0 rounded-full px-4 text-sm font-medium"
                  onClick={() =>
                    useSettingsDialogStore
                      .getState()
                      .openConnectionSettings(
                        provider?.id ?? newConnectionRequest(account.type),
                      )
                  }
                >
                  {t("onboarding.connect.connect")}
                </Button>
              )}
            </div>
          );
        })}
        {children}
      </div>
    </div>
  );
}
