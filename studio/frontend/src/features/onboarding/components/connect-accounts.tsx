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

const ACCOUNTS: {
  type: string;
  label: TranslationKey;
  body: TranslationKey;
}[] = [
  {
    type: "openai_codex",
    label: "onboarding.connect.chatgpt",
    body: "onboarding.connect.chatgptBody",
  },
  {
    type: "anthropic",
    label: "onboarding.connect.claude",
    body: "onboarding.connect.claudeBody",
  },
];

function isConnected(provider: ExternalProviderConfig | undefined): boolean {
  if (!provider) return false;
  return provider.authKind === "chatgpt_oauth"
    ? provider.authStatus === "connected"
    : provider.hasApiKey === true;
}

export function ConnectAccounts() {
  const t = useT();
  const providers = useExternalProvidersStore((s) => s.providers);
  return (
    <div className="mt-6">
      <div className="mb-3">
        <div className="text-sm font-semibold">
          {t("onboarding.connect.title")}
        </div>
        <div className="text-muted-foreground mt-1 text-xs leading-relaxed">
          {t("onboarding.connect.body")}
        </div>
      </div>
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
        {ACCOUNTS.map((account) => {
          const provider = providers.find(
            (p) => (p.backendProviderType ?? p.providerType) === account.type,
          );
          const connected = isConnected(provider);
          return (
            <div
              key={account.type}
              className="bg-muted/40 rounded-2xl px-4 py-3"
            >
              <div className="flex items-center gap-3">
                <span className="bg-muted flex size-8 shrink-0 items-center justify-center rounded-full">
                  <ApiProviderLogo
                    providerType={account.type}
                    className="size-4"
                  />
                </span>
                <div className="min-w-0 flex-1 truncate text-sm font-medium">
                  {t(account.label)}
                </div>
                {connected ? (
                  <span className="text-muted-foreground flex shrink-0 items-center gap-1.5 text-xs font-medium">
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
                    className="h-7 shrink-0 rounded-full px-3.5 text-xs font-medium"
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
              <div className="text-muted-foreground mt-2 text-xs leading-snug">
                {t(account.body)}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
