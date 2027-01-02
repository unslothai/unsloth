// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { SETTINGS_PAGE_HEADER } from "@/features/settings/components/settings-page-header";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { useNavigate } from "@tanstack/react-router";
import { ApiIcon, ArrowUpRight01Icon } from "@hugeicons/core-free-icons";
import { ArrowRightIcon } from "lucide-react";
import { HugeiconsIcon } from "@hugeicons/react";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { useIsAccountOwner } from "@/features/auth";
import { cn } from "@/lib/utils";
import { translate, useT } from "@/i18n";
import { AnimatePresence, motion, useReducedMotion } from "motion/react";
import { useCallback, useEffect, useState } from "react";
import {
  type ApiKey,
  type ApiKeyAccess,
  createApiKey,
  fetchApiKeys,
  renameApiKey,
  revokeApiKey,
  updateApiKeyAccess,
} from "../api/api-keys";
import { apiKeyActionMessage } from "../components/api-key-action-message";
import {
  ApiKeyRow,
  ApiKeyTableHeader,
  TOKEN_TABLE,
} from "../components/api-key-row";
import { ApiKeyModelsDialog } from "../components/api-key-models-dialog";
import { CreateKeyForm } from "../components/create-key-form";
import { KeyRevealCard } from "../components/key-reveal-card";
import { CorsOriginsLink } from "../components/cors-origins-link";
import { KeylessApiAccessLink } from "../components/keyless-api-access-link";
import { ModelAliasesSection } from "../components/model-aliases-section";
import { ModelAutoSwitchSection } from "../components/model-auto-switch-section";
import { ModelMemorySection } from "../components/model-memory-section";
import { RemoteAccessSection } from "../components/remote-access-section";
import { MonitorLink } from "../components/monitor-link";
import { useSettingsDialogStore } from "../stores/settings-dialog-store";
import { SettingsSection } from "../components/settings-section";
import { UnslothStudioMcpRow } from "../components/unsloth-studio-mcp-row";
import { ApiExamplesPanel } from "../components/api-example-tabs";
import { useApiTunnelPref } from "../components/usage-examples";
import { useKeylessExampleAccess } from "../hooks/use-keyless-example-access";
import { usePublishAccessUrls } from "../hooks/use-publish-access-urls";
import { useFreshApiKeyStore } from "../stores/fresh-api-key-store";

function expiryDays(key: ApiKey): number | null {
  if (!key.expires_at) return null;
  const ms =
    new Date(key.expires_at).getTime() - new Date(key.created_at).getTime();
  return Math.max(1, Math.round(ms / 86400000));
}

export function ApiKeysTab() {
  const t = useT();
  const navigate = useNavigate();
  const isOwner = useIsAccountOwner();
  const [keys, setKeys] = useState<ApiKey[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);
  const [revokeTarget, setRevokeTarget] = useState<ApiKey | null>(null);
  const [revoking, setRevoking] = useState(false);
  const [regenerate, setRegenerate] = useState(false);
  const [modelsTarget, setModelsTarget] = useState<ApiKey | null>(null);
  const [renameTarget, setRenameTarget] = useState<ApiKey | null>(null);
  const [renameName, setRenameName] = useState("");
  const [renaming, setRenaming] = useState(false);
  const [renameError, setRenameError] = useState<string | null>(null);
  const [revealed, setRevealed] = useState<string | null>(null);
  const [revealedKey, setRevealedKey] = useState<ApiKey | null>(null);
  // The examples read the store, not `revealed`: that dies with this tab and on Done.
  const freshKey = useFreshApiKeyStore((s) => s.key);
  const reveal = (raw: string, apiKey: ApiKey) => {
    setRevealed(raw);
    setRevealedKey(apiKey);
    useFreshApiKeyStore.getState().setKey(raw);
  };
  const [useTunnel, setUseTunnel] = useApiTunnelPref();
  // Owner-only routes, as the Remote & LAN tab is.
  usePublishAccessUrls(isOwner);
  const keyless = useKeylessExampleAccess(isOwner);
  const reduced = useReducedMotion();
  const transition = reduced
    ? { duration: 0 }
    : { duration: 0.18, ease: [0.165, 0.84, 0.44, 1] as const };

  // api-keys.ts throws generic English errors; show the translated message.
  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      setKeys(await fetchApiKeys());
    } catch {
      setError(translate("settings.apiKeys.loadError"));
    } finally {
      setLoading(false);
    }
  }, []);

  const changeAccess = async (key: ApiKey | null, access: ApiKeyAccess) => {
    if (!key) return;
    setActionError(null);
    try {
      const updated = await updateApiKeyAccess(key.id, access);
      setRevealedKey((shown) => (shown?.id === updated.id ? updated : shown));
      await load();
    } catch (cause) {
      setActionError(
        apiKeyActionMessage(translate("settings.apiKeys.accessError"), cause),
      );
    }
  };

  useEffect(() => {
    let cancelled = false;

    async function loadInitialApiKeys() {
      try {
        const apiKeys = await fetchApiKeys();
        if (cancelled) return;
        setKeys(apiKeys);
        setError(null);
      } catch {
        if (cancelled) return;
        setError(translate("settings.apiKeys.loadError"));
      } finally {
        if (!cancelled) setLoading(false);
      }
    }

    void loadInitialApiKeys();
    return () => {
      cancelled = true;
    };
  }, []);

  const confirmRevoke = async () => {
    if (!revokeTarget) return;
    setRevoking(true);
    setActionError(null);
    try {
      if (regenerate) {
        // Created before the old one is revoked, so a failed create loses nothing.
        const created = await createApiKey(
          revokeTarget.name,
          expiryDays(revokeTarget),
          revokeTarget.access,
          revokeTarget.allowed_models,
        );
        reveal(created.key, created.api_key);
      }
      await revokeApiKey(revokeTarget.id);
      useFreshApiKeyStore.getState().forgetIfRevoked(revokeTarget.key_prefix);
      await load();
      setRevokeTarget(null);
    } catch (cause) {
      setActionError(
        apiKeyActionMessage(
          translate(
            regenerate
              ? "settings.apiKeys.regenerateError"
              : "settings.apiKeys.revokeError",
          ),
          cause,
        ),
      );
      void load();
      setRevokeTarget(null);
    } finally {
      setRevoking(false);
    }
  };

  return (
    <div className="settings-page">
      <header
        className={cn(
          SETTINGS_PAGE_HEADER,
          "group-data-stacked/settings:flex-wrap",
        )}
      >
        <div className="flex min-w-0 flex-col gap-1">
          <div className="flex min-w-0 items-baseline gap-2">
            <h1 className="text-xl font-semibold font-heading">
              {t("settings.apiKeys.title")}
            </h1>
            <a
              href="https://unsloth.ai/docs/basics/api"
              target="_blank"
              rel="noopener noreferrer"
              title={t("settings.apiKeys.readDocs")}
              className="inline-flex shrink-0 items-center gap-1 rounded-full px-1.5 py-0.5 text-ui-11 font-medium text-muted-foreground transition-colors hover:text-foreground focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring"
            >
              {t("settings.agents.docs")}
              <HugeiconsIcon icon={ArrowUpRight01Icon} className="size-3" />
            </a>
          </div>
          <p className="text-xs text-muted-foreground">
            {t("settings.apiKeys.description")}
          </p>
        </div>
        <Button
          type="button"
          variant="outline"
          size="sm"
          className="shrink-0"
          onClick={() => {
            useSettingsDialogStore.getState().closeDialog();
            void navigate({ to: "/api-monitor" });
          }}
        >
          <HugeiconsIcon icon={ApiIcon} data-icon="inline-start" strokeWidth={1.75} />
          {t("shell.navigation.apiMonitor")}
          <ArrowRightIcon data-icon="inline-end" strokeWidth={1.75} />
        </Button>
      </header>

      <section className="flex min-w-0 flex-col gap-4">
        <h2 className="settings-heading text-base font-semibold font-heading">
          {t("settings.apiKeys.accessTokens")}
        </h2>
        <AnimatePresence mode="wait" initial={false}>
          {revealed !== null ? (
            <motion.div
              key="reveal"
              initial={{ opacity: 0, y: -4 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -4 }}
              transition={transition}
            >
              <KeyRevealCard
                rawKey={revealed}
                access={revealedKey?.access ?? "full"}
                onAccessChange={(access) => changeAccess(revealedKey, access)}
                onDone={() => setRevealed(null)}
              />
            </motion.div>
          ) : (
            <motion.div
              key="form"
              initial={{ opacity: 0, y: 4 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: 4 }}
              transition={transition}
            >
              <CreateKeyForm
                onCreated={(raw, apiKey) => {
                  reveal(raw, apiKey);
                  void load();
                }}
                onError={setActionError}
                existingNames={keys.map((k) => k.name)}
              />
            </motion.div>
          )}
        </AnimatePresence>

        <div className="flex min-w-0 flex-col">
          {actionError ? (
            <div className="mb-2 rounded-lg border border-destructive/20 bg-destructive/5 p-3 text-xs text-destructive">
              {actionError}
            </div>
          ) : null}
          {error ? (
            <div className="rounded-lg border border-destructive/20 bg-destructive/5 p-3 text-xs text-destructive">
              {error}
            </div>
          ) : loading ? (
            <div className="flex flex-col gap-2 py-2">
              {[0, 1].map((i) => (
                <div
                  key={i}
                  className="h-12 animate-pulse rounded-md bg-muted/40"
                />
              ))}
            </div>
          ) : keys.length === 0 ? (
            <p className="py-6 text-center text-xs text-muted-foreground">
              {t("settings.apiKeys.noAccess")}
            </p>
          ) : (
            <div className="hover-scrollbar flex max-h-72 min-w-0 flex-col overflow-y-auto pr-1 [scrollbar-gutter:stable]">
              <div className={cn("overlay-scrollbar-gutter", TOKEN_TABLE)}>
                <ApiKeyTableHeader />
                {keys.map((k) => (
                  <ApiKeyRow
                    key={k.id}
                    apiKey={k}
                    onAccessChange={(key, access) =>
                      void changeAccess(key, access)
                    }
                    onModels={setModelsTarget}
                    onRename={(key) => {
                      setRenameName(key.name);
                      setRenameError(null);
                      setRenameTarget(key);
                    }}
                    onRevoke={(key) => {
                      setRegenerate(false);
                      setRevokeTarget(key);
                    }}
                    onRegenerate={(key) => {
                      setRegenerate(true);
                      setRevokeTarget(key);
                    }}
                  />
                ))}
              </div>
            </div>
          )}
        </div>
      </section>

      <ApiExamplesPanel
        apiKey={freshKey}
        useTunnel={useTunnel}
        onUseTunnelChange={setUseTunnel}
        keylessScope={keyless.scope}
        keylessTools={keyless.tools}
        keylessExposure={keyless.exposure}
      />

      {/* Installation-wide, so owner-only routes. */}
      <SettingsSection title="Access & monitoring">
        {isOwner ? <UnslothStudioMcpRow /> : null}
        {isOwner ? <KeylessApiAccessLink /> : null}
        {isOwner ? <CorsOriginsLink /> : null}
        <MonitorLink hideHeading={true} />
      </SettingsSection>

      {isOwner ? (
        <>
          <RemoteAccessSection title="Global HTTPS" inline={true} />

          <ModelMemorySection variant="api" />

          <ModelAutoSwitchSection />

          <ModelAliasesSection />
        </>
      ) : null}

      {modelsTarget ? (
        <ApiKeyModelsDialog
          apiKey={modelsTarget}
          onClose={() => setModelsTarget(null)}
          onSaved={(updated) => {
            setKeys((current) =>
              current.map((key) => (key.id === updated.id ? updated : key)),
            );
            setRevealedKey((key) => (key?.id === updated.id ? updated : key));
            setModelsTarget(null);
          }}
        />
      ) : null}

      <Dialog
        open={renameTarget !== null}
        onOpenChange={(open) => !open && !renaming && setRenameTarget(null)}
      >
        <DialogContent
          className="max-w-md"
          showCloseButton={!renaming}
          aria-describedby={undefined}
        >
          <form
            onSubmit={async (event) => {
              event.preventDefault();
              const name = renameName.trim();
              if (!renameTarget || renaming || !name || name === renameTarget.name) return;
              setRenaming(true);
              setRenameError(null);
              try {
                const updated = await renameApiKey(renameTarget.id, name);
                setKeys((current) =>
                  current.map((key) => key.id === updated.id ? updated : key),
                );
                setRevealedKey((key) => key?.id === updated.id ? updated : key);
                setRenameTarget(null);
              } catch (cause) {
                setRenameError(apiKeyActionMessage(t("common.error"), cause));
              } finally {
                setRenaming(false);
              }
            }}
          >
            <DialogHeader>
              <DialogTitle>{t("common.rename")}</DialogTitle>
            </DialogHeader>
            <Input
              className="my-4"
              value={renameName}
              onChange={(event) => setRenameName(event.target.value)}
              onFocus={(event) => event.currentTarget.select()}
              onKeyDown={(event) => {
                if (event.key === "Enter" && event.nativeEvent.isComposing) event.preventDefault();
              }}
              aria-label={t("settings.apiKeys.columnName")}
              maxLength={128}
              disabled={renaming}
              autoFocus
            />
            {renameError ? (
              <p className="mb-4 text-sm text-destructive" role="alert">{renameError}</p>
            ) : null}
            <DialogFooter>
              <Button
                type="button"
                variant="outline"
                disabled={renaming}
                onClick={() => setRenameTarget(null)}
              >
                {t("common.cancel")}
              </Button>
              <Button
                type="submit"
                variant="dark"
                disabled={renaming || !renameName.trim() || renameName.trim() === renameTarget?.name}
              >
                {t(renaming ? "common.saving" : "common.save")}
              </Button>
            </DialogFooter>
          </form>
        </DialogContent>
      </Dialog>

      <Dialog
        open={revokeTarget !== null}
        onOpenChange={(o) => !o && setRevokeTarget(null)}
      >
        <DialogContent className="max-w-md">
          <DialogHeader>
            <DialogTitle>
              {t(
                regenerate
                  ? "settings.apiKeys.regenerateTitle"
                  : "settings.apiKeys.revokeTitle",
                { name: revokeTarget?.name ?? "" },
              )}
            </DialogTitle>
            <DialogDescription>
              {t(
                regenerate
                  ? "settings.apiKeys.regenerateDescription"
                  : "settings.apiKeys.revokeDescription",
              )}
            </DialogDescription>
          </DialogHeader>
          <DialogFooter>
            <Button variant="outline" onClick={() => setRevokeTarget(null)}>
              {t("common.cancel")}
            </Button>
            <Button
              onClick={confirmRevoke}
              disabled={revoking}
              variant={regenerate ? "dark" : "destructive"}
            >
              {regenerate
                ? t(
                    revoking
                      ? "settings.apiKeys.regenerating"
                      : "settings.apiKeys.regenerateAction",
                  )
                : revoking
                  ? t("settings.apiKeys.revoking")
                  : t("settings.apiKeys.revokeAction", {
                      name: revokeTarget?.name ?? "",
                    })}
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>
    </div>
  );
}
