// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useEffect, useRef, useState, type SyntheticEvent } from "react";
import { TrashIcon } from "@/lib/hugeicons-derived";
import {
  CubeIcon,
  Key01Icon,
  LockKeyIcon,
  MoreHorizontalIcon,
  PencilEdit02Icon,
  PlusSignIcon,
  Search01Icon,
  UserBlock01Icon,
  UserCheck01Icon,
} from "@hugeicons/core-free-icons";
import { Copy01Icon } from "@/lib/copy-icon";
import { HugeiconsIcon } from "@hugeicons/react";
import { Tick02Icon } from "@/lib/tick-icon";
import { cn } from "@/lib/utils";
import { Spinner } from "@/components/ui/spinner";
import { Switch } from "@/components/ui/switch";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { fetchAuthStatus, useIsAccountOwner } from "@/features/auth";
import { UserAvatar, useUserProfileStore } from "@/features/profile";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Textarea } from "@/components/ui/textarea";
import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
} from "@/components/ui/alert-dialog";
import { copyToClipboard } from "@/lib/copy-to-clipboard";
import { useLocale, useT } from "@/i18n";
import {
  Dialog,
  DialogContent,
  DialogHeader,
  DialogTitle,
  DialogDescription,
  DialogFooter,
} from "@/components/ui/dialog";
import {
  createAccount,
  deleteAccount,
  fetchAccounts,
  regenerateSetupCode,
  renameAccount,
  setAccountActive,
  setAccountModelAllowlist,
  setAccountPermissions,
  setOwnerLoginAlias,
  ACCOUNT_PERMISSIONS,
  type AccountPermission,
  type AccountSetupCode,
  type StudioAccount,
} from "../api/accounts";
import { ManagedProviderUrlsSection } from "../components/managed-provider-urls-section";
import {
  ChangePasswordDialog,
  useOwnPasswordPending,
} from "../components/change-password-dialog";

const PERMISSION_LABELS = {
  mcp: {
    label: "settings.accounts.permissionMcp",
    hint: "settings.accounts.permissionMcpHint",
  },
  training: {
    label: "settings.accounts.permissionTraining",
    hint: "settings.accounts.permissionTrainingHint",
  },
  export: {
    label: "settings.accounts.permissionExport",
    hint: "settings.accounts.permissionExportHint",
  },
} as const satisfies Record<AccountPermission, { label: string; hint: string }>;

function grantedPermissions(
  account: StudioAccount | null,
): Record<AccountPermission, boolean> {
  return Object.fromEntries(
    ACCOUNT_PERMISSIONS.map((name) => [
      name,
      account?.permissions?.[name] !== false,
    ]),
  ) as Record<AccountPermission, boolean>;
}

const SETUP_HINTS = {
  pending: "settings.accounts.setupWaiting",
  expired: "settings.accounts.setupExpired",
  password_not_set: "settings.accounts.setupPasswordNotSet",
} as const;

export function AccountsTab() {
  const owner = useIsAccountOwner();
  return owner ? <OwnerAccountsTab /> : null;
}

function OwnerAccountsTab() {
  const t = useT();
  const locale = useLocale();
  const actionTrigger = useRef<HTMLButtonElement | null>(null);
  const copyButton = useRef<HTMLButtonElement | null>(null);
  const createTrigger = useRef<HTMLButtonElement | null>(null);
  const [creating, setCreating] = useState(false);
  const [query, setQuery] = useState("");
  const [accounts, setAccounts] = useState<StudioAccount[]>([]);
  const [username, setUsername] = useState("");
  const [setup, setSetup] = useState<AccountSetupCode | null>(null);
  const [copied, setCopied] = useState(false);
  const [resetting, setResetting] = useState<StudioAccount | null>(null);
  const [retiring, setRetiring] = useState<StudioAccount | null>(null);
  const [modelAccess, setModelAccess] = useState<StudioAccount | null>(null);
  const [permissionsFor, setPermissionsFor] = useState<StudioAccount | null>(
    null,
  );
  const [permissionDraft, setPermissionDraft] = useState<
    Record<AccountPermission, boolean>
  >(grantedPermissions(null));
  const [renaming, setRenaming] = useState<StudioAccount | null>(null);
  const [renameDraft, setRenameDraft] = useState("");
  const [allowlistText, setAllowlistText] = useState("");
  const [busy, setBusy] = useState(false);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [aliasDraft, setAliasDraft] = useState("");
  const [ownerPasswordOpen, setOwnerPasswordOpen] = useState(false);
  const [passwordForCreate, setPasswordForCreate] = useState(false);
  const [ownerPasswordPending, ownerPasswordSet] = useOwnPasswordPending();
  // The owner's row matches the sidebar footer, which reads this store before the server copy syncs.
  const ownDisplayName = useUserProfileStore((s) => s.displayName).trim();
  const ownAvatar = useUserProfileStore((s) => s.avatarDataUrl);

  useEffect(() => {
    let canceled = false;
    void fetchAccounts()
      .then((result) => {
        if (canceled) return;
        setAccounts(result);
        setAliasDraft(
          result.find((account) => account.role === "owner")?.login_alias ?? "",
        );
      })
      .catch((reason: unknown) => {
        if (!canceled)
          setError(
            reason instanceof Error
              ? reason.message
              : t("settings.accounts.failed"),
          );
      })
      .finally(() => {
        if (!canceled) setLoading(false);
      });
    return () => {
      canceled = true;
    };
  }, [t]);

  useEffect(() => {
    if (setup) copyButton.current?.focus();
  }, [setup]);

  async function perform(action: () => Promise<void>) {
    setError(null);
    setBusy(true);
    try {
      await action();
      setAccounts(await fetchAccounts());
    } catch (reason) {
      setError(
        reason instanceof Error
          ? reason.message
          : t("settings.accounts.failed"),
      );
    } finally {
      setBusy(false);
    }
  }

  function showSetup(result: AccountSetupCode) {
    setSetup(result);
    setCopied(false);
  }

  async function beginCreate() {
    if (busy) return;
    setError(null);
    setBusy(true);
    actionTrigger.current = null;
    try {
      const status = await fetchAuthStatus();
      if (status.requires_password_change) {
        setPasswordForCreate(true);
        setOwnerPasswordOpen(true);
      } else {
        setCreating(true);
      }
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : t("settings.accounts.failed"));
    } finally {
      setBusy(false);
    }
  }

  function create(event: SyntheticEvent<HTMLFormElement>) {
    event.preventDefault();
    if (busy || !username.trim()) return;
    void perform(async () => {
      showSetup(await createAccount(username));
      setUsername("");
      setQuery("");
    });
  }

  function saveSignInName() {
    if (busy) return;
    void perform(async () => {
      setAliasDraft((await setOwnerLoginAlias(aliasDraft)) ?? "");
    });
  }

  const confirming = resetting ?? retiring;
  const editorOpen = creating || setup !== null;
  const filteredAccounts = accounts.filter((account) =>
    [account.username, shownName(account)].some((name) =>
      name
        .toLocaleLowerCase(locale)
        .includes(query.trim().toLocaleLowerCase(locale)),
    ),
  );
  const dateFormatter = new Intl.DateTimeFormat(locale, {
    year: "numeric",
    month: "short",
    day: "numeric",
  });
  function shownName(account: StudioAccount) {
    return (account.role === "owner" && ownDisplayName) || account.display_name || account.username;
  }
  function setupHint(account: StudioAccount) {
    if (!account.is_active || account.role === "owner" || !account.setup_status)
      return null;
    return t(SETUP_HINTS[account.setup_status]);
  }
  function createdDate(account: StudioAccount) {
    // `new Date(null)` is the epoch, so check null created_at (possible after upgrade) explicitly.
    const raw = account.created_at;
    const date = typeof raw === "string" && raw ? new Date(raw) : new Date(Number.NaN);
    return Number.isNaN(date.getTime()) ? "—" : dateFormatter.format(date);
  }
  function closeEditor() {
    // Not gated on `busy`, which lasts through the refresh and would trap a one-time code on screen.
    setCreating(false);
    setSetup(null);
    setUsername("");
    if (!setup) setError(null);
  }

  return (
    <div className="settings-page">
      <header className="flex min-w-0 flex-col gap-1 pr-6">
        <h1
          className="text-xl font-semibold font-heading"
          data-settings-label={t("settings.accounts.title")}
        >
          {t("settings.accounts.title")}
        </h1>
        <p className="text-xs text-muted-foreground">
          {t("settings.accounts.description")}
        </p>
      </header>

      <div className="flex items-center gap-3">
        <div className="relative min-w-0 flex-1">
          <HugeiconsIcon
            icon={Search01Icon}
            className="pointer-events-none absolute left-3 top-1/2 size-4 -translate-y-1/2 text-muted-foreground"
            aria-hidden="true"
          />
          <Input
            value={query}
            onChange={(event) => setQuery(event.target.value)}
            placeholder={t("settings.accounts.search")}
            aria-label={t("settings.accounts.search")}
            className="h-control pl-9"
          />
        </div>
        <Button
          ref={createTrigger}
          variant="dark"
          size="sm"
          disabled={busy}
          data-settings-label={t("settings.accounts.create")}
          onClick={() => void beginCreate()}
        >
          <HugeiconsIcon
            icon={PlusSignIcon}
            className="size-3.5"
            aria-hidden="true"
          />
          {t("settings.accounts.create")}
        </Button>
      </div>

      {error && !confirming && !editorOpen && !modelAccess && !permissionsFor && !renaming && (
        <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-destructive/20 bg-destructive/5 p-3">
          <p
            role="alert"
            className="min-w-0 break-words text-xs text-destructive"
          >
            {error}
          </p>
          <Button
            variant="outline"
            size="sm"
            disabled={busy}
            onClick={() => void perform(async () => {})}
          >
            {t("settings.accounts.retry")}
          </Button>
        </div>
      )}

      <section
        aria-label={t("settings.accounts.title")}
        aria-busy={loading || busy}
      >
        {loading ? (
          <div
            className="flex items-center justify-center gap-2 py-8 text-xs text-muted-foreground"
            role="status"
          >
            <Spinner label={t("common.loading")} />
            {t("common.loading")}
          </div>
        ) : (
          <table className="w-full table-fixed border-separate border-spacing-x-0 border-spacing-y-1 text-left text-xs">
            <thead className="text-muted-foreground">
              <tr className="[&>th]:bg-muted/40">
                <th scope="col" className="rounded-l-full py-2 pl-5 pr-3 font-normal">
                  {t("settings.accounts.username")}
                </th>
                <th
                  scope="col"
                  className="w-28 py-2 pr-3 font-normal max-sm:hidden"
                >
                  {t("settings.accounts.created")}
                </th>
                <th scope="col" className="w-24 py-2 font-normal">
                  {t("settings.accounts.status")}
                </th>
                <th scope="col" className="w-12 rounded-r-full py-2">
                  <span className="sr-only">
                    {t("settings.accounts.actions")}
                  </span>
                </th>
              </tr>
            </thead>
            <tbody>
              {filteredAccounts.map((account) => (
                <tr
                  key={account.account_id}
                  className="[&>td]:transition-colors hover:[&>td]:bg-muted/40 focus-within:[&>td]:bg-muted/40"
                  data-testid={`account-${account.username}`}
                >
                  <td className="rounded-l-md py-3 pl-3 pr-3">
                    <div className="flex items-center gap-2.5">
                      <UserAvatar
                        name={shownName(account)}
                        imageUrl={(account.role === "owner" && ownAvatar) || account.avatar_url || null}
                        size="sm"
                        className="size-8"
                      />
                      <div className="min-w-0 space-y-0.5">
                        <p className="break-all text-sm font-medium">
                          {shownName(account)}
                        </p>
                        <p className="text-xs text-muted-foreground">
                          {account.role === "owner"
                            ? t("settings.accounts.owner")
                            : t("settings.accounts.privateAccount")}
                        </p>
                        <p className="break-all text-xs text-muted-foreground">
                          {account.role === "owner" && account.login_alias
                            ? t("settings.accounts.signsInAsOwner", {
                                alias: account.login_alias,
                                username: account.username,
                              })
                            : t("settings.accounts.signsInAs", {
                                username: account.username,
                              })}
                        </p>
                        {account.role !== "owner" &&
                          account.model_allowlist?.length ? (
                            <p className="text-xs text-muted-foreground">
                              {t("settings.accounts.modelAccessLimited")}
                            </p>
                          ) : null}
                        {account.role !== "owner" &&
                        ACCOUNT_PERMISSIONS.some(
                          (name) => account.permissions?.[name] === false,
                        ) ? (
                          <p className="text-xs text-muted-foreground">
                            {t("settings.accounts.permissionsLimited")}
                          </p>
                        ) : null}
                        {setupHint(account) && (
                          <p className="text-xs text-amber-800 dark:text-amber-300">
                            {setupHint(account)}
                          </p>
                        )}
                        <p className="text-xs text-muted-foreground sm:hidden">
                          {createdDate(account)}
                        </p>
                      </div>
                    </div>
                  </td>
                  <td className="py-3 pr-3 text-muted-foreground max-sm:hidden">
                    <time dateTime={account.created_at}>
                      {createdDate(account)}
                    </time>
                  </td>
                  <td className="py-3">
                    <span
                      className={cn(
                        "inline-flex shrink-0 items-center gap-1.5 rounded-full px-2 py-1 text-ui-11 font-medium",
                        !account.is_active
                          ? "bg-muted text-muted-foreground"
                          : setupHint(account)
                            ? "bg-amber-500/10 text-amber-800 dark:text-amber-300"
                            : "bg-emerald-500/10 text-emerald-700 dark:text-emerald-400",
                      )}
                    >
                      <span
                        className={cn(
                          "size-1.5 rounded-full",
                          !account.is_active
                            ? "bg-muted-foreground/50"
                            : setupHint(account)
                              ? "bg-amber-500"
                              : "bg-emerald-500",
                        )}
                        aria-hidden="true"
                      />
                      {!account.is_active
                        ? t("settings.accounts.inactive")
                        : setupHint(account)
                          ? t("settings.accounts.setupPending")
                          : t("settings.accounts.active")}
                    </span>
                  </td>
                  <td className="rounded-r-md py-3 pr-3 text-right">
                    {account.role === "owner" && (
                      <DropdownMenu>
                        <DropdownMenuTrigger asChild>
                          <Button
                            variant="ghost"
                            size="icon-sm"
                            className="max-sm:size-9"
                            disabled={busy}
                            aria-label={t("settings.accounts.actionsFor", {
                              username: shownName(account),
                            })}
                          >
                            <HugeiconsIcon
                              icon={MoreHorizontalIcon}
                              className="size-4"
                              aria-hidden="true"
                            />
                          </Button>
                        </DropdownMenuTrigger>
                        <DropdownMenuContent
                          align="end"
                          className="w-max max-w-[calc(100vw-2rem)]"
                        >
                          <DropdownMenuItem onSelect={() => setOwnerPasswordOpen(true)}>
                            <HugeiconsIcon
                              icon={Key01Icon}
                              className="size-4"
                              aria-hidden="true"
                            />
                            {t(
                              ownerPasswordPending
                                ? "settings.general.passwordDialog.setSubmit"
                                : "settings.general.passwordDialog.trigger",
                            )}
                          </DropdownMenuItem>
                        </DropdownMenuContent>
                      </DropdownMenu>
                    )}
                    {account.role !== "owner" && (
                      <DropdownMenu>
                        <DropdownMenuTrigger asChild>
                          <Button
                            variant="ghost"
                            size="icon-sm"
                            className="max-sm:size-9"
                            onFocus={(event) => {
                              actionTrigger.current = event.currentTarget;
                            }}
                            onPointerDown={(event) => {
                              actionTrigger.current = event.currentTarget;
                            }}
                            disabled={busy}
                            aria-label={t("settings.accounts.actionsFor", {
                              username: account.username,
                            })}
                          >
                            <HugeiconsIcon
                              icon={MoreHorizontalIcon}
                              className="size-4"
                              aria-hidden="true"
                            />
                          </Button>
                        </DropdownMenuTrigger>
                        <DropdownMenuContent
                          align="end"
                          className="w-max max-w-[calc(100vw-2rem)]"
                          onCloseAutoFocus={(event) => {
                            if (confirming) event.preventDefault();
                          }}
                        >
                          <DropdownMenuItem
                            disabled={busy}
                            onSelect={() => {
                              setError(null);
                              setRenameDraft(account.username);
                              setRenaming(account);
                            }}
                          >
                            <HugeiconsIcon
                              icon={PencilEdit02Icon}
                              className="size-4"
                              aria-hidden="true"
                            />
                            {t("settings.accounts.rename")}
                          </DropdownMenuItem>
                          <DropdownMenuItem
                            disabled={busy}
                            onSelect={() => {
                              setError(null);
                              setAllowlistText(
                                (account.model_allowlist ?? []).join("\n"),
                              );
                              setModelAccess(account);
                            }}
                          >
                            <HugeiconsIcon
                              icon={CubeIcon}
                              className="size-4"
                              aria-hidden="true"
                            />
                            {t("settings.accounts.modelAccess")}
                          </DropdownMenuItem>
                          <DropdownMenuItem
                            disabled={busy}
                            onSelect={() => {
                              setError(null);
                              setPermissionDraft(grantedPermissions(account));
                              setPermissionsFor(account);
                            }}
                          >
                            <HugeiconsIcon
                              icon={LockKeyIcon}
                              className="size-4"
                              aria-hidden="true"
                            />
                            {t("settings.accounts.permissions")}
                          </DropdownMenuItem>
                          <DropdownMenuItem
                            disabled={busy}
                            onSelect={() => {
                              setError(null);
                              setResetting(account);
                            }}
                          >
                            <HugeiconsIcon
                              icon={Key01Icon}
                              className="size-4"
                              aria-hidden="true"
                            />
                            {t("settings.accounts.regenerate")}
                          </DropdownMenuItem>
                          <DropdownMenuItem
                            disabled={busy}
                            onSelect={() =>
                              void perform(async () => {
                                await setAccountActive(
                                  account.account_id,
                                  !account.is_active,
                                );
                                if (setup?.account_id === account.account_id)
                                  setSetup(null);
                              })
                            }
                          >
                            <HugeiconsIcon
                              icon={account.is_active ? UserBlock01Icon : UserCheck01Icon}
                              className="size-4"
                              aria-hidden="true"
                            />
                            {account.is_active
                              ? t("settings.accounts.deactivate")
                              : t("settings.accounts.reactivate")}
                          </DropdownMenuItem>
                          <DropdownMenuSeparator />
                          <DropdownMenuItem
                            variant="destructive"
                            disabled={busy}
                            onSelect={() => {
                              setError(null);
                              setRetiring(account);
                            }}
                          >
                            <HugeiconsIcon
                              icon={TrashIcon}
                              className="size-4"
                              aria-hidden="true"
                            />
                            {t("settings.accounts.delete")}
                          </DropdownMenuItem>
                        </DropdownMenuContent>
                      </DropdownMenu>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
        {!loading &&
          !error &&
          (filteredAccounts.length === 0 ||
            (accounts.length === 1 &&
              accounts[0].role === "owner" &&
              !query.trim())) && (
            <p
              className="py-8 text-center text-xs font-normal leading-relaxed text-muted-foreground"
              role="status"
            >
              {t(
                query.trim()
                  ? "settings.accounts.noResults"
                  : "settings.accounts.empty",
              )}
            </p>
          )}
      </section>

      <section className="flex flex-col gap-2">
        <Label htmlFor="owner-sign-in-name" className="text-sm font-medium">
          {t("settings.accounts.signInName")}
        </Label>
        <p className="max-w-lg text-xs text-muted-foreground">
          {t("settings.accounts.signInNameDescription")}
        </p>
        <div className="flex items-center gap-3">
          <Input
            id="owner-sign-in-name"
            value={aliasDraft}
            onChange={(event) => setAliasDraft(event.target.value)}
            onKeyDown={(event) => {
              if (event.key === "Enter") saveSignInName();
            }}
            placeholder="unsloth"
            autoCapitalize="none"
            autoComplete="off"
            spellCheck={false}
            className="min-w-0 flex-1"
          />
          <Button variant="outline" size="sm" disabled={busy} onClick={saveSignInName}>
            {t("settings.accounts.signInNameSave")}
          </Button>
        </div>
      </section>

      <ManagedProviderUrlsSection />

      <ChangePasswordDialog
        initial={passwordForCreate || ownerPasswordPending}
        forAccountCreation={passwordForCreate}
        open={ownerPasswordOpen}
        onOpenChange={(open) => {
          setOwnerPasswordOpen(open);
          if (!open) setPasswordForCreate(false);
        }}
        onDone={() => {
          ownerPasswordSet();
          if (passwordForCreate) setCreating(true);
        }}
      />

      <Dialog
        open={editorOpen}
        onOpenChange={(open) => {
          if (!open) closeEditor();
        }}
      >
        <DialogContent
          showCloseButton={false}
          className="sm:max-w-md max-sm:max-w-[calc(100%-2rem)] max-sm:top-[calc(50%+var(--studio-window-chrome-top,0px)/2)] max-sm:left-1/2 max-sm:-translate-1/2 max-sm:h-auto max-sm:w-[calc(100%-2rem)] max-sm:max-h-[calc(100dvh-var(--studio-window-chrome-top,0px)-2rem)] max-sm:rounded-2xl"
          onCloseAutoFocus={(event) => {
            event.preventDefault();
            const trigger = actionTrigger.current;
            (trigger?.isConnected && !trigger.disabled
              ? trigger
              : createTrigger.current
            )?.focus({ preventScroll: true });
          }}
        >
          <DialogHeader>
            <DialogTitle className="break-words">
              {setup
                ? t("settings.accounts.setupFor", { username: setup.username })
                : t("settings.accounts.create")}
            </DialogTitle>
            <DialogDescription>
              {t(
                setup
                  ? "settings.accounts.shownOnce"
                  : "settings.accounts.createDescription",
              )}
            </DialogDescription>
          </DialogHeader>
          {setup ? (
            <>
              <code
                className="block select-all break-all rounded-full border border-border/60 bg-muted/30 px-4 py-3 font-mono text-sm leading-relaxed"
                data-testid="account-setup-code"
              >
                {setup.setup_code}
              </code>
              <p className="text-xs text-muted-foreground">
                {t("settings.accounts.loginHint", { username: setup.username })}
              </p>
              <p className="text-xs text-muted-foreground">
                {t("settings.accounts.expires", {
                  expiry: new Date(setup.expires_at).toLocaleString(locale),
                })}
              </p>
              <DialogFooter>
                <Button
                  ref={copyButton}
                  variant="outline"
                  onClick={() => {
                    void copyToClipboard(setup.setup_code).then((ok) => {
                      setCopied(ok);
                      if (!ok) setError(t("settings.accounts.copyFailed"));
                    });
                  }}
                >
                  <HugeiconsIcon
                    icon={copied ? Tick02Icon : Copy01Icon}
                    className="size-3.5"
                    aria-hidden="true"
                  />
                  <span aria-live="polite">
                    {t(
                      copied
                        ? "settings.accounts.copied"
                        : "settings.accounts.copy",
                    )}
                  </span>
                </Button>
                <Button variant="dark" onClick={closeEditor}>
                  {t("settings.accounts.dismiss")}
                </Button>
              </DialogFooter>
            </>
          ) : (
            <form onSubmit={create} className="space-y-6">
              <div className="space-y-2">
                <Label htmlFor="new-account-username" className="text-xs">
                  {t("settings.accounts.username")}
                </Label>
                <Input
                  id="new-account-username"
                  value={username}
                  onChange={(event) => setUsername(event.target.value)}
                  autoComplete="off"
                  autoCapitalize="none"
                  spellCheck={false}
                  readOnly={busy}
                  required
                />
              </div>
              <DialogFooter>
                <Button
                  type="button"
                  variant="ghost"
                  disabled={busy}
                  onClick={closeEditor}
                >
                  {t("settings.accounts.cancel")}
                </Button>
                <Button
                  type="submit"
                  variant="dark"
                  disabled={busy || !username.trim()}
                >
                  {!busy && <HugeiconsIcon icon={PlusSignIcon} data-icon="inline-start" />}
                  {busy && <Spinner label={t("common.loading")} />}
                  {t("settings.accounts.create")}
                </Button>
              </DialogFooter>
            </form>
          )}
          {error && (
            <p role="alert" className="break-words text-xs text-destructive">
              {error}
            </p>
          )}
        </DialogContent>
      </Dialog>
      <Dialog
        open={modelAccess !== null}
        onOpenChange={(open) => {
          if (open || busy) return;
          setModelAccess(null);
          setError(null);
        }}
      >
        <DialogContent
          className="sm:max-w-md max-sm:max-w-[calc(100%-2rem)]"
          onCloseAutoFocus={(event) => {
            event.preventDefault();
            const trigger = actionTrigger.current;
            (trigger?.isConnected && !trigger.disabled
              ? trigger
              : createTrigger.current
            )?.focus({ preventScroll: true });
          }}
        >
          <DialogHeader>
            <DialogTitle className="break-words">
              {t("settings.accounts.modelAccessTitle", {
                username: modelAccess?.username ?? "",
              })}
            </DialogTitle>
            <DialogDescription>
              {t("settings.accounts.modelAccessDescription")}
            </DialogDescription>
          </DialogHeader>
          <form
            className="space-y-6"
            onSubmit={(event) => {
              event.preventDefault();
              const target = modelAccess;
              if (busy || !target) return;
              const entries = allowlistText
                .split(/[\s,]+/)
                .map((entry) => entry.trim())
                .filter(Boolean);
              void perform(async () => {
                await setAccountModelAllowlist(
                  target.account_id,
                  entries.length ? entries : null,
                );
                setModelAccess(null);
              });
            }}
          >
            <div className="space-y-2">
              <Label htmlFor="account-model-allowlist" className="text-xs">
                {t("settings.accounts.modelAccessLabel")}
              </Label>
              <Textarea
                id="account-model-allowlist"
                value={allowlistText}
                onChange={(event) => setAllowlistText(event.target.value)}
                placeholder={"unsloth/Qwen3-4B-GGUF\nunsloth/*"}
                autoComplete="off"
                autoCapitalize="none"
                spellCheck={false}
                readOnly={busy}
                rows={6}
                fieldSizing="fixed"
                className="font-mono text-xs md:text-xs"
              />
              <p className="text-xs text-muted-foreground">
                {t("settings.accounts.modelAccessHint")}
              </p>
            </div>
            {error && (
              <p role="alert" className="break-words text-xs text-destructive">
                {error}
              </p>
            )}
            <DialogFooter>
              <Button
                type="button"
                variant="ghost"
                disabled={busy}
                onClick={() => {
                  setModelAccess(null);
                  setError(null);
                }}
              >
                {t("settings.accounts.cancel")}
              </Button>
              <Button type="submit" variant="dark" disabled={busy}>
                {busy && <Spinner label={t("common.loading")} />}
                {t("settings.accounts.modelAccessSave")}
              </Button>
            </DialogFooter>
          </form>
        </DialogContent>
      </Dialog>
      <Dialog
        open={permissionsFor !== null}
        onOpenChange={(open) => {
          if (open || busy) return;
          setPermissionsFor(null);
          setError(null);
        }}
      >
        <DialogContent
          className="sm:max-w-md max-sm:max-w-[calc(100%-2rem)]"
          onCloseAutoFocus={(event) => {
            event.preventDefault();
            const trigger = actionTrigger.current;
            (trigger?.isConnected && !trigger.disabled
              ? trigger
              : createTrigger.current
            )?.focus({ preventScroll: true });
          }}
        >
          <DialogHeader>
            <DialogTitle className="break-words">
              {t("settings.accounts.permissionsTitle", {
                username: permissionsFor?.username ?? "",
              })}
            </DialogTitle>
            <DialogDescription>
              {t("settings.accounts.permissionsDescription")}
            </DialogDescription>
          </DialogHeader>
          <form
            className="space-y-6"
            onSubmit={(event) => {
              event.preventDefault();
              const target = permissionsFor;
              if (busy || !target) return;
              void perform(async () => {
                await setAccountPermissions(target.account_id, permissionDraft);
                setPermissionsFor(null);
              });
            }}
          >
            <div className="space-y-4">
              {ACCOUNT_PERMISSIONS.map((name) => (
                <div
                  key={name}
                  className="flex items-start justify-between gap-4"
                >
                  <div className="min-w-0 space-y-0.5">
                    <Label
                      htmlFor={`account-permission-${name}`}
                      className="text-sm"
                    >
                      {t(PERMISSION_LABELS[name].label)}
                    </Label>
                    <p className="text-xs text-muted-foreground">
                      {t(PERMISSION_LABELS[name].hint)}
                    </p>
                  </div>
                  <Switch
                    id={`account-permission-${name}`}
                    checked={permissionDraft[name]}
                    disabled={busy}
                    onCheckedChange={(checked) =>
                      setPermissionDraft({
                        ...permissionDraft,
                        [name]: checked,
                      })
                    }
                  />
                </div>
              ))}
            </div>
            {error && (
              <p role="alert" className="break-words text-xs text-destructive">
                {error}
              </p>
            )}
            <DialogFooter>
              <Button
                type="button"
                variant="ghost"
                disabled={busy}
                onClick={() => {
                  setPermissionsFor(null);
                  setError(null);
                }}
              >
                {t("settings.accounts.cancel")}
              </Button>
              <Button type="submit" variant="dark" disabled={busy}>
                {busy && <Spinner label={t("common.loading")} />}
                {t("settings.accounts.modelAccessSave")}
              </Button>
            </DialogFooter>
          </form>
        </DialogContent>
      </Dialog>
      <Dialog
        open={renaming !== null}
        onOpenChange={(open) => {
          if (open || busy) return;
          setRenaming(null);
          setError(null);
        }}
      >
        <DialogContent
          className="sm:max-w-md max-sm:max-w-[calc(100%-2rem)]"
          onCloseAutoFocus={(event) => {
            event.preventDefault();
            const trigger = actionTrigger.current;
            (trigger?.isConnected && !trigger.disabled
              ? trigger
              : createTrigger.current
            )?.focus({ preventScroll: true });
          }}
        >
          <DialogHeader>
            <DialogTitle className="break-words">
              {t("settings.accounts.renameTitle", {
                username: renaming?.username ?? "",
              })}
            </DialogTitle>
            <DialogDescription>
              {t("settings.accounts.renameDescription")}
            </DialogDescription>
          </DialogHeader>
          <form
            className="space-y-6"
            onSubmit={(event) => {
              event.preventDefault();
              const target = renaming;
              if (busy || !target || !renameDraft.trim()) return;
              void perform(async () => {
                await renameAccount(target.account_id, renameDraft);
                setRenaming(null);
              });
            }}
          >
            <div className="space-y-2">
              <Label htmlFor="rename-account-username" className="text-xs">
                {t("settings.accounts.username")}
              </Label>
              <Input
                id="rename-account-username"
                value={renameDraft}
                onChange={(event) => setRenameDraft(event.target.value)}
                autoComplete="off"
                autoCapitalize="none"
                spellCheck={false}
                readOnly={busy}
                required
              />
            </div>
            {error && (
              <p role="alert" className="break-words text-xs text-destructive">
                {error}
              </p>
            )}
            <DialogFooter>
              <Button
                type="button"
                variant="ghost"
                disabled={busy}
                onClick={() => {
                  setRenaming(null);
                  setError(null);
                }}
              >
                {t("settings.accounts.cancel")}
              </Button>
              <Button
                type="submit"
                variant="dark"
                disabled={busy || !renameDraft.trim()}
              >
                {busy && <Spinner label={t("common.loading")} />}
                {t("settings.accounts.modelAccessSave")}
              </Button>
            </DialogFooter>
          </form>
        </DialogContent>
      </Dialog>
      <AlertDialog
        open={confirming !== null}
        onOpenChange={(open) => {
          if (open || busy) return;
          setRetiring(null);
          setResetting(null);
        }}
      >
        <AlertDialogContent
          onCloseAutoFocus={(event) => {
            event.preventDefault();
            if (setup) return;
            const trigger = actionTrigger.current;
            const target =
              trigger?.isConnected && !trigger.disabled
                ? trigger
                : createTrigger.current;
            target?.focus({ preventScroll: true });
          }}
        >
          <AlertDialogHeader>
            <AlertDialogTitle className="break-words">
              {t(
                resetting
                  ? "settings.accounts.resetTitle"
                  : "settings.accounts.deleteTitle",
                { username: confirming?.username ?? "" },
              )}
            </AlertDialogTitle>
            <AlertDialogDescription className="break-words">
              {t(
                resetting
                  ? "settings.accounts.resetDescription"
                  : "settings.accounts.deleteDescription",
                { username: confirming?.username ?? "" },
              )}
            </AlertDialogDescription>
          </AlertDialogHeader>
          {error && (
            <p role="alert" className="break-words text-sm text-destructive">
              {error}
            </p>
          )}
          <AlertDialogFooter>
            <AlertDialogCancel disabled={busy}>
              {t("settings.accounts.cancel")}
            </AlertDialogCancel>
            <AlertDialogAction
              variant="destructive"
              disabled={busy}
              onClick={(event) => {
                event.preventDefault();
                if (busy) return;
                if (resetting) {
                  void perform(async () => {
                    showSetup(await regenerateSetupCode(resetting.account_id));
                    setResetting(null);
                  });
                  return;
                }
                if (!retiring) return;
                void perform(async () => {
                  await deleteAccount(retiring.account_id);
                  if (setup?.account_id === retiring.account_id) setSetup(null);
                  setRetiring(null);
                });
              }}
            >
              {busy && <Spinner label={t("common.loading")} />}
              {t(
                resetting
                  ? "settings.accounts.regenerate"
                  : "settings.accounts.delete",
              )}
            </AlertDialogAction>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>
    </div>
  );
}
