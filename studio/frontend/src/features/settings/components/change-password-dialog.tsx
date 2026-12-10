// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified 2026-11-27: refuse credential-bearing redirects on password changes and retries.

import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
  DialogTrigger,
} from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import {
  fetchAuthStatus,
  getAuthToken,
  refreshSession,
  setMustChangePassword,
  storeAuthTokens,
  useIsAccountOwner,
} from "@/features/auth";
import { useT } from "@/i18n";
import { apiUrl, isTauri } from "@/lib/api-base";
import { formatApiErrorBody } from "@/lib/format-fastapi-error";
import { toast } from "@/lib/toast";
import { type FormEvent, useEffect, useState } from "react";

const MIN_PASSWORD_LENGTH = 8;
const WRONG_CURRENT_PASSWORD_DETAIL = "Current password is incorrect";

type T = ReturnType<typeof useT>;

function stringField(payload: Record<string, unknown>, key: string): string {
  const value = payload[key];
  return typeof value === "string" ? value : "";
}

function booleanField(payload: Record<string, unknown>, key: string): boolean {
  return payload[key] === true;
}

function changePasswordBody(
  initial: boolean,
  currentPassword: string,
  nextPassword: string,
): string {
  return JSON.stringify(
    Object.fromEntries(
      initial
        ? [["new_password", nextPassword]]
        : [
            ["current_password", currentPassword],
            ["new_password", nextPassword],
          ],
    ),
  );
}

function dialogCopy(t: T, initial: boolean) {
  return initial
    ? {
        trigger: t("settings.general.passwordDialog.setTrigger"),
        title: t("settings.general.passwordDialog.setTitle"),
        description: t("settings.general.passwordDialog.setDescription", {
          minLength: MIN_PASSWORD_LENGTH,
        }),
        submit: t("settings.general.passwordDialog.setSubmit"),
        submitting: t("settings.general.passwordDialog.setting"),
        done: t("settings.general.passwordDialog.setDone"),
      }
    : {
        trigger: t("settings.general.passwordDialog.trigger"),
        title: t("settings.general.passwordDialog.title"),
        description: t("settings.general.passwordDialog.description", {
          minLength: MIN_PASSWORD_LENGTH,
        }),
        submit: t("settings.general.passwordDialog.update"),
        submitting: t("settings.general.passwordDialog.updating"),
        done: t("settings.general.passwordDialog.updated"),
      };
}

function hasStartedTooShortPassword(value: string): boolean {
  return value.length > 0 && value.length < MIN_PASSWORD_LENGTH;
}

function hasReusablePassword(currentPassword: string, nextPassword: string) {
  return (
    currentPassword.length >= MIN_PASSWORD_LENGTH &&
    nextPassword.length >= MIN_PASSWORD_LENGTH &&
    currentPassword === nextPassword
  );
}

function passwordValidationMessage(
  t: T,
  initial: boolean,
  currentPassword: string,
  nextPassword: string,
  confirmPassword: string,
): string {
  if (!initial && currentPassword.length < MIN_PASSWORD_LENGTH) {
    return t("settings.general.passwordDialog.currentTooShort", {
      minLength: MIN_PASSWORD_LENGTH,
    });
  }
  if (nextPassword.length < MIN_PASSWORD_LENGTH) {
    return t("settings.general.passwordDialog.newTooShort", {
      minLength: MIN_PASSWORD_LENGTH,
    });
  }
  if (/\s/.test(nextPassword)) {
    return t("settings.general.passwordDialog.newHasSpaces");
  }
  if (nextPassword !== confirmPassword) {
    return t("settings.general.passwordDialog.mismatch");
  }
  if (currentPassword === nextPassword) {
    return t("settings.general.passwordDialog.samePassword");
  }
  return "";
}

async function unauthorizedDetail(response: Response): Promise<string | null> {
  if (response.status !== 401) {
    return null;
  }
  const payload = (await response
    .clone()
    .json()
    .catch(() => null)) as {
    detail?: string;
  } | null;
  return payload?.detail ?? null;
}

function postChangePassword(
  initial: boolean,
  currentPassword: string,
  nextPassword: string,
): Promise<Response> {
  const headers = new Headers({ "Content-Type": "application/json" });
  const token = getAuthToken();
  if (token) {
    headers.set("Authorization", `Bearer ${token}`);
  }
  return fetch(
    apiUrl(
      initial
        ? "/api/auth/desktop-initial-password"
        : "/api/auth/change-password",
    ),
    {
      method: "POST",
      redirect: "manual",
      headers,
      body: changePasswordBody(initial, currentPassword, nextPassword),
    },
  );
}

async function requestPasswordChange(
  initial: boolean,
  currentPassword: string,
  nextPassword: string,
): Promise<Record<string, unknown>> {
  let response = await postChangePassword(
    initial,
    currentPassword,
    nextPassword,
  );
  const detail = await unauthorizedDetail(response);
  if (response.status === 401 && detail !== WRONG_CURRENT_PASSWORD_DETAIL) {
    // Never turn a "wrong current password" response into a session refresh or logout.
    if (await refreshSession()) {
      response = await postChangePassword(
        initial,
        currentPassword,
        nextPassword,
      );
    }
  }
  if (!response.ok) {
    const payload = await response.json().catch(() => null);
    throw new Error(formatApiErrorBody(payload) ?? "");
  }
  return (await response.json()) as Record<string, unknown>;
}

/**
 * The forced first-login flow at /change-password bounces non-forced users, so Settings needs
 * its own entry. ``initial`` sets the first desktop password, where none is known.
 */
export function ChangePasswordDialog({
  initial = false,
  forAccountCreation = false,
  onDone,
  open: controlledOpen,
  onOpenChange,
}: {
  initial?: boolean;
  forAccountCreation?: boolean;
  onDone?: () => void;
  open?: boolean;
  onOpenChange?: (open: boolean) => void;
}) {
  const t = useT();
  const [ownOpen, setOwnOpen] = useState(false);
  const controlled = controlledOpen !== undefined;
  const open = controlled ? controlledOpen : ownOpen;
  const setOpen = (next: boolean) => (controlled ? onOpenChange?.(next) : setOwnOpen(next));
  const [current, setCurrent] = useState("");
  const [next, setNext] = useState("");
  const [confirm, setConfirm] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const copy = dialogCopy(t, initial);

  const reset = () => {
    setCurrent("");
    setNext("");
    setConfirm("");
  };

  const currentTooShort = hasStartedTooShortPassword(current);
  const nextTooShort = hasStartedTooShortPassword(next);
  const nextHasSpaces = /\s/.test(next);
  const mismatch = confirm.length > 0 && next !== confirm;
  const samePassword = hasReusablePassword(current, next);
  const validationMessage = passwordValidationMessage(
    t,
    initial,
    current,
    next,
    confirm,
  );
  const disabled = submitting || Boolean(validationMessage);

  async function submit(event: FormEvent) {
    event.preventDefault();
    if (validationMessage) {
      toast.error(validationMessage);
      return;
    }
    setSubmitting(true);
    try {
      const data = await requestPasswordChange(initial, current, next);
      const accessToken = stringField(data, "access_token");
      const refreshToken = stringField(data, "refresh_token");
      if (!(accessToken && refreshToken)) {
        throw new Error(t("settings.general.passwordDialog.updateFailed"));
      }
      // The endpoint rotates the JWT secret and returns fresh tokens.
      storeAuthTokens(accessToken, refreshToken);
      setMustChangePassword(booleanField(data, "must_change_password"));
      toast.success(copy.done);
      reset();
      setOpen(false);
      onDone?.();
    } catch (err) {
      toast.error(
        err instanceof Error && err.message
          ? err.message
          : t("settings.general.passwordDialog.updateFailed"),
      );
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <Dialog
      open={open}
      onOpenChange={(o) => {
        if (submitting && !o) {
          return;
        }
        setOpen(o);
        if (!o) {
          reset();
        }
      }}
    >
      {controlled ? null : (
        <DialogTrigger asChild={true}>
          <Button variant="outline" size="sm" >
            {copy.trigger}
          </Button>
        </DialogTrigger>
      )}
      <DialogContent
        className="sm:max-w-sm"
        showCloseButton={!submitting}
        onEscapeKeyDown={(event) => {
          if (submitting) {
            event.preventDefault();
          }
        }}
        onInteractOutside={(event) => {
          if (submitting) {
            event.preventDefault();
          }
        }}
      >
        <form onSubmit={submit}>
          <DialogHeader>
            <DialogTitle>{forAccountCreation ? copy.submit : copy.title}</DialogTitle>
            <DialogDescription>
              {forAccountCreation ? t("settings.accounts.ownerPasswordDescription") : copy.description}
            </DialogDescription>
          </DialogHeader>
          <div className="mt-4 space-y-3">
            {initial ? null : (
              <div className="space-y-1.5">
                <Label htmlFor="cp-current">
                  {t("settings.general.passwordDialog.currentPassword")}
                </Label>
                <Input
                  id="cp-current"
                  type="password"
                  autoComplete="current-password"
                  value={current}
                  onChange={(e) => setCurrent(e.target.value)}
                  minLength={MIN_PASSWORD_LENGTH}
                  disabled={submitting}
                />
                {currentTooShort ? (
                  <p className="text-xs text-destructive" aria-live="polite">
                    {t("settings.general.passwordDialog.currentTooShort", {
                      minLength: MIN_PASSWORD_LENGTH,
                    })}
                  </p>
                ) : null}
              </div>
            )}
            <div className="space-y-1.5">
              <Label htmlFor="cp-new">
                {t("settings.general.passwordDialog.newPassword")}
              </Label>
              <Input
                id="cp-new"
                type="password"
                autoComplete="new-password"
                value={next}
                onChange={(e) => setNext(e.target.value)}
                minLength={MIN_PASSWORD_LENGTH}
                disabled={submitting}
              />
              {nextTooShort || nextHasSpaces || samePassword ? (
                <p className="text-xs text-destructive" aria-live="polite">
                  {nextTooShort
                    ? t("settings.general.passwordDialog.newTooShort", {
                        minLength: MIN_PASSWORD_LENGTH,
                      })
                    : nextHasSpaces
                      ? t("settings.general.passwordDialog.newHasSpaces")
                      : t("settings.general.passwordDialog.samePassword")}
                </p>
              ) : null}
            </div>
            <div className="space-y-1.5">
              <Label htmlFor="cp-confirm">
                {t("settings.general.passwordDialog.confirmPassword")}
              </Label>
              <Input
                id="cp-confirm"
                type="password"
                autoComplete="new-password"
                value={confirm}
                onChange={(e) => setConfirm(e.target.value)}
                minLength={MIN_PASSWORD_LENGTH}
                disabled={submitting}
              />
              {mismatch ? (
                <p className="text-xs text-destructive" aria-live="polite">
                  {t("settings.general.passwordDialog.mismatch")}
                </p>
              ) : null}
            </div>
          </div>
          <DialogFooter className="mt-5">
            <Button variant="dark" type="submit" disabled={disabled}>
              {submitting ? copy.submitting : copy.submit}
            </Button>
          </DialogFooter>
        </form>
      </DialogContent>
    </Dialog>
  );
}

/** A Desktop owner still on the seeded password has none to give, so sets a first one instead. */
export function useOwnPasswordPending(): [boolean, () => void] {
  const owner = useIsAccountOwner();
  const [initial, setInitial] = useState(false);
  useEffect(() => {
    if (!(isTauri && owner)) return;
    let live = true;
    void fetchAuthStatus()
      .then((status) => {
        if (live) setInitial(status.requires_password_change);
      })
      .catch(() => undefined);
    return () => {
      live = false;
    };
  }, [owner]);
  return [initial, () => setInitial(false)];
}

export function AccountPasswordDialog() {
  const [initial, settled] = useOwnPasswordPending();
  return <ChangePasswordDialog initial={initial} onDone={settled} />;
}
