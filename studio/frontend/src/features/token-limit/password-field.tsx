// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Input } from "@/components/ui/input";
import { getAuthToken, sessionAccount, useLoginMode } from "@/features/auth";
import { useT } from "@/i18n";
import { cn } from "@/lib/utils";
import { ViewIcon, ViewOffSlashIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { type ComponentProps, useState } from "react";

const RECOVERY_COMMAND = "unsloth studio reset-token-limit-password";

/** Typed only once, so it can be shown. */
export function PasswordInput({
  className,
  ...props
}: Omit<ComponentProps<typeof Input>, "type">) {
  const t = useT();
  const [shown, setShown] = useState(false);
  return (
    <div className={cn("relative", className)}>
      <Input
        type={shown ? "text" : "password"}
        data-own-reveal=""
        spellCheck={false}
        aria-label={t("settings.general.password")}
        {...props}
        className="pe-10"
      />
      <button
        type="button"
        aria-label={t(
          shown ? "tokenLimit.hidePassword" : "tokenLimit.showPassword",
        )}
        onClick={() => setShown(!shown)}
        className="absolute end-1.5 top-1/2 flex size-7 -translate-y-1/2 cursor-pointer items-center justify-center rounded-full text-muted-foreground transition-colors hover:text-foreground focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring"
      >
        <HugeiconsIcon
          icon={shown ? ViewOffSlashIcon : ViewIcon}
          className="size-3.5"
        />
      </button>
    </div>
  );
}

/** Asks for the password already set, with the way out for someone who forgot it. */
export function CurrentPassword({
  value,
  onChange,
  error,
}: {
  value: string;
  onChange: (value: string) => void;
  error: string;
}) {
  const t = useT();
  // The command needs a name once there are several accounts.
  const several = useLoginMode() === "multi";
  const account = several ? sessionAccount(getAuthToken()) : null;
  return (
    <div className="mt-4 flex flex-col gap-3">
      <PasswordInput
        autoComplete="off"
        autoFocus={true}
        required={true}
        placeholder={t("settings.general.password")}
        aria-invalid={error ? true : undefined}
        value={value}
        onChange={(event) => onChange(event.target.value)}
      />
      <ErrorText>{error}</ErrorText>
      <p className="text-xs leading-relaxed text-muted-foreground">
        {t("tokenLimit.forgot")}{" "}
        <code className="select-all break-words rounded bg-muted px-1 py-0.5 text-foreground">
          {account
            ? `${RECOVERY_COMMAND} --username ${account.username}`
            : RECOVERY_COMMAND}
        </code>
      </p>
    </div>
  );
}

export function ErrorText({ children }: { children: string }) {
  return children ? (
    <p role="alert" className="text-xs text-destructive">
      {children}
    </p>
  ) : null;
}
