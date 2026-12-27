// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useLocale, useT } from "@/i18n";
import { type ReactElement, Suspense, lazy, useState } from "react";
import { DialogForm } from "./dialog-form";
import { type TokenLimit, formatReset } from "./limit";
import { CurrentPassword, ErrorText } from "./password-field";
import { allowExtraReply, tokenLimitErrorText } from "./store";

const TokenLimitDialog = lazy(() =>
  import("./token-limit-dialog").then((m) => ({ default: m.TokenLimitDialog })),
);

export type LimitDialog = "once" | "settings" | null;

function ExtraReplyDialog({
  resets,
  hasPassword,
  onAllowed,
  onClose,
}: {
  resets: string;
  hasPassword: boolean;
  onAllowed: () => void;
  onClose: () => void;
}) {
  const t = useT();
  const [password, setPassword] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  const allow = async () => {
    setBusy(true);
    try {
      await allowExtraReply(password || undefined);
      onClose();
      onAllowed();
    } catch (cause) {
      setError(tokenLimitErrorText(cause));
      setBusy(false);
    }
  };

  return (
    <DialogForm
      title={t("tokenLimit.onceTitle")}
      description={t("tokenLimit.onceBody", { time: resets })}
      submitLabel={t("tokenLimit.once")}
      busy={busy}
      onSubmit={() => void allow()}
      onClose={onClose}
    >
      {hasPassword ? (
        <CurrentPassword
          value={password}
          onChange={setPassword}
          error={error}
        />
      ) : (
        <div className="mt-4 empty:hidden">
          <ErrorText>{error}</ErrorText>
        </div>
      )}
    </DialogForm>
  );
}

export function LimitDialogs({
  limit,
  open,
  onAllowed,
  onClose,
}: {
  limit: TokenLimit | null;
  open: LimitDialog;
  /** The extra reply may be sent now. */
  onAllowed: () => void;
  onClose: () => void;
}): ReactElement | null {
  const locale = useLocale();
  if (!(limit && open)) return null;
  return open === "once" ? (
    <ExtraReplyDialog
      resets={formatReset(limit, locale)}
      hasPassword={limit.has_password}
      onAllowed={onAllowed}
      onClose={onClose}
    />
  ) : (
    <Suspense fallback={null}>
      <TokenLimitDialog limit={limit} onClose={onClose} />
    </Suspense>
  );
}
