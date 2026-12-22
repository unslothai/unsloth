// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { useT } from "@/i18n";
import { rememberPdfPassword } from "@/lib/pdf-passwords";
import { cn } from "@/lib/utils";
import { type FormEvent, useId, useState } from "react";

/** Asks for a locked PDF's password and remembers it for every view of that file. */
export function PdfPasswordForm({
  file,
  wrong,
  onSubmit,
  compact = false,
  className,
}: {
  file: Blob;
  wrong: boolean;
  onSubmit: () => void;
  /** Just the field, for an attachment card. */
  compact?: boolean;
  className?: string;
}) {
  const t = useT();
  const messageId = useId();
  const [password, setPassword] = useState("");
  const submit = (event: FormEvent) => {
    event.preventDefault();
    // The composer around an attachment card is a form too.
    event.stopPropagation();
    if (password) void rememberPdfPassword(file, password).then(onSubmit);
  };
  const message = t(wrong ? "library.preview.wrongPassword" : "library.preview.locked");
  const field = (
    <Input
      type="password"
      autoComplete="off"
      autoFocus={!compact}
      value={password}
      onChange={(event) => setPassword(event.target.value)}
      onKeyDown={(event) => {
        // A card's field sits inside the composer's form, where Enter would send the message.
        if (compact && event.key === "Enter" && !event.nativeEvent.isComposing) submit(event);
      }}
      placeholder={t("library.preview.password")}
      aria-label={t("library.preview.password")}
      aria-invalid={wrong}
      aria-describedby={messageId}
      className={compact ? "h-7 w-full rounded-lg px-2 text-ui-12" : "h-9 w-48"}
    />
  );
  if (compact) {
    return (
      <div className={cn("flex w-full flex-col gap-1.5", className)}>
        <span id={messageId}>{message}</span>
        {field}
      </div>
    );
  }
  return (
    <form onSubmit={submit} className={cn("flex flex-col items-center gap-3 px-6 text-center", className)}>
      <p id={messageId} className="text-sm text-muted-foreground">
        {message}
      </p>
      <div className="flex items-center gap-2">
        {field}
        <Button type="submit" size="sm" className="h-9" disabled={!password}>
          {t("library.preview.unlock")}
        </Button>
      </div>
    </form>
  );
}
