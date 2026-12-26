// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { useT } from "@/i18n";
import { type ReactElement, useState } from "react";

export function SavedTextField({
  label,
  value,
  draft,
  setDraft,
  placeholder,
  disabled = false,
  onSave,
}: {
  label: string;
  value: string;
  draft: string | null;
  setDraft: (value: string | null) => void;
  placeholder?: string;
  disabled?: boolean;
  onSave: (value: string) => Promise<boolean>;
}): ReactElement {
  const t = useT();
  const [saving, setSaving] = useState(false);
  const next = (draft ?? value).trim();
  const ready = next !== value;

  const save = async () => {
    if (!ready || disabled || saving) return;
    setSaving(true);
    try {
      if (await onSave(next)) setDraft(null);
    } finally {
      setSaving(false);
    }
  };

  return (
    <div className="flex min-w-0 max-w-full items-center gap-2">
      <Input
        type="text"
        autoComplete="off"
        spellCheck={false}
        aria-label={label}
        value={draft ?? value}
        placeholder={placeholder}
        disabled={disabled || saving}
        onChange={(event) => setDraft(event.target.value)}
        onKeyDown={(event) => {
          if (event.key === "Enter") void save();
        }}
        className="h-control w-60 min-w-0"
      />
      <Button
        variant="outline"
        size="sm"
        disabled={disabled || saving || !ready}
        onClick={() => void save()}
      >
        {saving ? t("common.saving") : t("common.save")}
      </Button>
    </div>
  );
}
