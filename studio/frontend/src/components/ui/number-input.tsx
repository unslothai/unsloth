// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Input } from "@/components/ui/input";
import { useNumberDraft } from "@/hooks/use-number-draft";
import type { ComponentProps, ReactElement } from "react";

export function NumberInput({
  value,
  onChange,
  ...props
}: Omit<ComponentProps<typeof Input>, "type" | "onBlur">): ReactElement {
  return <Input {...props} {...useNumberDraft(value, onChange)} />;
}
