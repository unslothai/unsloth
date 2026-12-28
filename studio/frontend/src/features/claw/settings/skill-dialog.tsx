// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { type ReactElement, useMemo } from "react";
import { ChatSkillsDialog } from "@/features/chat/components/chat-skills-dialog";

export function SkillDialog({ skill, onClose }: { skill: string | null; onClose: () => void }): ReactElement | null {
  // The dialog starts over whenever its target is a new object.
  const target = useMemo(() => (skill ? { kind: "skill" as const, key: skill } : null), [skill]);
  // Only a new skill offers an import, and this dialog opens a saved one.
  return target ? <ChatSkillsDialog target={target} onClose={onClose} onImport={onClose} /> : null;
}
