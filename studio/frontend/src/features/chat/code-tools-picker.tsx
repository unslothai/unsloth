// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { ChevronDownStandardIcon } from "@/lib/chevron-icons";
import { Cancel01Icon, CodeIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useState } from "react";

import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { useT } from "@/i18n";
import { MenuTickIcon } from "@/lib/tick-icon";

import {
  CODE_TOOL_NAMES,
  isCodeToolEnabled,
  useCodeToolSelectionStore,
} from "./stores/code-tool-selection-store";

/** Display labels for the pickable local tools (#23368). */
export const CODE_TOOL_LABEL_KEYS = {
  python: "chatComposer.toolPython",
  terminal: "chatComposer.toolTerminal",
  edit_file: "chatComposer.toolEditFile",
  view_image: "chatComposer.toolViewImage",
} as const;

/**
 * The Tools pill with its per-tool dropdown (#23368), mirroring the Skills and
 * MCP pills: the pill body/caret opens the picker, the glyph's hover X turns
 * the whole category off without opening it. Unlike Skills the pill always
 * renders, because Tools is a category toggle the user turns on from here.
 * Choosing tools also turns the pill on, since unticking tools under an off
 * pill would otherwise do nothing. Only Unsloth's local tools are pickable;
 * a provider's hosted `code_execution` is a different trust boundary and
 * stays controlled by the pill alone.
 */
export function CodeToolsPill({
  active,
  disabled,
  onToggle,
  side = "bottom",
  /**
   * Whether the pill runs Unsloth's local tools on this connection. On a
   * provider with its own sandbox the pill runs the provider's hosted
   * `code_execution` instead, which the picker deliberately cannot select:
   * picking a local tool there must not turn the pill (and hosted execution)
   * on as a side effect. Defaults to true for the local composer surfaces.
   */
  pickerEnablesPill = true,
}: {
  active: boolean;
  disabled: boolean;
  onToggle: () => void;
  side?: "top" | "bottom";
  pickerEnablesPill?: boolean;
}) {
  const t = useT();
  const [open, setOpen] = useState(false);
  const enabled = useCodeToolSelectionStore((s) => s.enabled);
  const toggleTool = useCodeToolSelectionStore((s) => s.toggle);
  const pickedCount = CODE_TOOL_NAMES.filter((name) =>
    isCodeToolEnabled(enabled, name),
  ).length;

  return (
    <DropdownMenu open={open} onOpenChange={setOpen}>
      <DropdownMenuTrigger asChild={true}>
        <button
          type="button"
          disabled={disabled}
          className="composer-pill-btn"
          data-pill-label="Tools"
          data-active={active && !disabled ? "true" : "false"}
          aria-label={t("settings.chat.menu.tools")}
        >
          {/* Outside compact mode, the hover X turns Tools off without opening the menu. */}
          <span
            role="button"
            aria-label={t("chatComposer.disableTools")}
            tabIndex={-1}
            onPointerDown={(e) => {
              if (e.currentTarget.closest('[data-pill-compact="true"]')) return;
              e.stopPropagation();
            }}
            onClick={(e) => {
              if (e.currentTarget.closest('[data-pill-compact="true"]')) return;
              e.stopPropagation();
              if (active) onToggle();
            }}
            className="composer-pill-glyph cursor-pointer"
          >
            <HugeiconsIcon
              icon={CodeIcon}
              className="size-[calc(18.5px*var(--ui-space-scale,1))]"
              strokeWidth={2}
            />
            <HugeiconsIcon icon={Cancel01Icon} className="composer-pill-x" />
          </span>
          <span>{t("settings.chat.menu.tools")}</span>
          <HugeiconsIcon
            icon={ChevronDownStandardIcon}
            strokeWidth={1.5}
            className="composer-pill-caret size-[calc(15px*var(--ui-space-scale,1))]"
          />
        </button>
      </DropdownMenuTrigger>
      <DropdownMenuContent
        side={side}
        align="start"
        sideOffset={0}
        avoidCollisions={true}
        className="unsloth-plus-menu mcp-menu w-[calc(232px*var(--ui-space-scale,1))]"
      >
        <DropdownMenuLabel>
          {t("chatComposer.toolPickerTitle")}
          {pickedCount < CODE_TOOL_NAMES.length
            ? t("chatComposer.toolPickerCount", { count: pickedCount })
            : ""}
        </DropdownMenuLabel>
        {CODE_TOOL_NAMES.map((name) => {
          const on = isCodeToolEnabled(enabled, name);
          return (
            <DropdownMenuItem
              key={name}
              onSelect={(event) => {
                event.preventDefault();
                toggleTool(name);
                if (!active && pickerEnablesPill) onToggle();
              }}
              aria-label={t(
                on ? "chatComposer.toolDisable" : "chatComposer.toolEnable",
                {
                  name: t(CODE_TOOL_LABEL_KEYS[name]),
                },
              )}
              className={on ? "text-primary font-medium" : undefined}
            >
              <span className="truncate">{t(CODE_TOOL_LABEL_KEYS[name])}</span>
              {on ? (
                <HugeiconsIcon
                  icon={MenuTickIcon}
                  strokeWidth={2}
                  className="ml-auto"
                />
              ) : null}
            </DropdownMenuItem>
          );
        })}
      </DropdownMenuContent>
    </DropdownMenu>
  );
}
