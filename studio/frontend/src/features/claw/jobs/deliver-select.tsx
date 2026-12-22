// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { useT } from "@/i18n";
import type { ReactElement } from "react";
import type { ClawJob } from "../types";

export function DeliverSelect({
  value,
  onChange,
  className,
}: {
  value: ClawJob["deliver"];
  onChange: (deliver: ClawJob["deliver"]) => void;
  className?: string;
}): ReactElement {
  const t = useT();
  return (
    <Select
      value={value}
      onValueChange={(deliver) => onChange(deliver as ClawJob["deliver"])}
    >
      <SelectTrigger
        size="sm"
        className={
          className ??
          "max-w-44 border-transparent bg-muted text-ui-13 text-muted-foreground shadow-none hover:text-foreground"
        }
        aria-label={t("claw.jobs.delivers")}
        title={`${t("claw.jobs.delivers")}: ${t("claw.jobs.deliversHint")}`}
      >
        <SelectValue>{t(`claw.jobs.deliver.${value}`)}</SelectValue>
      </SelectTrigger>
      <SelectContent className="max-w-80">
        {(["on_finding", "always", "never"] as const).map((option) => (
          <SelectItem
            key={option}
            value={option}
            textValue={t(`claw.jobs.deliver.${option}`)}
          >
            <span className="flex flex-col">
              <span>{t(`claw.jobs.deliver.${option}`)}</span>
              <span className="text-ui-12 text-muted-foreground">
                {t(`claw.jobs.deliverHint.${option}`)}
              </span>
            </span>
          </SelectItem>
        ))}
      </SelectContent>
    </Select>
  );
}
