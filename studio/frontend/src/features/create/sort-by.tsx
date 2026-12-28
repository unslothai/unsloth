// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { MenuIcon } from "@/components/gallery-strip-parts";
import {
  DropdownMenuRadioGroup,
  DropdownMenuRadioItem,
  DropdownMenuSeparator,
  DropdownMenuSub,
  DropdownMenuSubContent,
  DropdownMenuSubTrigger,
} from "@/components/ui/dropdown-menu";
import { SortIcon } from "@/lib/sort-icon";

import { useCreateView } from "./create-store";
import type { WallMedia } from "./wall-items";
import { type SortBy, sortedBy } from "./wall-sort";

const stayOpen = (event: Event) => event.preventDefault();

export function SortByMenu({
  kind,
  size = "Size",
}: {
  kind: WallMedia;
  size?: string;
}) {
  const sort = useCreateView((s) => s.sorts[kind]);
  const setSort = useCreateView((s) => s.setSort);
  const ways: { value: SortBy; label: string }[] = [
    { value: "updated", label: "Last updated" },
    { value: "name", label: "Name" },
    { value: "size", label: size },
  ];
  return (
    <DropdownMenuSub>
      <DropdownMenuSubTrigger>
        <MenuIcon icon={SortIcon} />
        Sort by
        <span className="min-w-0 flex-1 truncate text-right text-muted-foreground">
          {ways.find(({ value }) => value === sort.by)?.label}
        </span>
      </DropdownMenuSubTrigger>
      <DropdownMenuSubContent className="unsloth-plus-menu sidebar-row-menu create-menu create-pill-menu w-48">
        <DropdownMenuRadioGroup
          value={sort.by}
          onValueChange={(by) => setSort(kind, sortedBy(sort, by as SortBy))}
        >
          {ways.map(({ value, label }) => (
            <DropdownMenuRadioItem key={value} value={value} onSelect={stayOpen}>
              {label}
            </DropdownMenuRadioItem>
          ))}
        </DropdownMenuRadioGroup>
        <DropdownMenuSeparator />
        <DropdownMenuRadioGroup
          value={sort.ascending ? "up" : "down"}
          onValueChange={(way) =>
            setSort(kind, { ...sort, ascending: way === "up" })
          }
        >
          <DropdownMenuRadioItem value="down" onSelect={stayOpen}>
            Descending
          </DropdownMenuRadioItem>
          <DropdownMenuRadioItem value="up" onSelect={stayOpen}>
            Ascending
          </DropdownMenuRadioItem>
        </DropdownMenuRadioGroup>
      </DropdownMenuSubContent>
    </DropdownMenuSub>
  );
}
