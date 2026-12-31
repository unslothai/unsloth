// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Input } from "@/components/ui/input";
import { useDebouncedValue } from "@/hooks";
import { useEffect, useState } from "react";

/** Holds the text itself, so a letter redraws the field and not the list. */
export function PickerSearchInput({
  onSearch,
  placeholder,
}: {
  onSearch: (query: string) => void;
  placeholder: string;
}) {
  const [query, setQuery] = useState("");
  const debouncedQuery = useDebouncedValue(query);
  useEffect(() => {
    onSearch(debouncedQuery);
  }, [debouncedQuery, onSearch]);
  return (
    <Input
      value={query}
      onChange={(event) => setQuery(event.target.value)}
      placeholder={placeholder}
      data-model-picker-search-input={true}
      className="field-soft h-(--picker-control-h) border-0 pl-8 pr-8 text-sm"
    />
  );
}
