// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { readSrc } from "./helpers/kit.ts";

test("the refresh arrow above the model list follows the search, also when it fails and the list stays", () => {
  const page = readSrc("features/hub/hub-page.tsx");
  const start = page.indexOf("const catalogHeader = useMemo(");
  const header = page.slice(start, page.indexOf("const downloadedHeader = useMemo(", start));
  const [body, deps] = [header.slice(0, header.lastIndexOf("}, [")), header.slice(header.lastIndexOf("}, ["))];
  const refresh = body.match(/onRefresh=\{(\w+)\}\s*isRefreshing=\{(\w+)\}/);
  assert.ok(refresh, "the header shows the refresh button");
  for (const value of refresh.slice(1)) {
    assert.match(deps, new RegExp(`\\b${value}\\b`), `${value} redraws the header`);
  }
});
