// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import {
	MAX_CUSTOM_EXPIRY_DAYS,
	parseCustomExpiryDays,
} from "../src/features/settings/lib/api-key-expiry.ts";
import { readSrc } from "./helpers/kit.ts";

test("parseCustomExpiryDays accepts 1..36500 whole days and rejects invalid inputs", () => {
	assert.equal(parseCustomExpiryDays("1"), 1);
	assert.equal(parseCustomExpiryDays(" 14 "), 14);
	assert.equal(parseCustomExpiryDays(String(MAX_CUSTOM_EXPIRY_DAYS)), MAX_CUSTOM_EXPIRY_DAYS);
	assert.equal(parseCustomExpiryDays("0"), null);
	assert.equal(parseCustomExpiryDays("-5"), null);
	assert.equal(parseCustomExpiryDays("1.5"), null);
	assert.equal(parseCustomExpiryDays("36501"), null);
	assert.equal(parseCustomExpiryDays("abc"), null);
});

test("CreateKeyForm exposes 1d, 365d, and Custom expiration options", () => {
	const expiryLib = readSrc("features/settings/lib/api-key-expiry.ts");
	assert.match(expiryLib, /label:\s*"1d",\s*value:\s*1/);
	assert.match(expiryLib, /label:\s*"365d",\s*value:\s*365/);
	const form = readSrc("features/settings/components/create-key-form.tsx");
	assert.match(form, /aria-label="Custom expiration days"/);
});
