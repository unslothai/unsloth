// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { loadWithStubs } from "./helpers/module-stubs.ts";
import type { SignInResult } from "../src/features/connectors/use-connector-sign-in.ts";

type SignInModule = typeof import("../src/features/connectors/use-connector-sign-in.ts");

for (const stage of ["create", "start"]) {
  test(`cancelling during ${stage} cannot reopen a popup or lose the provisional id`, async (context) => {
    const original = Object.getOwnPropertyDescriptor(globalThis, "window");
    Object.defineProperty(globalThis, "window", {
      configurable: true, value: { location: { href: "http://localhost/" } },
    });
    context.after(() => {
      if (original) Object.defineProperty(globalThis, "window", original);
      else Reflect.deleteProperty(globalThis, "window");
    });
    const results: SignInResult[] = [];
    const cancelled: string[] = [];
    const opened: string[] = [];
    const started: string[] = [];
    let release!: () => void;
    const pending = new Promise<void>((done) => { release = done; });
    const { useConnectorSignIn } = loadWithStubs<SignInModule>(
      new URL("../src/features/connectors/use-connector-sign-in.ts", import.meta.url),
      {
        react: {
          useRef: (current: unknown) => ({ current }),
          useEffect: () => undefined,
          useCallback: (fn: unknown) => fn,
          useState: () => [{}, () => undefined],
        },
        "@/i18n": { useT: () => (key: string) => key },
        "@/lib/api-base": { isTauri: true, apiUrl: () => "/callback" },
        "@/lib/open-link": { openExternalLink: (url: string) => opened.push(url) },
        "./connector-model": { isSafeAuthorizationUrl: () => true },
        "./api": {
          startConnectorSignIn: async (target: string) => {
            started.push(target);
            await pending;
            return { status: "waiting", flow_id: "flow", authorization_url: "https://example.test/" };
          },
          cancelConnectorSignIn: async (id: string) => cancelled.push(id),
        },
      },
    );
    const signIn = useConnectorSignIn((result) => results.push(result));
    const task = signIn.start("new:custom", {
      create: async () => {
        if (stage === "create") await pending;
        return "provisional";
      },
    });
    await Promise.resolve();
    await signIn.cancel("new:custom");
    release();
    await task;
    assert.deepEqual(started, stage === "start" ? ["provisional"] : []);
    assert.deepEqual(cancelled, stage === "start" ? ["flow"] : []);
    assert.deepEqual(opened, []);
    assert.deepEqual(results.map((result) => [result.serverId, result.cancelled]), [["provisional", true]]);
  });
}
