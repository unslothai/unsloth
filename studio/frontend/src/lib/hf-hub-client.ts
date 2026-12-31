// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  listDatasets as sdkListDatasets,
  listFiles as sdkListFiles,
  listModels as sdkListModels,
  modelInfo as sdkModelInfo,
} from "@huggingface/hub";

type HubParams = {
  accessToken?: string;
  credentials?: { accessToken?: string };
  fetch?: typeof fetch;
};

/** The SDK throws on a token without `hf_`, which other Hub servers issue, so send it in fetch. */
function withAnyToken<P>(params: P): P {
  const given = (params ?? {}) as HubParams;
  const token = given.accessToken || given.credentials?.accessToken;
  if (!token || token.startsWith("hf_")) return params;
  const send = given.fetch ?? fetch;
  return {
    ...params,
    accessToken: undefined,
    credentials: undefined,
    fetch: ((input, init) => {
      const headers = new Headers(init?.headers);
      headers.set("Authorization", `Bearer ${token}`);
      return send(input, { ...init, headers });
    }) as typeof fetch,
  };
}

export const listModels = ((params) =>
  sdkListModels(withAnyToken(params))) as typeof sdkListModels;

export const listDatasets = ((params) =>
  sdkListDatasets(withAnyToken(params))) as typeof sdkListDatasets;

export const listFiles = ((params) =>
  sdkListFiles(withAnyToken(params))) as typeof sdkListFiles;

export const modelInfo = ((params) =>
  sdkModelInfo(withAnyToken(params))) as typeof sdkModelInfo;
