// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export { type ConnectorAuthState, listConnectorAuthState } from "./api";
export { useConnectorsDeepLink } from "./deep-link-store";

export async function loadConnectorsPage() {
  const { ConnectorsPage } = await import("./connectors-page");
  return { default: ConnectorsPage };
}
