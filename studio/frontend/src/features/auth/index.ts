// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified 2026-11-27: expose profile-aware session marks and storage-boundary events.
// Modified 2026-11-27: expose hydrated profile startup and hub-verification interfaces.
// Modified 2026-11-27: expose profile record saving for the Settings connection panel.

export {
  announceConnectionProfileSelection,
  CONNECTION_PROFILE_SELECTED_EVENT,
  loadConnectionProfiles,
  requestLocalConnection,
  saveConnectionProfiles,
  selectConnectionProfile,
  type ConnectionProfile,
} from "./connection-profiles";
export { verifyStudioHub } from "./remote-hub";
export { LoginPage } from "./login-page";
export { ChangePasswordPage } from "./change-password-page";
export {
  authFetch,
  logout,
  refreshSession,
  refreshSessionOutcome,
} from "./api";
export {
  AUTH_SESSION_ENDING_EVENT,
} from "./session-events";
export { isAuthSessionBoundaryEvent } from "./session-boundary";
export { clearProfileSession, readProfileSession } from "./profile-sessions";
export { fetchAuthStatus } from "./login-client";
export {
  AUTH_SESSION_CLEARED_EVENT,
  AUTH_SESSION_MARK_KEY,
  AUTH_SESSION_STORED_EVENT,
  AUTH_TOKEN_KEY,
  clearAuthTokens,
  ensureAuthSessionMark,
  getAuthToken,
  getAuthSessionMark,
  getAuthSessionEpoch,
  getPostAuthRoute,
  hasAuthToken,
  hasRefreshToken,
  hasSettledAuthSession,
  mustChangePassword,
  setMustChangePassword,
  storeAuthTokens,
} from "./session";
export {
  clearTauriAuthFailure,
  getTauriAuthFailure,
  markDesktopSignedOut,
  tauriAutoAuth,
} from "./tauri-auto-auth";
export {
  OWNER_USERNAME,
  isAccountOwner,
  sessionAccount,
  useIsAccountOwner,
  useLoginMode,
} from "./account-session";
