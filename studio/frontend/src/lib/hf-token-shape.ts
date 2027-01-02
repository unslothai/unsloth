// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

const COMPLETE_HF_TOKEN = /^hf_(?:[A-Za-z0-9]{34}|oauth_[A-Za-z0-9]{30,})$/;

export function isCompleteHfTokenShape(token: string): boolean {
  return COMPLETE_HF_TOKEN.test(token);
}

/** huggingface.co only issues `hf_` tokens; a custom endpoint may issue any. */
export function hfTokenError(token: string, customEndpoint: boolean): string | null {
  if (!customEndpoint) {
    return token.startsWith("hf_")
      ? null
      : "Token must start with hf_, unless you set a custom Hugging Face endpoint.";
  }
  // fetch throws on such a header.
  return /^[\x21-\x7e]+$/.test(token)
    ? null
    : "Token has a space or special character. Copy it again.";
}
