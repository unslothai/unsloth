// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { validateHfToken } from "@/features/hf-auth";
import { useIsCustomHfEndpoint } from "@/lib/hf-endpoint";
import { isCompleteHfTokenShape } from "@/lib/hf-token-shape";
import { useEffect, useRef, useState } from "react";
import { useDebouncedValue } from "./use-debounced-value";

export interface HfTokenValidationState {
  isValid: boolean | null;
  error: string | null;
  isChecking: boolean;
}

const INITIAL: HfTokenValidationState = {
  isValid: null,
  error: null,
  isChecking: false,
};

interface CompletedValidation extends HfTokenValidationState {
  token: string;
}

const NO_COMPLETED_VALIDATION: CompletedValidation = {
  ...INITIAL,
  token: "",
};

/** Debounced; isValid is null until checked. */
export function useHfTokenValidation(token: string): HfTokenValidationState {
  const normalizedToken = token.trim().replace(/^["']+|["']+$/g, "");
  const debouncedToken = useDebouncedValue(normalizedToken, 500);
  const [completed, setCompleted] = useState<CompletedValidation>(
    NO_COMPLETED_VALIDATION,
  );
  const versionRef = useRef(0);
  const customEndpoint = useIsCustomHfEndpoint();
  const shouldValidate = isCompleteHfTokenShape(debouncedToken);

  useEffect(() => {
    if (!shouldValidate) {
      versionRef.current += 1;
      return;
    }
    const version = ++versionRef.current;
    void validateHfToken(debouncedToken).then(
      (result) => {
        if (versionRef.current !== version) return;
        if (result.status === "valid") {
          setCompleted({
            token: debouncedToken,
            isValid: true,
            error: null,
            isChecking: false,
          });
        } else if (result.status === "invalid") {
          setCompleted({
            token: debouncedToken,
            isValid: false,
            error: "invalid or expired token",
            isChecking: false,
          });
        } else if (result.status === "rate_limited") {
          const wait = result.retryAfterSeconds
            ? ` Try again in about ${Math.ceil(result.retryAfterSeconds / 60)} minute(s).`
            : " Try again later.";
          setCompleted({
            token: debouncedToken,
            isValid: null,
            error: `Token verification is rate limited.${wait}`,
            isChecking: false,
          });
        } else {
          setCompleted({
            token: debouncedToken,
            isValid: null,
            error:
              "Could not verify the token. Check your connection and try again.",
            isChecking: false,
          });
        }
      },
      () => {
        if (versionRef.current !== version) return;
        setCompleted({
          token: debouncedToken,
          isValid: null,
          error:
            "Could not verify the token. Check your connection and try again.",
          isChecking: false,
        });
      },
    );
  }, [debouncedToken, shouldValidate]);

  if (normalizedToken && !normalizedToken.startsWith("hf_") && !customEndpoint) {
    return {
      isValid: false,
      error: "Token must start with hf_, unless you set a custom Hugging Face endpoint.",
      isChecking: false,
    };
  }
  if (!isCompleteHfTokenShape(normalizedToken)) return INITIAL;
  if (completed.token !== normalizedToken) {
    return { isValid: null, error: null, isChecking: true };
  }
  return {
    isValid: completed.isValid,
    error: completed.error,
    isChecking: false,
  };
}
