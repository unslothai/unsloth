// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

//! Public Studio hub origins needed before the native CSP context is built.
//!
//! The browser profile record remains authoritative. This mirror contains origins only: never
//! profile names, session tokens, passwords, or credentialed URLs. A newly seen origin applies on
//! the next native process launch; the renderer relaunches once after this command persists it.
//!
//! Modified 2026-11-27: verify a hub's public health natively before its origin enters the mirror.

use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Duration;
use tauri::Manager;
use url::Url;

const MIRROR_FILE: &str = "remote-hub-origins-v1.json";
const MIRROR_VERSION: u32 = 1;
pub const HUB_URLS_ENV: &str = "UNSLOTH_STUDIO_HUB_URLS";
/// The launcher-provided `HUB_URLS_ENV` value, recorded before the mirror is merged in.
/// A relaunched process inherits the merged environment its predecessor set, so without
/// this record the predecessor's mirrored origins are indistinguishable from explicit
/// launcher configuration — a removed hub would return to the CSP, and an emptied
/// mirror would leave the inherited value standing.
const HUB_URLS_LAUNCHER_ENV: &str = "UNSLOTH_STUDIO_HUB_URLS_LAUNCHER";
const VERIFY_TIMEOUT: Duration = Duration::from_secs(8);
const STUDIO_SERVICE: &str = "Unsloth UI Backend";

#[derive(Debug, Deserialize, Serialize)]
struct PublicHubMirror {
    version: u32,
    origins: Vec<String>,
}

#[derive(Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RemoteProfileSync {
    pub reload_required: bool,
    pub origins: Vec<String>,
}

#[derive(Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct VerifiedStudioHub {
    pub service: String,
    pub studio_root_id: String,
}

fn mirror_path(config_dir: &Path) -> PathBuf {
    config_dir.join(MIRROR_FILE)
}

/// Reduce a configured Studio URL to its public origin. Credentialed or non-HTTP(S) input is
/// rejected rather than sanitized into something the user did not configure.
fn public_origin(raw: &str) -> Option<String> {
    let raw = raw.trim();
    // Task 1's native CSP input also accepts a bare host and treats it as HTTPS.
    let with_scheme = if raw.contains("://") {
        raw.to_string()
    } else {
        format!("https://{raw}")
    };
    let url = Url::parse(&with_scheme).ok()?;
    if !matches!(url.scheme(), "http" | "https")
        || !url.username().is_empty()
        || url.password().is_some()
        || url.query().is_some()
        || url.fragment().is_some()
        || url.host_str().is_none()
    {
        return None;
    }
    Some(url.origin().ascii_serialization())
}

fn sanitize_origins<I>(values: I) -> Vec<String>
where
    I: IntoIterator<Item = String>,
{
    values
        .into_iter()
        .filter_map(|value| public_origin(&value))
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect()
}

fn read_origins(config_dir: &Path) -> Vec<String> {
    let Ok(raw) = fs::read_to_string(mirror_path(config_dir)) else {
        return Vec::new();
    };
    let Ok(record) = serde_json::from_str::<PublicHubMirror>(&raw) else {
        return Vec::new();
    };
    if record.version != MIRROR_VERSION {
        return Vec::new();
    }
    sanitize_origins(record.origins)
}

fn write_origins(config_dir: &Path, origins: &[String]) -> Result<(), String> {
    fs::create_dir_all(config_dir)
        .map_err(|error| format!("Could not create the remote-profile configuration directory: {error}"))?;
    let path = mirror_path(config_dir);
    let record = PublicHubMirror {
        version: MIRROR_VERSION,
        origins: origins.to_vec(),
    };
    let bytes = serde_json::to_vec(&record)
        .map_err(|error| format!("Could not serialize public remote hub origins: {error}"))?;
    let mut temporary = tempfile::NamedTempFile::new_in(config_dir)
        .map_err(|error| format!("Could not stage public remote hub origins: {error}"))?;
    temporary
        .write_all(&bytes)
        .map_err(|error| format!("Could not stage public remote hub origins: {error}"))?;
    temporary
        .persist(&path)
        .map(|_| ())
        .map_err(|error| format!("Could not save public remote hub origins: {error}"))
}

/// Merge the mirror with any explicit launcher-provided value, preserving Tasks 1's CSP input.
fn merged_environment_value(existing: &str, mirrored: &[String]) -> String {
    let configured = sanitize_origins(
        existing
            .split(';')
            .map(str::to_string)
            .collect::<Vec<_>>(),
    );
    sanitize_origins(configured.into_iter().chain(mirrored.iter().cloned())).join(";")
}

/// The environment update for one launch: the value `HUB_URLS_ENV` should hold, and
/// the launcher value to record for a relaunched successor. `recorded_launcher` is
/// present only when a previous process already merged the mirror into `inherited`;
/// when it is absent, `inherited` is the launcher's own configuration.
fn planned_environment(
    inherited: Option<&str>,
    recorded_launcher: Option<&str>,
    mirrored: &[String],
) -> (Option<String>, String) {
    let launcher = recorded_launcher.or(inherited).unwrap_or_default().to_string();
    let merged = merged_environment_value(&launcher, mirrored);
    let value = if merged.is_empty() { None } else { Some(merged) };
    (value, launcher)
}

/// Called by main before the Tauri builder creates any webview.
pub fn load_hub_urls_into_environment(config_dir: &Path) {
    let mirrored = read_origins(config_dir);
    let inherited = std::env::var(HUB_URLS_ENV).ok();
    let recorded_launcher = std::env::var(HUB_URLS_LAUNCHER_ENV).ok();
    let (value, launcher) = planned_environment(
        inherited.as_deref(),
        recorded_launcher.as_deref(),
        &mirrored,
    );
    match value {
        Some(value) => std::env::set_var(HUB_URLS_ENV, value),
        None => std::env::remove_var(HUB_URLS_ENV),
    }
    std::env::set_var(HUB_URLS_LAUNCHER_ENV, launcher);
}

fn synchronize_with_launch(
    config_dir: &Path,
    hub_urls: Vec<String>,
    launch_urls: &str,
) -> Result<RemoteProfileSync, String> {
    let previous = read_origins(config_dir);
    let origins = sanitize_origins(hub_urls);
    // The mirror records the next launch. Only the environment captured by this process's CSP
    // proves an origin works now, so a failed relaunch cannot be forgotten on the next sync.
    let launch_origins = sanitize_origins(
        launch_urls
            .split(';')
            .map(str::to_string)
            .collect::<Vec<_>>(),
    );
    let reload_required = origins
        .iter()
        .any(|origin| !launch_origins.contains(origin));
    if origins != previous {
        write_origins(config_dir, &origins)?;
    }
    Ok(RemoteProfileSync {
        reload_required,
        origins,
    })
}

fn synchronize(config_dir: &Path, hub_urls: Vec<String>) -> Result<RemoteProfileSync, String> {
    let launch_urls = std::env::var(HUB_URLS_ENV).unwrap_or_default();
    synchronize_with_launch(config_dir, hub_urls, &launch_urls)
}

#[tauri::command]
pub fn sync_remote_profiles(
    app: tauri::AppHandle,
    hub_urls: Vec<String>,
) -> Result<RemoteProfileSync, String> {
    let config_dir = app
        .path()
        .app_config_dir()
        .map_err(|error| format!("Could not determine app configuration directory: {error}"))?;
    synchronize(&config_dir, hub_urls)
}

/// The health URL for a configured Studio base, keeping any proxy path (/studio/api/health).
fn health_url(base_url: &str) -> Result<Url, String> {
    let raw = base_url.trim();
    if raw.is_empty() {
        return Err("A Studio hub URL is required.".to_string());
    }
    let with_scheme = if raw.contains("://") {
        raw.to_string()
    } else {
        format!("https://{raw}")
    };
    let mut url = Url::parse(&with_scheme)
        .map_err(|error| format!("The Studio hub URL is invalid: {error}"))?;
    if !matches!(url.scheme(), "http" | "https")
        || !url.username().is_empty()
        || url.password().is_some()
        || url.query().is_some()
        || url.fragment().is_some()
        || url.host_str().is_none()
    {
        return Err(
            "A Studio hub URL must be an HTTP(S) address without credentials, a query, or a fragment."
                .to_string(),
        );
    }
    let path = format!("{}/api/health", url.path().trim_end_matches('/'));
    url.set_path(&path);
    Ok(url)
}

/// Verifies the public health identity through native HTTP, so a brand-new origin can be
/// trusted before it exists in the webview's connect-src.
#[tauri::command]
pub async fn verify_remote_hub(base_url: String) -> Result<VerifiedStudioHub, String> {
    let url = health_url(&base_url)?;
    let client = reqwest::Client::builder()
        .timeout(VERIFY_TIMEOUT)
        .redirect(reqwest::redirect::Policy::none())
        .build()
        .map_err(|error| format!("Could not create the Studio hub health client: {error}"))?;
    let response = client
        .get(url)
        .send()
        .await
        .map_err(|error| format!("Could not reach the Studio hub: {error}"))?;
    if !response.status().is_success() {
        return Err(format!(
            "The Studio hub health check returned HTTP {}.",
            response.status().as_u16()
        ));
    }
    let payload: serde_json::Value = response
        .json()
        .await
        .map_err(|error| format!("The Studio hub health response was not JSON: {error}"))?;
    verified_hub_from_payload(&payload)
}

/// The identity decision on a health payload, pure so it is testable without a hub.
fn verified_hub_from_payload(payload: &serde_json::Value) -> Result<VerifiedStudioHub, String> {
    let service = payload.get("service").and_then(|value| value.as_str());
    let studio_root_id = payload
        .get("studio_root_id")
        .and_then(|value| value.as_str());
    if payload.get("status").and_then(|value| value.as_str()) != Some("healthy")
        || service != Some(STUDIO_SERVICE)
        // An empty id is a launcher-less backend with no install identity:
        // there is nothing to pin a profile's credentials to.
        || studio_root_id.is_none_or(|id| id.trim().is_empty())
    {
        return Err("The selected URL is not a healthy Unsloth Studio hub.".to_string());
    }
    Ok(VerifiedStudioHub {
        service: service.unwrap_or_default().to_string(),
        studio_root_id: studio_root_id.unwrap_or_default().to_string(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn origins_drop_paths_and_reject_credentials_and_non_http_urls() {
        assert_eq!(
            sanitize_origins(vec![
                "https://studio.example.com/base/path".to_string(),
                "https://studio.example.com/another".to_string(),
                "http://studio.tail1234.ts.net:8000/".to_string(),
                "https://user:password@secret.example.com/private".to_string(),
                "https://token@secret.example.com/private".to_string(),
                "ftp://studio.example.com".to_string(),
            ]),
            vec![
                "http://studio.tail1234.ts.net:8000".to_string(),
                "https://studio.example.com".to_string(),
            ]
        );
    }

    #[test]
    fn hub_verification_requires_a_non_empty_install_identity() {
        let healthy = serde_json::json!({
            "status": "healthy",
            "service": STUDIO_SERVICE,
            "studio_root_id": "a".repeat(64),
        });
        let verified = verified_hub_from_payload(&healthy).unwrap();
        assert_eq!(verified.studio_root_id, "a".repeat(64));

        // A launcher-less backend reports an empty id: nothing to pin to.
        let anonymous = serde_json::json!({
            "status": "healthy",
            "service": STUDIO_SERVICE,
            "studio_root_id": "",
        });
        assert!(verified_hub_from_payload(&anonymous).is_err());

        let missing = serde_json::json!({
            "status": "healthy",
            "service": STUDIO_SERVICE,
        });
        assert!(verified_hub_from_payload(&missing).is_err());
    }

    #[test]
    fn sync_persists_only_public_origins_and_marks_only_new_origins_for_reload() {
        let temp = tempfile::tempdir().unwrap();
        let first = synchronize_with_launch(
            temp.path(),
            vec![
                "https://studio.example.com/base".to_string(),
                "https://user:password@secret.example.com".to_string(),
            ],
            "",
        )
        .unwrap();
        assert!(first.reload_required);
        assert_eq!(first.origins, vec!["https://studio.example.com"]);

        let raw = fs::read_to_string(mirror_path(temp.path())).unwrap();
        assert!(!raw.contains("user"));
        assert!(!raw.contains("password"));
        assert!(!raw.contains("secret.example.com"));
        assert!(raw.contains("https://studio.example.com"));

        // The mirror alone must not make a still-unapplied origin look ready.
        let retry = synchronize_with_launch(
            temp.path(),
            vec!["https://studio.example.com".to_string()],
            "",
        )
        .unwrap();
        assert!(retry.reload_required);

        let known = synchronize_with_launch(
            temp.path(),
            vec!["https://studio.example.com/another-base".to_string()],
            "https://studio.example.com",
        )
        .unwrap();
        assert!(!known.reload_required);

        let added = synchronize_with_launch(
            temp.path(),
            vec![
                "https://studio.example.com".to_string(),
                "http://studio.tail1234.ts.net:8000".to_string(),
            ],
            "https://studio.example.com",
        )
        .unwrap();
        assert!(added.reload_required);

        let removed = synchronize_with_launch(
            temp.path(),
            vec!["https://studio.example.com".to_string()],
            "https://studio.example.com;http://studio.tail1234.ts.net:8000",
        )
        .unwrap();
        assert!(!removed.reload_required);
        assert_eq!(read_origins(temp.path()), vec!["https://studio.example.com"]);
    }

    #[test]
    fn health_url_keeps_proxy_paths_and_rejects_credentials() {
        assert_eq!(
            health_url("https://studio.example.com/studio/").unwrap().as_str(),
            "https://studio.example.com/studio/api/health"
        );
        assert_eq!(
            health_url("http://studio.tail1234.ts.net:8000").unwrap().as_str(),
            "http://studio.tail1234.ts.net:8000/api/health"
        );
        assert!(health_url("https://user:password@studio.example.com").is_err());
        assert!(health_url("https://studio.example.com/?token=secret").is_err());
        assert!(health_url("ftp://studio.example.com").is_err());
    }

    #[test]
    fn launch_environment_merges_public_mirror_and_explicit_configuration() {
        let mirrored = vec!["https://studio.example.com".to_string()];
        assert_eq!(
            merged_environment_value(
                "legacy.example.com;http://studio.tail1234.ts.net:8000/base;https://studio.example.com",
                &mirrored,
            ),
            "http://studio.tail1234.ts.net:8000;https://legacy.example.com;https://studio.example.com"
        );
    }

    #[test]
    fn a_relaunch_does_not_resurrect_removed_mirror_origins() {
        // First launch: no launcher configuration, the mirror holds hub A.
        let (value, launcher) = planned_environment(None, None, &["https://a.example.com".to_string()]);
        assert_eq!(value.as_deref(), Some("https://a.example.com"));
        assert_eq!(launcher, "");
        // The user removes A and adds B. The relaunch inherits the merged value,
        // but the recorded launcher value (empty) identifies it as self-set, so
        // only the current mirror applies.
        let (value, _) = planned_environment(
            value.as_deref(),
            Some(&launcher),
            &["https://b.example.com".to_string()],
        );
        assert_eq!(value.as_deref(), Some("https://b.example.com"));
        // Removing every hub clears the variable instead of leaving B behind.
        let (value, _) = planned_environment(value.as_deref(), Some(""), &[]);
        assert_eq!(value, None);
    }

    #[test]
    fn explicit_launcher_configuration_survives_relaunches() {
        let (value, launcher) = planned_environment(
            Some("hub.example.com"),
            None,
            &["https://a.example.com".to_string()],
        );
        assert_eq!(launcher, "hub.example.com");
        assert_eq!(
            value.as_deref(),
            Some("https://a.example.com;https://hub.example.com")
        );
        // A later relaunch with an emptied mirror keeps only the launcher's origin.
        let (value, _) = planned_environment(value.as_deref(), Some(&launcher), &[]);
        assert_eq!(value.as_deref(), Some("https://hub.example.com"));
    }
}
