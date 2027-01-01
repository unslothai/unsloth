use crate::preflight;
use serde::Serialize;
use std::collections::HashMap;

const DESKTOP_RELEASE_PAGE_BASE_URL: &str = "https://github.com/unslothai/unsloth/releases/tag/";
const DESKTOP_RELEASE_TAG_PREFIX: &str = "v";
const DESKTOP_UPDATER_MANIFEST_URL: &str =
    "https://github.com/unslothai/unsloth/releases/latest/download/latest.json";
// The GitHub org is moving from unslothai to unsloth; a manifest may pin its assets to either.
const DESKTOP_RELEASE_REPOS: [&str; 2] = ["unslothai/unsloth", "unsloth/unsloth"];

#[allow(dead_code)]
#[derive(Debug, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum DesktopUpdateMode {
    InApp,
    ManualLinuxPackage,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct DesktopUpdatePolicy {
    mode: DesktopUpdateMode,
    release_page_base_url: &'static str,
    release_tag_prefix: &'static str,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct ManualUpdateInfo {
    version: String,
    current_version: String,
    pypi_version: Option<String>,
    body: Option<String>,
    date: Option<String>,
}

#[derive(Debug, serde::Deserialize)]
struct ChannelMetadata {
    version: String,
    // Aliases keep older latest.json metadata working.
    pypi_version: Option<String>,
    #[serde(alias = "body")]
    notes: Option<String>,
    #[serde(alias = "date")]
    pub_date: Option<String>,
    platforms: HashMap<String, ChannelPlatform>,
}

#[derive(Debug, serde::Deserialize)]
struct ChannelPlatform {
    url: String,
    signature: String,
}

#[tauri::command]
pub(crate) fn desktop_update_policy() -> DesktopUpdatePolicy {
    DesktopUpdatePolicy {
        mode: desktop_update_mode(),
        release_page_base_url: DESKTOP_RELEASE_PAGE_BASE_URL,
        release_tag_prefix: DESKTOP_RELEASE_TAG_PREFIX,
    }
}

#[tauri::command]
pub(crate) async fn check_desktop_manual_update() -> Result<Option<ManualUpdateInfo>, String> {
    if !matches!(desktop_update_mode(), DesktopUpdateMode::ManualLinuxPackage) {
        return Ok(None);
    }

    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(10))
        .build()
        .map_err(|e| e.to_string())?;
    let response = client
        .get(DESKTOP_UPDATER_MANIFEST_URL)
        .send()
        .await
        .map_err(|error| {
            log::warn!("Manual update metadata check failed: {}", error);
            format!("Could not check for desktop updates: {error}")
        })?;
    if !response.status().is_success() {
        let status = response.status();
        log::warn!("Manual update metadata check returned HTTP {}", status);
        return Err(format!(
            "Could not check for desktop updates: server returned HTTP {status}"
        ));
    }

    let metadata = response
        .json::<ChannelMetadata>()
        .await
        .map_err(|e| format!("Invalid desktop updater metadata: {e}"))?;
    let current_version = env!("CARGO_PKG_VERSION");
    let Some(latest_version) = normalize_version(&metadata.version) else {
        return Err(format!(
            "Desktop updater metadata has invalid version: {}",
            metadata.version
        ));
    };
    validate_channel_metadata(&metadata, &latest_version)?;

    if compare_versions(&latest_version, current_version) <= 0 {
        return Ok(None);
    }

    Ok(Some(ManualUpdateInfo {
        version: latest_version,
        current_version: current_version.to_string(),
        pypi_version: metadata.pypi_version,
        body: metadata.notes,
        date: metadata.pub_date,
    }))
}

fn validate_channel_metadata(
    metadata: &ChannelMetadata,
    normalized_version: &str,
) -> Result<(), String> {
    if metadata.platforms.is_empty() {
        return Err("Desktop updater metadata has no platforms".to_string());
    }

    let trusted_prefixes = DESKTOP_RELEASE_REPOS
        .map(|repo| format!("https://github.com/{repo}/releases/download/v{normalized_version}/"));
    for (platform, entry) in &metadata.platforms {
        if entry.url.trim().is_empty() {
            return Err(format!(
                "Desktop updater metadata missing URL for {platform}"
            ));
        }
        if entry.signature.trim().is_empty() {
            return Err(format!(
                "Desktop updater metadata missing signature for {platform}"
            ));
        }
        if entry.url.contains("/releases/latest/")
            || entry.url.contains("/releases/download/desktop-latest/")
            || !trusted_prefixes
                .iter()
                .any(|prefix| entry.url.starts_with(prefix))
        {
            return Err(format!(
                "Desktop updater metadata has untrusted URL for {platform}: {}",
                entry.url
            ));
        }
    }
    Ok(())
}

fn desktop_update_mode() -> DesktopUpdateMode {
    #[cfg(target_os = "linux")]
    {
        if std::env::var_os("APPIMAGE").is_some() || crate::debian_update::is_supported_install() {
            DesktopUpdateMode::InApp
        } else {
            DesktopUpdateMode::ManualLinuxPackage
        }
    }

    #[cfg(not(target_os = "linux"))]
    {
        DesktopUpdateMode::InApp
    }
}

fn normalize_version(version: &str) -> Option<String> {
    let trimmed = version.trim();
    let without_v = trimmed.strip_prefix('v').unwrap_or(trimmed);
    if preflight::parse_version(without_v).is_some() {
        Some(without_v.to_string())
    } else {
        None
    }
}

fn compare_versions(left: &str, right: &str) -> i8 {
    let Some(left) = preflight::parse_version(left) else {
        return 0;
    };
    let Some(right) = preflight::parse_version(right) else {
        return 0;
    };
    match preflight::compare_versions(&left, &right) {
        std::cmp::Ordering::Greater => 1,
        std::cmp::Ordering::Equal => 0,
        std::cmp::Ordering::Less => -1,
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn compare_versions_orders_supported_suffixes() {
        assert!(super::compare_versions("2026.5.3", "2026.5.3-rc1") > 0);
        assert!(super::compare_versions("2026.5.3", "2026.5.3rc1") > 0);
        assert!(super::compare_versions("2026.5.3", "2026.5.3.dev1") > 0);
        assert!(super::compare_versions("2026.5.3.post1", "2026.5.3") > 0);
        assert!(super::compare_versions("2026.5.3.post1", "2026.5.3+build1") > 0);
        assert!(super::compare_versions("2026.5.3+build1", "2026.5.3-beta.1") > 0);
        assert!(super::compare_versions("2026.5.3-rc10", "2026.5.3-rc2") > 0);
        assert!(super::compare_versions("2026.5.3-rc10", "2026.5.3rc2") > 0);
        assert!(super::compare_versions("2026.5.3rc2", "2026.5.3-rc10") < 0);
        assert!(super::compare_versions("2026.5.3-beta10", "2026.5.3-beta2") > 0);
        assert!(super::compare_versions("2026.5.3rc2", "2026.5.3rc1") > 0);
        assert!(super::compare_versions("2026.5.3b1", "2026.5.3a1") > 0);
    }

    #[test]
    fn normalize_version_accepts_backend_suffix_formats() {
        for version in [
            "v2026.5.4.post1",
            "2026.5.4post1",
            "2026.5.4.dev1",
            "2026.5.4dev1",
            "2026.5.4.rc1",
            "2026.5.4rc1",
            "2026.5.4a1",
            "2026.5.4b1",
            "2026.5.4-rc1",
            "2026.5.4+build1",
        ] {
            assert!(super::normalize_version(version).is_some(), "{version}");
        }
    }

    #[test]
    fn normalize_version_rejects_invalid_suffixes() {
        for version in [
            "2026.5.4garbage",
            "2026.5.4-",
            "2026.5.4+",
            "2026.5.4-rc..1",
            "2026.5.4.devx",
        ] {
            assert!(super::normalize_version(version).is_none(), "{version}");
        }
    }

    fn metadata_with_url(url: &str) -> super::ChannelMetadata {
        let mut platforms = std::collections::HashMap::new();
        platforms.insert(
            "linux-x86_64".to_string(),
            super::ChannelPlatform {
                url: url.to_string(),
                signature: "signed".to_string(),
            },
        );
        super::ChannelMetadata {
            version: "0.1.528-beta".to_string(),
            pypi_version: None,
            notes: None,
            pub_date: None,
            platforms,
        }
    }

    #[test]
    fn updater_policy_uses_normal_release_discovery_and_links() {
        assert_eq!(
            super::DESKTOP_UPDATER_MANIFEST_URL,
            "https://github.com/unslothai/unsloth/releases/latest/download/latest.json"
        );
        assert_eq!(super::DESKTOP_RELEASE_TAG_PREFIX, "v");
        let metadata = metadata_with_url(
            "https://github.com/unslothai/unsloth/releases/download/v0.1.528-beta/app.AppImage",
        );
        assert!(super::validate_channel_metadata(&metadata, "0.1.528-beta").is_ok());
    }

    #[test]
    fn updater_policy_accepts_assets_pinned_to_the_renamed_org() {
        let metadata = metadata_with_url(
            "https://github.com/unsloth/unsloth/releases/download/v0.1.528-beta/app.AppImage",
        );
        assert!(super::validate_channel_metadata(&metadata, "0.1.528-beta").is_ok());
    }

    #[test]
    fn updater_policy_rejects_moving_legacy_mismatched_and_foreign_asset_urls() {
        for url in [
            "https://github.com/unsloth/unsloth/releases/latest/download/app.AppImage",
            "https://github.com/unsloth/unsloth/releases/download/v0.1.529-beta/app.AppImage",
            "https://github.com/unsloth/unsloth-zoo/releases/download/v0.1.528-beta/app.AppImage",
            "https://github.com/unsloth/unslothx/releases/download/v0.1.528-beta/app.AppImage",
            "https://github.com/unslothai/unsloth/releases/latest/download/app.AppImage",
            "https://github.com/unslothai/unsloth/releases/download/desktop-latest/app.AppImage",
            "https://github.com/unslothai/unsloth/releases/download/desktop-v0.1.528-beta/app.AppImage",
            "https://github.com/unslothai/unsloth/releases/download/v0.1.529-beta/app.AppImage",
            "https://github.com/example/unsloth/releases/download/v0.1.528-beta/app.AppImage",
        ] {
            let metadata = metadata_with_url(url);
            assert!(
                super::validate_channel_metadata(&metadata, "0.1.528-beta").is_err(),
                "accepted untrusted URL: {url}"
            );
        }
    }

}
