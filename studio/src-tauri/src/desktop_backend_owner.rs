use log::warn;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

#[cfg(test)]
static TEST_EXPECTED_STUDIO_ROOT_ID: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);
#[cfg(test)]
static TEST_METADATA: std::sync::Mutex<Option<DesktopBackendMetadata>> =
    std::sync::Mutex::new(None);

pub(crate) const OWNER_TOKEN_ENV: &str = "UNSLOTH_STUDIO_DESKTOP_OWNER_TOKEN";
pub(crate) const OWNER_KIND_ENV: &str = "UNSLOTH_STUDIO_DESKTOP_OWNER_KIND";
// Lets the backend watch the exact owner; getppid is racy under a subreaper.
pub(crate) const OWNER_PID_ENV: &str = "UNSLOTH_STUDIO_DESKTOP_OWNER_PID";
pub(crate) const OWNER_KIND_TAURI: &str = "tauri";

const METADATA_SCHEMA_VERSION: u8 = 1;
const STUDIO_INSTALL_ID_HEX_LEN: usize = 64;
const STUDIO_INSTALL_ID_BYTES: usize = STUDIO_INSTALL_ID_HEX_LEN / 2;
const STUDIO_INSTALL_ID_LOCK_FILE: &str = ".studio_install_id.lock";
const OWNER_TOKEN_BYTES: usize = 32;
const LOCAL_HTTP_TIMEOUT: Duration = Duration::from_secs(2);

#[derive(Clone, Debug)]
pub(crate) struct PendingBackendOwner {
    pub token: String,
    pub studio_root_id: String,
}

#[derive(Clone, Debug)]
pub(crate) struct BackendOwnerState {
    path: PathBuf,
    metadata: DesktopBackendMetadata,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
struct DesktopBackendMetadata {
    schema_version: u8,
    kind: String,
    token: String,
    token_sha256: String,
    app_pid: u32,
    backend_pid: u32,
    generation: u64,
    requested_port: u16,
    port: Option<u16>,
    studio_root_id: String,
    started_at_ms: u64,
    updated_at_ms: u64,
    // The endpoints the backend was launched with, for an adopter's CSP. Absent in older files.
    #[serde(default)]
    hf_endpoint: Option<String>,
    #[serde(default)]
    hf_datasets_server: Option<String>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum HealthOwnerMatch {
    None,
    CurrentApp,
    PreviousApp,
    OtherDesktopOwner,
}

#[allow(dead_code)]
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) enum OwnedBackendReadiness {
    Ready,
    Stale { reason: String },
}

#[allow(dead_code)]
#[derive(Clone, Debug)]
pub(crate) struct VerifiedOwnedBackend {
    pub owner: BackendOwnerState,
    pub port: u16,
    pub backend_pid: u32,
    pub generation: u64,
    pub readiness: OwnedBackendReadiness,
}

#[allow(dead_code)]
#[derive(Clone, Debug)]
pub(crate) enum OwnedBackendProbe {
    NoMetadata,
    RemovedMalformed,
    NotVerified { reason: String },
    Unmanageable { port: u16, reason: String },
    Verified(VerifiedOwnedBackend),
}

/// Unlike silence, a full answer naming another owner proves the adopted backend is gone.
pub(crate) const OWNED_BACKEND_OWNER_MISMATCH: &str = "owned_backend_owner_mismatch";

pub(crate) fn probe_saw_a_different_owner(probe: &OwnedBackendProbe) -> bool {
    matches!(
        probe,
        OwnedBackendProbe::NotVerified { reason } if reason == OWNED_BACKEND_OWNER_MISMATCH
    )
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum PreviousAppPidStatus {
    Dead,
    AliveOrCurrent,
    Uncertain,
}

#[derive(Clone, Debug, Deserialize)]
struct HealthDesktopOwner {
    kind: Option<String>,
    token_sha256: Option<String>,
}

#[derive(Debug, Deserialize)]
struct HealthResponse {
    version: Option<String>,
    native_path_leases_supported: Option<bool>,
}

#[derive(Debug)]
struct SimpleHttpResponse {
    status: u16,
    body: Vec<u8>,
}

#[derive(Serialize)]
struct DesktopLoginPayload<'a> {
    secret: &'a str,
}

#[derive(Clone, Debug, Deserialize)]
pub(crate) struct DesktopLiveness {
    status: Option<String>,
    service: Option<String>,
    desktop_protocol_version: Option<u16>,
    desktop_manageability_version: Option<u16>,
    supports_desktop_auth: Option<bool>,
    supports_desktop_backend_ownership: Option<bool>,
    studio_root_id: Option<String>,
    desktop_owner: Option<HealthDesktopOwner>,
}

#[derive(Deserialize)]
struct TokenResponse {
    access_token: String,
}

/// Multi-account answer: the secret proved ownership, but no token is issued until sign-in.
#[derive(Deserialize)]
struct MultiLoginRequired {
    login_required: bool,
    login_mode: String,
}

enum ProbeCredential {
    Bearer(String),
    DesktopSecret(String),
}

fn probe_credential(body: &[u8], secret: &str) -> Result<ProbeCredential, String> {
    if let Ok(tokens) = serde_json::from_slice::<TokenResponse>(body) {
        return Ok(ProbeCredential::Bearer(tokens.access_token));
    }
    match serde_json::from_slice::<MultiLoginRequired>(body) {
        Ok(multi) if multi.login_required && multi.login_mode == "multi" => {
            Ok(ProbeCredential::DesktopSecret(secret.to_string()))
        }
        _ => Err("desktop_auth_token_response_invalid".to_string()),
    }
}

pub(crate) fn desktop_candidate_ports() -> std::vec::IntoIter<u16> {
    let configured = crate::desktop_port::configured_or_saved(
        std::env::var_os(crate::desktop_port::PORT_ENV).as_deref(),
    )
    .ok()
    .flatten();
    crate::desktop_port::discovery_ports(configured).into_iter()
}

pub(crate) fn is_valid_studio_root_id(value: &str) -> bool {
    value.len() == STUDIO_INSTALL_ID_HEX_LEN
        && value
            .bytes()
            .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

pub(crate) fn parse_studio_root_id(value: &str) -> Option<String> {
    let value = value.trim();
    is_valid_studio_root_id(value).then(|| value.to_string())
}

pub(crate) fn managed_studio_root_id_path(home: &Path) -> PathBuf {
    crate::studio_home::studio_root_for_home(home)
        .join("share")
        .join("studio_install_id")
}

fn managed_run_dir(home: &Path) -> PathBuf {
    crate::studio_home::studio_root_for_home(home).join("run")
}

fn metadata_path_for_home(home: &Path) -> PathBuf {
    managed_run_dir(home).join("desktop_backend.json")
}

fn auth_secret_path_for_home(home: &Path) -> PathBuf {
    crate::studio_home::studio_root_for_home(home)
        .join("auth")
        .join(".desktop_secret")
}

pub(crate) fn read_expected_studio_root_id() -> Option<String> {
    #[cfg(test)]
    if let Ok(guard) = TEST_EXPECTED_STUDIO_ROOT_ID.lock() {
        if let Some(value) = guard.clone() {
            return Some(value);
        }
    }

    let home = dirs::home_dir()?;
    let raw = std::fs::read_to_string(managed_studio_root_id_path(&home)).ok()?;
    parse_studio_root_id(&raw)
}

/// Creates the id when absent: desktop installs skip the installer step that normally does.
pub(crate) fn ensure_managed_studio_root_id() -> Result<String, String> {
    #[cfg(test)]
    if let Ok(guard) = TEST_EXPECTED_STUDIO_ROOT_ID.lock() {
        if let Some(value) = guard.clone() {
            return Ok(value);
        }
    }

    let path = managed_studio_root_id_path(&home_dir_or_error()?);
    ensure_studio_root_id_at(&path, true)?.ok_or_else(|| {
        format!(
            "could not create the desktop ownership id at {}",
            path.display()
        )
    })
}

pub(crate) fn ensure_installed_studio_root_id() -> Result<Option<String>, String> {
    let path = managed_studio_root_id_path(&home_dir_or_error()?);
    ensure_studio_root_id_at(&path, crate::process::find_unsloth_binary().is_some())
}

fn home_dir_or_error() -> Result<PathBuf, String> {
    dirs::home_dir().ok_or_else(|| "could not resolve the home directory".to_string())
}

fn ensure_studio_root_id_at(
    path: &Path,
    create_when_missing: bool,
) -> Result<Option<String>, String> {
    ensure_studio_root_id_at_with_blank_observer(path, create_when_missing, || {})
}

fn ensure_studio_root_id_at_with_blank_observer(
    path: &Path,
    create_when_missing: bool,
    after_blank_observed: impl FnOnce(),
) -> Result<Option<String>, String> {
    let parent = path
        .parent()
        .ok_or_else(|| format!("desktop ownership id path {} has no parent", path.display()))?;

    // Do not create the share directory before Unsloth is installed.
    if !create_when_missing && !path.exists() {
        return Ok(None);
    }

    // No lock for an existing id: locking would let a read-only share/ block startup.
    if let Some(existing) = read_studio_root_id_file(path)? {
        set_private_dir_permissions(parent);
        return Ok(Some(existing));
    }

    std::fs::create_dir_all(parent)
        .map_err(|error| format!("could not create {}: {}", parent.display(), error))?;
    set_private_dir_permissions(parent);
    let _lock = lock_studio_root_id(parent)?;

    // Re-read under the lock; a concurrent caller may have won.
    if let Some(existing) = read_studio_root_id_file(path)? {
        return Ok(Some(existing));
    }
    if !create_when_missing {
        return Ok(None);
    }
    if matches!(std::fs::read_to_string(path), Ok(raw) if is_blank_studio_root_id(&raw)) {
        after_blank_observed();
        match std::fs::remove_file(path) {
            Ok(()) => {}
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => {
                return Err(format!(
                    "could not replace the blank desktop ownership id at {}: {}",
                    path.display(),
                    error
                ))
            }
        }
    }
    if let Some(created) = create_studio_root_id_file(path)? {
        return Ok(Some(created));
    }
    match read_studio_root_id_file(path)? {
        Some(winner) => Ok(Some(winner)),
        None => Err(format!(
            "could not create the desktop ownership id at {}; delete that file and reopen Unsloth",
            path.display()
        )),
    }
}

fn lock_studio_root_id(parent: &Path) -> Result<std::fs::File, String> {
    let lock_path = parent.join(STUDIO_INSTALL_ID_LOCK_FILE);
    let mut options = std::fs::OpenOptions::new();
    options.create(true).read(true).write(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let file = options
        .open(&lock_path)
        .map_err(|error| format!("could not open {}: {}", lock_path.display(), error))?;
    file.lock()
        .map_err(|error| format!("could not lock {}: {}", lock_path.display(), error))?;
    set_private_file_permissions(&lock_path);
    Ok(file)
}

// Match installer behavior: blank IDs are interrupted writes.
fn is_blank_studio_root_id(raw: &str) -> bool {
    raw.trim().is_empty()
}

// Windows may deny opening the file while publish hard-links and unlinks it, so retry.
const STUDIO_ROOT_ID_READ_ATTEMPTS: usize = 5;
const STUDIO_ROOT_ID_READ_BACKOFF: Duration = Duration::from_millis(20);

fn read_studio_root_id_to_string(path: &Path) -> std::io::Result<String> {
    read_studio_root_id_to_string_with(path, |path| std::fs::read_to_string(path))
}

fn read_studio_root_id_to_string_with(
    path: &Path,
    mut read: impl FnMut(&Path) -> std::io::Result<String>,
) -> std::io::Result<String> {
    let mut attempt = 0;
    loop {
        match read(path) {
            Ok(raw) => return Ok(raw),
            // Absent is an answer, not a transient state.
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Err(error),
            Err(error) if is_transient_read_denial(&error) => {
                attempt += 1;
                if attempt >= STUDIO_ROOT_ID_READ_ATTEMPTS {
                    return Err(error);
                }
                std::thread::sleep(STUDIO_ROOT_ID_READ_BACKOFF);
            }
            Err(error) => return Err(error),
        }
    }
}

fn is_transient_read_denial(error: &std::io::Error) -> bool {
    matches!(error.kind(), std::io::ErrorKind::PermissionDenied)
}

fn read_studio_root_id_file(path: &Path) -> Result<Option<String>, String> {
    let raw = match read_studio_root_id_to_string(path) {
        Ok(raw) => raw,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => {
            return Err(format!(
                "could not read the desktop ownership id at {}: {}",
                path.display(),
                error
            ))
        }
    };
    if is_blank_studio_root_id(&raw) {
        return Ok(None);
    }
    // Never rewrite a malformed id: a running backend may still report it.
    parse_studio_root_id(&raw).map(Some).ok_or_else(|| {
        format!(
            "the desktop ownership id at {} is not 64 lowercase hex characters; delete that file and reopen Unsloth",
            path.display()
        )
    })
}

/// Returns the created id, or `None` when another process won the race.
fn create_studio_root_id_file(path: &Path) -> Result<Option<String>, String> {
    let parent = path
        .parent()
        .ok_or_else(|| format!("desktop ownership id path {} has no parent", path.display()))?;
    let id = hex_bytes(&rand::random::<[u8; STUDIO_INSTALL_ID_BYTES]>());
    let tmp = parent.join(format!(".studio_install_id.{}.tmp", &id[..16]));
    let claimed = claim_private_file(&tmp, path, id.as_bytes());
    let _ = std::fs::remove_file(&tmp);
    claimed.map(|claimed| claimed.then_some(id))
}

/// Atomically publishes a flushed temp file without replacing an existing ID.
fn claim_private_file(tmp: &Path, path: &Path, body: &[u8]) -> Result<bool, String> {
    claim_private_file_with_link(tmp, path, body, |prepared, destination| {
        std::fs::hard_link(prepared, destination)
    })
}

fn claim_private_file_with_link(
    tmp: &Path,
    path: &Path,
    body: &[u8],
    hard_link: impl FnOnce(&Path, &Path) -> std::io::Result<()>,
) -> Result<bool, String> {
    let _ = std::fs::remove_file(tmp);
    write_private_file(tmp, body)?;
    match hard_link(tmp, path) {
        Ok(()) => {
            set_private_file_permissions(path);
            Ok(true)
        }
        Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => Ok(false),
        // The install lock makes rename a safe no-clobber fallback.
        Err(_) => publish_private_file_by_rename(tmp, path),
    }
}

fn publish_private_file_by_rename(tmp: &Path, path: &Path) -> Result<bool, String> {
    if path.exists() {
        return Ok(false);
    }
    std::fs::rename(tmp, path)
        .map_err(|error| format!("could not publish {}: {}", path.display(), error))?;
    set_private_file_permissions(path);
    Ok(true)
}

fn metadata_path() -> Option<PathBuf> {
    dirs::home_dir().map(|home| metadata_path_for_home(&home))
}

fn non_empty_env(key: &str) -> Option<String> {
    std::env::var(key)
        .ok()
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty())
}

/// Endpoints recorded by whoever started the running backend, for this process's CSP. Best effort.
pub(crate) fn recorded_hf_endpoints() -> Vec<String> {
    let Some(path) = metadata_path() else {
        return Vec::new();
    };
    let Ok(Some(metadata)) = read_metadata(&path) else {
        return Vec::new();
    };
    [metadata.hf_endpoint, metadata.hf_datasets_server]
        .into_iter()
        .flatten()
        .collect()
}

pub(crate) fn token_sha256(token: &str) -> String {
    hex_bytes(&Sha256::digest(token.as_bytes()))
}

fn random_owner_token() -> String {
    hex_bytes(&rand::random::<[u8; OWNER_TOKEN_BYTES]>())
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_else(|_| Duration::from_secs(0))
        .as_millis() as u64
}

fn hex_bytes(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &byte in bytes {
        out.push(HEX[(byte >> 4) as usize] as char);
        out.push(HEX[(byte & 0x0f) as usize] as char);
    }
    out
}

pub(crate) fn new_pending_owner() -> Result<PendingBackendOwner, String> {
    Ok(PendingBackendOwner {
        token: random_owner_token(),
        studio_root_id: ensure_managed_studio_root_id()?,
    })
}

pub(crate) fn apply_owner_env(cmd: &mut std::process::Command, pending: &PendingBackendOwner) {
    cmd.env(OWNER_TOKEN_ENV, pending.token.as_str());
    cmd.env(OWNER_KIND_ENV, OWNER_KIND_TAURI);
    cmd.env(OWNER_PID_ENV, std::process::id().to_string());
}

pub(crate) fn activate_owner(
    pending: PendingBackendOwner,
    requested_port: u16,
    generation: u64,
    backend_pid: u32,
) -> Result<BackendOwnerState, String> {
    let path = metadata_path().ok_or_else(|| "could not resolve the home directory".to_string())?;
    let now = now_ms();
    let metadata = DesktopBackendMetadata {
        schema_version: METADATA_SCHEMA_VERSION,
        kind: OWNER_KIND_TAURI.to_string(),
        token_sha256: token_sha256(&pending.token),
        token: pending.token,
        app_pid: std::process::id(),
        backend_pid,
        generation,
        requested_port,
        port: None,
        studio_root_id: pending.studio_root_id,
        started_at_ms: now,
        updated_at_ms: now,
        hf_endpoint: non_empty_env("HF_ENDPOINT"),
        hf_datasets_server: non_empty_env("HF_DATASETS_SERVER"),
    };
    let state = BackendOwnerState { path, metadata };
    state.write().map_err(|error| {
        format!(
            "could not write the desktop backend ownership metadata at {}: {}",
            state.path.display(),
            error
        )
    })?;
    Ok(state)
}

#[allow(dead_code)]
impl BackendOwnerState {
    fn from_metadata(path: PathBuf, metadata: DesktopBackendMetadata) -> Self {
        Self { path, metadata }
    }

    fn write(&self) -> Result<(), String> {
        write_metadata(&self.path, &self.metadata)
    }

    pub(crate) fn update_port(&mut self, port: u16) -> Result<(), String> {
        self.metadata.port = Some(port);
        self.metadata.updated_at_ms = now_ms();
        self.write()
    }

    pub(crate) fn remove(self) {
        remove_metadata_file(&self.path);
    }

    pub(crate) fn port(&self) -> Option<u16> {
        self.metadata.port
    }

    pub(crate) fn backend_pid(&self) -> u32 {
        self.metadata.backend_pid
    }

    pub(crate) fn generation(&self) -> u64 {
        self.metadata.generation
    }

    pub(crate) fn requested_port(&self) -> u16 {
        self.metadata.requested_port
    }

    pub(crate) fn token_sha256(&self) -> &str {
        &self.metadata.token_sha256
    }

    pub(crate) fn studio_root_id(&self) -> &str {
        &self.metadata.studio_root_id
    }

    pub(crate) fn verifies_exact_port_blocking(&self, port: u16) -> bool {
        match fetch_liveness_blocking(port) {
            Ok(Some(liveness)) => {
                liveness_verifies_metadata(&liveness, &self.metadata)
                    && lifecycle_control_block_reason(&liveness).is_none()
            }
            _ => false,
        }
    }
}

fn write_metadata(path: &Path, metadata: &DesktopBackendMetadata) -> Result<(), String> {
    let parent = path
        .parent()
        .ok_or_else(|| "desktop owner metadata path has no parent".to_string())?;
    std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    set_private_dir_permissions(parent);

    let tmp = parent.join(format!(".desktop_backend.{}.tmp", std::process::id()));
    let body = serde_json::to_vec_pretty(metadata).map_err(|e| e.to_string())?;
    write_private_file(&tmp, &body)?;
    std::fs::rename(&tmp, path).map_err(|e| e.to_string())?;
    set_private_file_permissions(path);
    Ok(())
}

fn write_private_file(path: &Path, body: &[u8]) -> Result<(), String> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        let mut file = std::fs::OpenOptions::new()
            .create(true)
            .truncate(true)
            .write(true)
            .mode(0o600)
            .open(path)
            .map_err(|e| e.to_string())?;
        file.write_all(body).map_err(|e| e.to_string())?;
        file.sync_all().map_err(|e| e.to_string())?;
        Ok(())
    }

    // Flush so a crash after publishing cannot leave a zero-length id. ACL comes from the profile.
    #[cfg(not(unix))]
    {
        let mut file = std::fs::File::create(path).map_err(|e| e.to_string())?;
        file.write_all(body).map_err(|e| e.to_string())?;
        file.sync_all().map_err(|e| e.to_string())?;
        Ok(())
    }
}

fn set_private_dir_permissions(path: &Path) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o700));
    }
}

fn set_private_file_permissions(path: &Path) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600));
    }
}

fn remove_metadata_file(path: &Path) {
    if let Err(error) = std::fs::remove_file(path) {
        if error.kind() != std::io::ErrorKind::NotFound {
            warn!(
                "Could not remove desktop backend owner metadata at {}: {}",
                path.display(),
                error
            );
        }
    }
}

fn read_metadata(path: &Path) -> Result<Option<DesktopBackendMetadata>, String> {
    let raw = match std::fs::read(path) {
        Ok(raw) => raw,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error.to_string()),
    };
    serde_json::from_slice::<DesktopBackendMetadata>(&raw)
        .map(Some)
        .map_err(|e| e.to_string())
}

/// A backend still starting would hold the launch gate against the relaunched app.
#[cfg(target_os = "linux")]
pub(crate) fn stop_backend_of_dead_app(app_pid: u32) {
    if let Some(path) = metadata_path() {
        stop_backend_of_dead_app_at(&path, app_pid);
    }
}

#[cfg(target_os = "linux")]
fn stop_backend_of_dead_app_at(path: &Path, app_pid: u32) {
    let Ok(Some(metadata)) = read_metadata(path) else {
        return;
    };
    if metadata.app_pid != app_pid || !metadata_is_well_formed(&metadata) {
        return;
    }
    // SAFETY: plain kill(2) on the process group that app started its backend in.
    unsafe { libc::kill(-(metadata.backend_pid as libc::pid_t), libc::SIGTERM) };
    remove_metadata_file(path);
}

fn metadata_is_well_formed(metadata: &DesktopBackendMetadata) -> bool {
    metadata.schema_version == METADATA_SCHEMA_VERSION
        && metadata.kind == OWNER_KIND_TAURI
        && is_valid_studio_root_id(&metadata.studio_root_id)
        && metadata.token_sha256 == token_sha256(&metadata.token)
        && metadata.backend_pid > 0
}

fn owner_matches_metadata(
    metadata: &DesktopBackendMetadata,
    studio_root_id: Option<&str>,
    owner_kind: Option<&str>,
    token_sha256_value: Option<&str>,
) -> bool {
    studio_root_id == Some(metadata.studio_root_id.as_str())
        && owner_kind == Some(OWNER_KIND_TAURI)
        && token_sha256_value == Some(metadata.token_sha256.as_str())
}

fn classify_health_desktop_owner_for_metadata(
    metadata: Option<&DesktopBackendMetadata>,
    expected_studio_root_id: Option<&str>,
    studio_root_id: Option<&str>,
    owner_kind: Option<&str>,
    token_sha256_value: Option<&str>,
) -> HealthOwnerMatch {
    if owner_kind.is_none() && token_sha256_value.is_none() {
        return HealthOwnerMatch::None;
    }

    let Some(metadata) = metadata else {
        return HealthOwnerMatch::OtherDesktopOwner;
    };

    if metadata_is_well_formed(metadata)
        && expected_studio_root_id == Some(metadata.studio_root_id.as_str())
        && owner_matches_metadata(metadata, studio_root_id, owner_kind, token_sha256_value)
    {
        if metadata.app_pid == std::process::id() {
            HealthOwnerMatch::CurrentApp
        } else {
            HealthOwnerMatch::PreviousApp
        }
    } else {
        HealthOwnerMatch::OtherDesktopOwner
    }
}

pub(crate) fn classify_health_desktop_owner(
    studio_root_id: Option<&str>,
    owner_kind: Option<&str>,
    token_sha256_value: Option<&str>,
) -> HealthOwnerMatch {
    let metadata = current_owner_metadata();
    let expected = read_expected_studio_root_id();
    classify_health_desktop_owner_for_metadata(
        metadata.as_ref(),
        expected.as_deref(),
        studio_root_id,
        owner_kind,
        token_sha256_value,
    )
}

fn current_owner_metadata() -> Option<DesktopBackendMetadata> {
    #[cfg(test)]
    if let Ok(guard) = TEST_METADATA.lock() {
        if let Some(metadata) = guard.clone() {
            return Some(metadata);
        }
    }

    let path = metadata_path()?;
    read_metadata(&path).ok().flatten()
}

#[cfg(test)]
pub(crate) fn install_test_owner(root_id: &str, token: &str) {
    let metadata = DesktopBackendMetadata {
        schema_version: METADATA_SCHEMA_VERSION,
        kind: OWNER_KIND_TAURI.to_string(),
        token: token.to_string(),
        token_sha256: token_sha256(token),
        app_pid: std::process::id(),
        backend_pid: 2,
        generation: 3,
        requested_port: 8888,
        port: Some(8888),
        studio_root_id: root_id.to_string(),
        started_at_ms: 1,
        updated_at_ms: 1,
        hf_endpoint: None,
        hf_datasets_server: None,
    };
    *TEST_EXPECTED_STUDIO_ROOT_ID.lock().unwrap() = Some(root_id.to_string());
    *TEST_METADATA.lock().unwrap() = Some(metadata);
}

#[cfg(test)]
pub(crate) fn test_owner_state(root_id: &str, token: &str, port: u16) -> BackendOwnerState {
    let metadata = DesktopBackendMetadata {
        schema_version: METADATA_SCHEMA_VERSION,
        kind: OWNER_KIND_TAURI.to_string(),
        token: token.to_string(),
        token_sha256: token_sha256(token),
        app_pid: std::process::id(),
        backend_pid: 2,
        generation: 3,
        requested_port: port,
        port: Some(port),
        studio_root_id: root_id.to_string(),
        started_at_ms: 1,
        updated_at_ms: 1,
        hf_endpoint: None,
        hf_datasets_server: None,
    };
    BackendOwnerState {
        path: std::env::temp_dir().join(format!(
            "unsloth-test-owner-state-{}-{}.json",
            std::process::id(),
            now_ms()
        )),
        metadata,
    }
}

fn liveness_verifies_metadata(
    liveness: &DesktopLiveness,
    metadata: &DesktopBackendMetadata,
) -> bool {
    let alive = matches!(liveness.status.as_deref(), Some("alive") | Some("healthy"))
        && liveness.service.as_deref() == Some("Unsloth UI Backend");
    let Some(owner) = liveness.desktop_owner.as_ref() else {
        return false;
    };
    alive
        && owner_matches_metadata(
            metadata,
            liveness.studio_root_id.as_deref(),
            owner.kind.as_deref(),
            owner.token_sha256.as_deref(),
        )
}

fn lifecycle_control_block_reason(liveness: &DesktopLiveness) -> Option<String> {
    if liveness.desktop_protocol_version != Some(crate::preflight::DESKTOP_PROTOCOL_VERSION) {
        return Some("desktop_protocol_incompatible".to_string());
    }
    if liveness.supports_desktop_auth != Some(true) {
        return Some("desktop_auth_unsupported".to_string());
    }
    if liveness.desktop_manageability_version.unwrap_or(0)
        < crate::preflight::DESKTOP_BACKEND_MANAGEABILITY_VERSION
    {
        return Some("desktop_manageability_unsupported".to_string());
    }
    if liveness.supports_desktop_backend_ownership != Some(true) {
        return Some("desktop_backend_ownership_unsupported".to_string());
    }
    None
}

fn ready_for_use_status(health: Option<&HealthResponse>) -> OwnedBackendReadiness {
    let version = health
        .and_then(|h| h.version.as_deref())
        .filter(|v| !v.is_empty());
    if let Some(reason) = crate::preflight::backend_version_stale_reason(version) {
        return OwnedBackendReadiness::Stale { reason };
    }
    match health.and_then(|health| health.native_path_leases_supported) {
        Some(true) => OwnedBackendReadiness::Ready,
        _ => OwnedBackendReadiness::Stale {
            reason: "native_path_leases_unsupported".to_string(),
        },
    }
}

async fn health_ready_status(
    port: u16,
    credential: Option<&ProbeCredential>,
) -> Result<OwnedBackendReadiness, String> {
    match fetch_health(port, credential).await {
        Ok(health) => {
            let authenticated_version = health
                .as_ref()
                .and_then(|health| health.version.as_deref())
                .filter(|version| !version.is_empty());
            if credential.is_some() {
                let Some(version) = authenticated_version else {
                    return Err("desktop_auth_health_unverified".to_string());
                };
                if let Some(reason) = crate::preflight::backend_version_stale_reason(Some(version))
                {
                    return if reason == "desktop_backend_version_too_old" {
                        Ok(OwnedBackendReadiness::Stale { reason })
                    } else {
                        Err(reason)
                    };
                }
                return Ok(ready_for_use_status(health.as_ref()));
            }
            Ok(ready_for_use_status(health.as_ref()))
        }
        Err(reason) if credential.is_some() => Err(reason),
        Err(reason) => Ok(OwnedBackendReadiness::Stale { reason }),
    }
}

async fn fetch_liveness(
    port: u16,
    timeout: Duration,
) -> Result<Option<DesktopLiveness>, reqwest::Error> {
    let client = crate::loopback_http::client(timeout)?;
    for path in ["/api/liveness", "/api/health"] {
        let response = client
            .get(format!("http://127.0.0.1:{port}{path}"))
            .send()
            .await?;
        if response.status() == reqwest::StatusCode::NOT_FOUND && path == "/api/liveness" {
            continue;
        }
        if !response.status().is_success() {
            return Ok(None);
        }
        return response.json::<DesktopLiveness>().await.map(Some);
    }
    Ok(None)
}

fn fetch_liveness_blocking(port: u16) -> Result<Option<DesktopLiveness>, String> {
    for path in ["/api/liveness", "/api/health"] {
        let response = http_request_blocking(port, "GET", path, &[], &[])?;
        if response.status == 404 && path == "/api/liveness" {
            continue;
        }
        if !(200..300).contains(&response.status) {
            return Ok(None);
        }
        return serde_json::from_slice::<DesktopLiveness>(&response.body)
            .map(Some)
            .map_err(|e| e.to_string());
    }
    Ok(None)
}
async fn fetch_health(
    port: u16,
    credential: Option<&ProbeCredential>,
) -> Result<Option<HealthResponse>, String> {
    let client = crate::loopback_http::client(LOCAL_HTTP_TIMEOUT).map_err(|e| e.to_string())?;
    let mut request = client.get(format!("http://127.0.0.1:{port}/api/health"));
    match credential {
        Some(ProbeCredential::Bearer(token)) => request = request.bearer_auth(token),
        Some(ProbeCredential::DesktopSecret(secret)) => {
            request = request.header("X-Desktop-Secret", secret)
        }
        None => {}
    }
    let response = request.send().await.map_err(|e| e.to_string())?;
    if credential.is_some()
        && matches!(
            response.status(),
            reqwest::StatusCode::UNAUTHORIZED | reqwest::StatusCode::FORBIDDEN
        )
    {
        return Err("desktop_auth_token_rejected".to_string());
    }
    if !response.status().is_success() {
        return Ok(None);
    }
    response
        .json::<HealthResponse>()
        .await
        .map(Some)
        .map_err(|e| e.to_string())
}

async fn desktop_login_route_compatible(port: u16, timeout: Duration) -> bool {
    let client = match crate::loopback_http::client(timeout) {
        Ok(client) => client,
        Err(_) => return false,
    };
    match client
        .post(format!("http://127.0.0.1:{port}/api/auth/desktop-login"))
        .json(&DesktopLoginPayload {
            secret: "desktop-owner-adoption-invalid-secret",
        })
        .send()
        .await
    {
        Ok(response) => response.status() == reqwest::StatusCode::UNAUTHORIZED,
        Err(_) => false,
    }
}

async fn desktop_secret_login(port: u16, secret: &str) -> Result<ProbeCredential, String> {
    let client = crate::loopback_http::client(LOCAL_HTTP_TIMEOUT).map_err(|e| e.to_string())?;
    let response = client
        .post(format!("http://127.0.0.1:{port}/api/auth/desktop-login"))
        .json(&DesktopLoginPayload { secret })
        .send()
        .await
        .map_err(|_| "desktop_auth_secret_probe_failed".to_string())?;
    if response.status() == reqwest::StatusCode::UNAUTHORIZED {
        Err("desktop_auth_secret_rejected".to_string())
    } else if !response.status().is_success() {
        Err(format!(
            "desktop_auth_secret_probe_http_{}",
            response.status()
        ))
    } else {
        let body = response
            .bytes()
            .await
            .map_err(|_| "desktop_auth_secret_probe_failed".to_string())?;
        probe_credential(&body, secret)
    }
}

async fn authenticated_health_ready_status(
    port: u16,
    secret: &str,
) -> Result<OwnedBackendReadiness, String> {
    let credential = desktop_secret_login(port, secret).await?;
    health_ready_status(port, Some(&credential)).await
}

pub(crate) async fn probe_owned_backend_state(
    owner: BackendOwnerState,
    port: Option<u16>,
    require_desktop_secret: bool,
) -> OwnedBackendProbe {
    probe_owned_backend_state_with_timeout(owner, port, require_desktop_secret, LOCAL_HTTP_TIMEOUT)
        .await
}

pub(crate) async fn probe_owned_backend_state_with_timeout(
    owner: BackendOwnerState,
    port: Option<u16>,
    require_desktop_secret: bool,
    timeout: Duration,
) -> OwnedBackendProbe {
    let ports: Vec<u16> = match port {
        Some(port) => vec![port],
        None => crate::desktop_port::fallback_ports(owner.requested_port()).collect(),
    };
    probe_owned_backend_state_on_ports(owner, ports, require_desktop_secret, timeout).await
}

async fn probe_owned_backend_state_on_ports(
    owner: BackendOwnerState,
    ports: Vec<u16>,
    require_desktop_secret: bool,
    timeout: Duration,
) -> OwnedBackendProbe {
    let mut verified = Vec::new();
    // Set only by a complete parsed answer naming someone else, so silence never reads as a takeover.
    let mut answered_with_a_different_owner = false;
    // Preserve port order and sequential auth; abort unread liveness tasks when the scan ends.
    let mut pending = Vec::with_capacity(ports.len());
    for port in ports {
        let task = tokio::spawn(fetch_liveness(port, timeout));
        pending.push((port, AbortOnDrop(task)));
    }
    for (port, mut answer) in pending {
        let answer = match (&mut answer.0).await {
            Ok(answer) => answer,
            Err(error) => std::panic::resume_unwind(error.into_panic()),
        };
        let liveness = match answer {
            Ok(Some(liveness)) => liveness,
            Ok(None) => continue,
            Err(error) => {
                warn!(
                    "Desktop-owned backend probe skipped port {} after liveness error: {}",
                    port, error
                );
                continue;
            }
        };
        if !liveness_verifies_metadata(&liveness, &owner.metadata) {
            answered_with_a_different_owner = true;
            continue;
        }
        if let Some(reason) = lifecycle_control_block_reason(&liveness) {
            return OwnedBackendProbe::Unmanageable { port, reason };
        }
        if !desktop_login_route_compatible(port, timeout).await {
            return OwnedBackendProbe::Unmanageable {
                port,
                reason: "desktop_login_probe_failed".to_string(),
            };
        }
        let readiness = if require_desktop_secret {
            let secret = match read_desktop_secret() {
                Ok(Some(secret)) => secret,
                Ok(None) => {
                    return OwnedBackendProbe::Unmanageable {
                        port,
                        reason: "desktop_auth_secret_missing".to_string(),
                    }
                }
                Err(reason) => return OwnedBackendProbe::Unmanageable { port, reason },
            };
            match authenticated_health_ready_status(port, &secret).await {
                Ok(readiness) => readiness,
                Err(reason) => return OwnedBackendProbe::Unmanageable { port, reason },
            }
        } else {
            // Spawned backends come from the probed install, so ownership and liveness suffice.
            OwnedBackendReadiness::Ready
        };
        verified.push((port, readiness));
    }

    if verified.len() != 1 {
        return OwnedBackendProbe::NotVerified {
            reason: if !verified.is_empty() {
                "owned_backend_ambiguous".to_string()
            } else if answered_with_a_different_owner {
                OWNED_BACKEND_OWNER_MISMATCH.to_string()
            } else {
                "owned_backend_not_found".to_string()
            },
        };
    }

    let (port, readiness) = verified.remove(0);
    OwnedBackendProbe::Verified(VerifiedOwnedBackend {
        backend_pid: owner.backend_pid(),
        generation: owner.generation(),
        owner,
        port,
        readiness,
    })
}

struct AbortOnDrop<T>(tokio::task::JoinHandle<T>);

impl<T> Drop for AbortOnDrop<T> {
    fn drop(&mut self) {
        self.0.abort();
    }
}

#[allow(dead_code)]
pub(crate) async fn probe_verified_owned_backend() -> Result<OwnedBackendProbe, String> {
    let Some(path) = metadata_path() else {
        return Ok(OwnedBackendProbe::NoMetadata);
    };
    probe_verified_owned_backend_at_path(&path).await
}

async fn probe_verified_owned_backend_at_path(path: &Path) -> Result<OwnedBackendProbe, String> {
    let expected = read_expected_studio_root_id();
    probe_verified_owned_backend_at_path_with_expected(path, expected.as_deref()).await
}

async fn probe_verified_owned_backend_at_path_with_expected(
    path: &Path,
    expected_studio_root_id: Option<&str>,
) -> Result<OwnedBackendProbe, String> {
    verified_owned_backend_metadata_at_path_with_expected(path, expected_studio_root_id)?
        .finish()
        .await
}

pub(crate) enum VerifiedOwnedBackendMetadata {
    Decided(OwnedBackendProbe),
    NeedsProbe {
        owner: BackendOwnerState,
        port: Option<u16>,
    },
}

impl VerifiedOwnedBackendMetadata {
    pub(crate) async fn finish(self) -> Result<OwnedBackendProbe, String> {
        match self {
            Self::Decided(probe) => Ok(probe),
            Self::NeedsProbe { owner, port } => {
                Ok(probe_owned_backend_state(owner, port, true).await)
            }
        }
    }
}

pub(crate) fn verified_owned_backend_metadata() -> Result<VerifiedOwnedBackendMetadata, String> {
    let Some(path) = metadata_path() else {
        return Ok(VerifiedOwnedBackendMetadata::Decided(
            OwnedBackendProbe::NoMetadata,
        ));
    };
    let expected = read_expected_studio_root_id();
    verified_owned_backend_metadata_at_path_with_expected(&path, expected.as_deref())
}

fn verified_owned_backend_metadata_at_path_with_expected(
    path: &Path,
    expected_studio_root_id: Option<&str>,
) -> Result<VerifiedOwnedBackendMetadata, String> {
    let decided = |probe| Ok(VerifiedOwnedBackendMetadata::Decided(probe));
    let Some(metadata) = read_metadata(path).map_err(|e| format!("read owner metadata: {e}"))?
    else {
        return decided(OwnedBackendProbe::NoMetadata);
    };

    if !metadata_is_well_formed(&metadata) {
        remove_metadata_file(path);
        return decided(OwnedBackendProbe::RemovedMalformed);
    }

    match previous_app_pid_status(metadata.app_pid) {
        PreviousAppPidStatus::AliveOrCurrent => {
            return decided(OwnedBackendProbe::NotVerified {
                reason: "previous_desktop_app_still_running".to_string(),
            });
        }
        PreviousAppPidStatus::Uncertain => {
            return decided(OwnedBackendProbe::NotVerified {
                reason: "previous_desktop_app_liveness_uncertain".to_string(),
            });
        }
        PreviousAppPidStatus::Dead => {}
    }

    if expected_studio_root_id != Some(metadata.studio_root_id.as_str()) {
        return decided(OwnedBackendProbe::NotVerified {
            reason: "studio_root_id_mismatch".to_string(),
        });
    }

    let owner = BackendOwnerState::from_metadata(path.to_path_buf(), metadata);
    let port = owner.port();
    Ok(VerifiedOwnedBackendMetadata::NeedsProbe { owner, port })
}

/// An unresolvable pid counts as running, which callers treat as the safe answer.
pub(crate) fn pid_is_not_dead(pid: u32) -> bool {
    process_liveness(pid) != PreviousAppPidStatus::Dead
}

fn previous_app_pid_status(pid: u32) -> PreviousAppPidStatus {
    if pid == 0 || pid == std::process::id() {
        return PreviousAppPidStatus::AliveOrCurrent;
    }
    process_liveness(pid)
}

#[cfg(unix)]
fn process_liveness(pid: u32) -> PreviousAppPidStatus {
    if pid > i32::MAX as u32 {
        return PreviousAppPidStatus::Uncertain;
    }
    let rc = unsafe { libc::kill(pid as i32, 0) };
    if rc == 0 {
        return PreviousAppPidStatus::AliveOrCurrent;
    }
    match std::io::Error::last_os_error().raw_os_error() {
        Some(libc::ESRCH) => PreviousAppPidStatus::Dead,
        Some(libc::EPERM) => PreviousAppPidStatus::AliveOrCurrent,
        _ => PreviousAppPidStatus::Uncertain,
    }
}

#[cfg(windows)]
fn process_liveness(pid: u32) -> PreviousAppPidStatus {
    use windows_sys::Win32::Foundation::{
        CloseHandle, GetLastError, ERROR_INVALID_PARAMETER, WAIT_OBJECT_0, WAIT_TIMEOUT,
    };
    use windows_sys::Win32::System::Threading::{
        OpenProcess, WaitForSingleObject, PROCESS_SYNCHRONIZE,
    };

    unsafe {
        let handle = OpenProcess(PROCESS_SYNCHRONIZE, 0, pid);
        if handle.is_null() {
            return if GetLastError() == ERROR_INVALID_PARAMETER {
                PreviousAppPidStatus::Dead
            } else {
                PreviousAppPidStatus::Uncertain
            };
        }
        let wait = WaitForSingleObject(handle, 0);
        let _ = CloseHandle(handle);
        match wait {
            WAIT_TIMEOUT => PreviousAppPidStatus::AliveOrCurrent,
            WAIT_OBJECT_0 => PreviousAppPidStatus::Dead,
            _ => PreviousAppPidStatus::Uncertain,
        }
    }
}

#[cfg(not(any(unix, windows)))]
fn process_liveness(_pid: u32) -> PreviousAppPidStatus {
    PreviousAppPidStatus::Uncertain
}

pub(crate) fn exact_port_http_shutdown_blocking(port: u16) -> Result<(), String> {
    let secret =
        read_desktop_secret()?.ok_or_else(|| "desktop auth secret not found".to_string())?;
    desktop_shutdown_via(&secret, |method, path, headers, body| {
        http_request_blocking(port, method, path, headers, body)
    })
}

/// Send the secret only over the connection whose liveness was verified; the port can change hands.
pub(crate) fn verified_port_http_shutdown_blocking(port: u16) -> Result<(), String> {
    let expected = read_expected_studio_root_id()
        .ok_or_else(|| "this install's studio root id is unavailable".to_string())?;
    let secret =
        read_desktop_secret()?.ok_or_else(|| "desktop auth secret not found".to_string())?;
    verified_port_http_shutdown_with(port, &expected, &secret)
}

fn verified_port_http_shutdown_with(
    port: u16,
    expected_studio_root_id: &str,
    secret: &str,
) -> Result<(), String> {
    let mut stream = local_http_stream(port)?;
    let liveness = http_exchange_on(&mut stream, port, "GET", "/api/liveness", &[], &[])?;
    let liveness: Option<DesktopLiveness> = ((200..300).contains(&liveness.status))
        .then(|| serde_json::from_slice(&liveness.body).ok())
        .flatten();
    let same_install = liveness.as_ref().is_some_and(|liveness| {
        liveness.service.as_deref() == Some("Unsloth UI Backend")
            && liveness.studio_root_id.as_deref() == Some(expected_studio_root_id)
    });
    if !same_install {
        return Err(format!("port {port} does not serve this install's backend"));
    }
    if liveness.is_some_and(|liveness| liveness.desktop_owner.is_some()) {
        return Err(format!("port {port} serves a desktop-owned backend"));
    }
    desktop_shutdown_via(secret, |method, path, headers, body| {
        http_exchange_on(&mut stream, port, method, path, headers, body)
    })
}

fn desktop_shutdown_via(
    secret: &str,
    mut send: impl FnMut(&str, &str, &[String], &[u8]) -> Result<SimpleHttpResponse, String>,
) -> Result<(), String> {
    let login_body =
        serde_json::to_vec(&DesktopLoginPayload { secret }).map_err(|e| e.to_string())?;
    let login = send(
        "POST",
        "/api/auth/desktop-login",
        &["Content-Type: application/json".to_string()],
        &login_body,
    )?;
    if login.status == 401 {
        return Err("desktop auth secret rejected".to_string());
    }
    if !(200..300).contains(&login.status) {
        return Err(format!("desktop login returned HTTP {}", login.status));
    }
    let (path, header) = match probe_credential(&login.body, secret)
        .map_err(|e| format!("desktop login response invalid: {e}"))?
    {
        ProbeCredential::Bearer(token) => {
            ("/api/shutdown", format!("Authorization: Bearer {token}"))
        }
        // Multi-account install: no session was minted, so the secret stops the backend.
        ProbeCredential::DesktopSecret(secret) => (
            "/api/desktop/shutdown",
            format!("X-Desktop-Secret: {secret}"),
        ),
    };
    let shutdown = send("POST", path, &[header], &[])?;
    if (200..300).contains(&shutdown.status) {
        Ok(())
    } else {
        Err(format!("shutdown returned HTTP {}", shutdown.status))
    }
}

/// Long enough for a Windows refusal (~2s); a timeout or any other error is not proof of a free port.
pub(crate) const PORT_REFUSAL_BUDGET: Duration = Duration::from_secs(3);

pub(crate) fn port_refuses_connections_blocking(port: u16, budget: Duration) -> bool {
    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    connect_was_refused(&TcpStream::connect_timeout(&addr, budget))
}

fn connect_was_refused<T>(attempt: &std::io::Result<T>) -> bool {
    matches!(attempt, Err(error) if error.kind() == std::io::ErrorKind::ConnectionRefused)
}

pub(crate) fn port_is_listening_blocking(port: u16, timeout: Duration) -> bool {
    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    TcpStream::connect_timeout(&addr, timeout).is_ok()
}

fn read_desktop_secret() -> Result<Option<String>, String> {
    let Some(home) = dirs::home_dir() else {
        return Ok(None);
    };
    match std::fs::read_to_string(auth_secret_path_for_home(&home)) {
        Ok(secret) => Ok(Some(secret.trim().to_string())),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(error.to_string()),
    }
}

fn local_http_stream(port: u16) -> Result<TcpStream, String> {
    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    let stream = TcpStream::connect_timeout(&addr, LOCAL_HTTP_TIMEOUT)
        .map_err(|e| format!("connect to 127.0.0.1:{port}: {e}"))?;
    stream
        .set_read_timeout(Some(LOCAL_HTTP_TIMEOUT))
        .map_err(|e| e.to_string())?;
    stream
        .set_write_timeout(Some(LOCAL_HTTP_TIMEOUT))
        .map_err(|e| e.to_string())?;
    Ok(stream)
}

fn write_http_request(
    stream: &mut TcpStream,
    port: u16,
    method: &str,
    path: &str,
    extra_headers: &[String],
    body: &[u8],
    connection: &str,
) -> Result<(), String> {
    let mut request = format!(
        "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Length: {}\r\nConnection: {connection}\r\n",
        body.len()
    )
    .into_bytes();
    for header in extra_headers {
        request.extend_from_slice(header.as_bytes());
        request.extend_from_slice(b"\r\n");
    }
    request.extend_from_slice(b"\r\n");
    request.extend_from_slice(body);
    stream.write_all(&request).map_err(|e| e.to_string())?;
    stream.flush().map_err(|e| e.to_string())
}

fn http_request_blocking(
    port: u16,
    method: &str,
    path: &str,
    extra_headers: &[String],
    body: &[u8],
) -> Result<SimpleHttpResponse, String> {
    let mut stream = local_http_stream(port)?;
    write_http_request(
        &mut stream,
        port,
        method,
        path,
        extra_headers,
        body,
        "close",
    )?;
    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).map_err(|e| e.to_string())?;
    parse_http_response(&raw)
}

const MAX_LOCAL_HTTP_RESPONSE: usize = 1 << 20;

/// One request on a kept-alive connection; anything but Content-Length framing fails closed.
fn http_exchange_on(
    stream: &mut TcpStream,
    port: u16,
    method: &str,
    path: &str,
    extra_headers: &[String],
    body: &[u8],
) -> Result<SimpleHttpResponse, String> {
    write_http_request(
        stream,
        port,
        method,
        path,
        extra_headers,
        body,
        "keep-alive",
    )?;
    let mut raw = Vec::new();
    let mut chunk = [0u8; 8192];
    let header_end = loop {
        if let Some(end) = raw.windows(4).position(|window| window == b"\r\n\r\n") {
            break end;
        }
        if raw.len() > MAX_LOCAL_HTTP_RESPONSE {
            return Err("HTTP response headers too large".to_string());
        }
        let read = stream.read(&mut chunk).map_err(|e| e.to_string())?;
        if read == 0 {
            return Err("connection closed before the HTTP response headers".to_string());
        }
        raw.extend_from_slice(&chunk[..read]);
    };
    let headers = std::str::from_utf8(&raw[..header_end]).map_err(|e| e.to_string())?;
    let content_length = headers
        .lines()
        .skip(1)
        .find_map(|line| {
            let (name, value) = line.split_once(':')?;
            name.trim()
                .eq_ignore_ascii_case("content-length")
                .then(|| value.trim().parse::<usize>().ok())
                .flatten()
        })
        .ok_or_else(|| "HTTP response without Content-Length".to_string())?;
    if content_length > MAX_LOCAL_HTTP_RESPONSE {
        return Err("HTTP response body too large".to_string());
    }
    let total = header_end + 4 + content_length;
    while raw.len() < total {
        let read = stream.read(&mut chunk).map_err(|e| e.to_string())?;
        if read == 0 {
            return Err("connection closed before the HTTP response body".to_string());
        }
        raw.extend_from_slice(&chunk[..read]);
    }
    raw.truncate(total);
    parse_http_response(&raw)
}

fn parse_http_response(raw: &[u8]) -> Result<SimpleHttpResponse, String> {
    let Some(header_end) = raw.windows(4).position(|window| window == b"\r\n\r\n") else {
        return Err("HTTP response missing header terminator".to_string());
    };
    let headers = std::str::from_utf8(&raw[..header_end]).map_err(|e| e.to_string())?;
    let status = headers
        .lines()
        .next()
        .and_then(|line| line.split_whitespace().nth(1))
        .and_then(|value| value.parse::<u16>().ok())
        .ok_or_else(|| "HTTP response missing status".to_string())?;
    Ok(SimpleHttpResponse {
        status,
        body: raw[header_end + 4..].to_vec(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const ROOT_ID: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    const TOKEN: &str = "desktop-owner-token";

    async fn http_sequence_server(
        responses: Vec<(&'static str, &'static str)>,
    ) -> (
        u16,
        std::sync::Arc<std::sync::Mutex<Vec<String>>>,
        tokio::task::JoinHandle<()>,
    ) {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let seen = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let seen_task = seen.clone();
        let task = tokio::spawn(async move {
            for (status, body) in responses {
                let (mut socket, _) = listener.accept().await.unwrap();
                let mut raw = Vec::new();
                loop {
                    let mut chunk = [0u8; 2048];
                    let count = socket.read(&mut chunk).await.unwrap();
                    if count == 0 {
                        break;
                    }
                    raw.extend_from_slice(&chunk[..count]);
                    let Some(header_end) = raw.windows(4).position(|w| w == b"\r\n\r\n") else {
                        continue;
                    };
                    let headers = String::from_utf8_lossy(&raw[..header_end]);
                    let content_length = headers
                        .lines()
                        .find_map(|line| {
                            line.to_ascii_lowercase()
                                .strip_prefix("content-length:")
                                .and_then(|value| value.trim().parse::<usize>().ok())
                        })
                        .unwrap_or(0);
                    if raw.len() >= header_end + 4 + content_length {
                        break;
                    }
                }
                seen_task
                    .lock()
                    .unwrap()
                    .push(String::from_utf8_lossy(&raw).into_owned());
                let response = format!(
                    "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                socket.write_all(response.as_bytes()).await.unwrap();
            }
        });
        (port, seen, task)
    }

    fn metadata(app_pid: u32, port: Option<u16>) -> DesktopBackendMetadata {
        DesktopBackendMetadata {
            schema_version: METADATA_SCHEMA_VERSION,
            kind: OWNER_KIND_TAURI.to_string(),
            token: TOKEN.to_string(),
            token_sha256: token_sha256(TOKEN),
            app_pid,
            backend_pid: 2,
            generation: 3,
            requested_port: 8888,
            port,
            studio_root_id: ROOT_ID.to_string(),
            started_at_ms: 1,
            updated_at_ms: 1,
            hf_endpoint: None,
            hf_datasets_server: None,
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_relaunch_stops_only_the_backend_of_the_app_that_died() {
        use std::os::unix::process::{CommandExt, ExitStatusExt};

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("desktop_backend.json");
        let mut backend = std::process::Command::new("sleep")
            .arg("30")
            .process_group(0)
            .spawn()
            .unwrap();
        let mut record = metadata(4_000_001, None);
        record.backend_pid = backend.id();
        write_metadata(&path, &record).unwrap();

        stop_backend_of_dead_app_at(&path, 4_000_002);
        assert!(backend.try_wait().unwrap().is_none());
        assert!(path.exists());

        stop_backend_of_dead_app_at(&path, 4_000_001);
        assert_eq!(backend.wait().unwrap().signal(), Some(libc::SIGTERM));
        assert!(!path.exists());
    }

    fn dead_child_pid() -> u32 {
        #[cfg(windows)]
        let mut child = std::process::Command::new("cmd")
            .args(["/C", "exit", "0"])
            .spawn()
            .unwrap();
        #[cfg(not(windows))]
        let mut child = std::process::Command::new("sh")
            .args(["-c", "exit 0"])
            .spawn()
            .unwrap();
        let pid = child.id();
        let _ = child.wait();
        pid
    }

    fn temp_metadata_path(test_name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "unsloth-owner-{test_name}-{}-{}",
            std::process::id(),
            now_ms()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir.join("desktop_backend.json")
    }

    fn closed_port() -> u16 {
        let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let port = listener.local_addr().unwrap().port();
        drop(listener);
        port
    }

    #[tokio::test]
    async fn authenticated_health_uses_login_bearer_and_accepts_ready_version() {
        let (port, seen, server) = http_sequence_server(vec![
            ("200 OK", r#"{"access_token":"test-access-token"}"#),
            (
                "200 OK",
                r#"{"version":"2026.8.4","native_path_leases_supported":true}"#,
            ),
        ])
        .await;

        let readiness = authenticated_health_ready_status(port, "desktop-test-secret")
            .await
            .unwrap();
        server.await.unwrap();

        assert!(matches!(readiness, OwnedBackendReadiness::Ready));
        let seen = seen.lock().unwrap();
        assert!(seen[0].contains(r#""secret":"desktop-test-secret""#));
        assert!(seen[1]
            .to_ascii_lowercase()
            .contains("authorization: bearer test-access-token"));
    }

    #[tokio::test]
    async fn authenticated_health_uses_the_secret_when_login_mints_no_session() {
        let (port, seen, server) = http_sequence_server(vec![
            ("200 OK", r#"{"login_required":true,"login_mode":"multi"}"#),
            (
                "200 OK",
                r#"{"version":"2026.8.4","native_path_leases_supported":true}"#,
            ),
        ])
        .await;

        let readiness = authenticated_health_ready_status(port, "desktop-test-secret")
            .await
            .unwrap();
        server.await.unwrap();

        assert!(matches!(readiness, OwnedBackendReadiness::Ready));
        let seen = seen.lock().unwrap();
        let health = seen[1].to_ascii_lowercase();
        assert!(health.contains("x-desktop-secret: desktop-test-secret"));
        assert!(!health.contains("authorization:"));
    }

    #[test]
    fn a_login_body_without_a_token_or_multi_marker_is_invalid() {
        assert_eq!(
            probe_credential(br#"{"login_required":true,"login_mode":"single"}"#, "s")
                .err()
                .as_deref(),
            Some("desktop_auth_token_response_invalid")
        );
        assert_eq!(
            probe_credential(b"{}", "s").err().as_deref(),
            Some("desktop_auth_token_response_invalid")
        );
        assert!(matches!(
            probe_credential(br#"{"access_token":"t"}"#, "s"),
            Ok(ProbeCredential::Bearer(token)) if token == "t"
        ));
    }

    #[tokio::test]
    async fn authenticated_health_marks_missing_or_disabled_native_leases_stale() {
        for health in [
            r#"{"version":"2026.8.4"}"#,
            r#"{"version":"2026.8.4","native_path_leases_supported":false}"#,
        ] {
            let (port, _, server) = http_sequence_server(vec![
                ("200 OK", r#"{"access_token":"test-access-token"}"#),
                ("200 OK", health),
            ])
            .await;

            let readiness = authenticated_health_ready_status(port, "desktop-test-secret")
                .await
                .unwrap();
            server.await.unwrap();

            assert!(matches!(
                readiness,
                OwnedBackendReadiness::Stale { reason }
                    if reason == "native_path_leases_unsupported"
            ));
        }
    }

    #[tokio::test]
    async fn authenticated_health_preserves_genuinely_old_version_as_stale() {
        let (port, _, server) = http_sequence_server(vec![
            ("200 OK", r#"{"access_token":"test-access-token"}"#),
            ("200 OK", r#"{"version":"2026.5.2"}"#),
        ])
        .await;

        let readiness = authenticated_health_ready_status(port, "desktop-test-secret")
            .await
            .unwrap();
        server.await.unwrap();

        assert!(matches!(
            readiness,
            OwnedBackendReadiness::Stale { reason }
                if reason == "desktop_backend_version_too_old"
        ));
    }

    #[tokio::test]
    async fn authenticated_health_rejects_malformed_version() {
        let (port, _, server) = http_sequence_server(vec![
            ("200 OK", r#"{"access_token":"test-access-token"}"#),
            ("200 OK", r#"{"version":"not-a-version"}"#),
        ])
        .await;

        let result = authenticated_health_ready_status(port, "desktop-test-secret").await;
        server.await.unwrap();

        assert_eq!(result.unwrap_err(), "desktop_backend_version_invalid");
    }

    #[tokio::test]
    async fn rejected_desktop_secret_fails_before_health() {
        let (port, seen, server) = http_sequence_server(vec![("401 Unauthorized", "{}")]).await;

        let result = authenticated_health_ready_status(port, "wrong-secret").await;
        server.await.unwrap();

        assert_eq!(result.unwrap_err(), "desktop_auth_secret_rejected");
        assert_eq!(seen.lock().unwrap().len(), 1);
    }

    #[tokio::test]
    async fn rejected_health_bearer_is_not_downgraded_to_auto_repairable_stale() {
        let (port, _, server) = http_sequence_server(vec![
            ("200 OK", r#"{"access_token":"test-access-token"}"#),
            ("401 Unauthorized", "{}"),
        ])
        .await;

        let result = authenticated_health_ready_status(port, "desktop-test-secret").await;
        server.await.unwrap();

        assert_eq!(result.unwrap_err(), "desktop_auth_token_rejected");
    }

    #[tokio::test]
    async fn authenticated_health_rejects_public_payload_without_version() {
        let (port, _, server) = http_sequence_server(vec![
            ("200 OK", r#"{"access_token":"test-access-token"}"#),
            (
                "200 OK",
                r#"{"status":"healthy","service":"Unsloth UI Backend","supports_desktop_auth":true}"#,
            ),
        ])
        .await;

        let result = authenticated_health_ready_status(port, "desktop-test-secret").await;
        server.await.unwrap();

        assert_eq!(result.unwrap_err(), "desktop_auth_health_unverified");
    }

    #[test]
    fn parse_studio_root_id_requires_lowercase_64_hex_chars() {
        assert_eq!(parse_studio_root_id(ROOT_ID), Some(ROOT_ID.to_string()));
        assert_eq!(
            parse_studio_root_id(&format!("\n{ROOT_ID}\n")),
            Some(ROOT_ID.to_string())
        );
        assert_eq!(parse_studio_root_id(""), None);
        assert_eq!(
            parse_studio_root_id(
                "Aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
            ),
            None
        );
        assert_eq!(parse_studio_root_id("not-a-root-id"), None);
    }

    #[test]
    fn metadata_well_formed_requires_matching_token_hash() {
        assert_eq!(
            token_sha256(TOKEN),
            "943501cb7d1feb2aa8cde1bf09b80092c25b95dbafaca9ccc12d6785b229a6fd"
        );
        let mut metadata = metadata(1, Some(8888));
        assert!(metadata_is_well_formed(&metadata));
        metadata.token_sha256 = token_sha256("different");
        assert!(!metadata_is_well_formed(&metadata));
    }

    fn owned_liveness(manageability: u16) -> DesktopLiveness {
        DesktopLiveness {
            status: Some("alive".to_string()),
            service: Some("Unsloth UI Backend".to_string()),
            desktop_protocol_version: Some(1),
            desktop_manageability_version: Some(manageability),
            supports_desktop_auth: Some(true),
            supports_desktop_backend_ownership: Some(true),
            studio_root_id: Some(ROOT_ID.to_string()),
            desktop_owner: Some(HealthDesktopOwner {
                kind: Some(OWNER_KIND_TAURI.to_string()),
                token_sha256: Some(token_sha256(TOKEN)),
            }),
        }
    }

    async fn owned_backend_that_stalls_after_the_first_request() -> u16 {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let body = format!(
            r#"{{"status":"alive","service":"Unsloth UI Backend","desktop_protocol_version":{},"desktop_manageability_version":{},"supports_desktop_auth":true,"supports_desktop_backend_ownership":true,"studio_root_id":"{}","desktop_owner":{{"kind":"{}","token_sha256":"{}"}},"inference_active":true}}"#,
            crate::preflight::DESKTOP_PROTOCOL_VERSION,
            crate::preflight::DESKTOP_MANAGEABILITY_VERSION,
            ROOT_ID,
            OWNER_KIND_TAURI,
            token_sha256(TOKEN),
        );
        tokio::spawn(async move {
            let mut answered = false;
            let mut parked = Vec::new();
            while let Ok((mut socket, _)) = listener.accept().await {
                if answered {
                    parked.push(socket);
                    continue;
                }
                answered = true;
                let mut chunk = [0u8; 2048];
                let _ = socket.read(&mut chunk).await;
                let response = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = socket.write_all(response.as_bytes()).await;
            }
        });
        port
    }

    #[tokio::test]
    async fn a_stall_after_the_first_request_is_indistinguishable_from_a_foreign_port() {
        let port = owned_backend_that_stalls_after_the_first_request().await;
        let owner = BackendOwnerState::from_metadata(
            std::env::temp_dir().join("unsloth-stall-after-first-request.json"),
            metadata(std::process::id(), Some(port)),
        );

        let probe = probe_owned_backend_state_with_timeout(
            owner,
            Some(port),
            false,
            Duration::from_millis(400),
        )
        .await;

        match probe {
            OwnedBackendProbe::Unmanageable { reason, .. } => {
                assert_eq!(reason, "desktop_login_probe_failed");
            }
            OwnedBackendProbe::NotVerified { reason } => {
                assert_eq!(reason, "owned_backend_not_found");
            }
            other => panic!("a stalled owned backend should not verify: {other:?}"),
        }
    }

    /// First liveness answer delayed by `stall` (warm-up holding the GIL); desktop-login gets 401.
    async fn owned_backend_that_answers_after(stall: Duration) -> u16 {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let body = format!(
            r#"{{"status":"alive","service":"Unsloth UI Backend","desktop_protocol_version":{},"desktop_manageability_version":{},"supports_desktop_auth":true,"supports_desktop_backend_ownership":true,"studio_root_id":"{}","desktop_owner":{{"kind":"{}","token_sha256":"{}"}}}}"#,
            crate::preflight::DESKTOP_PROTOCOL_VERSION,
            crate::preflight::DESKTOP_MANAGEABILITY_VERSION,
            ROOT_ID,
            OWNER_KIND_TAURI,
            token_sha256(TOKEN),
        );
        tokio::spawn(async move {
            let mut first = true;
            while let Ok((mut socket, _)) = listener.accept().await {
                let mut chunk = [0u8; 4096];
                let read = socket.read(&mut chunk).await.unwrap_or(0);
                let request = String::from_utf8_lossy(&chunk[..read]).into_owned();
                let response = if request.starts_with("GET /api/liveness") {
                    if first {
                        first = false;
                        tokio::time::sleep(stall).await;
                    }
                    format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                        body.len()
                    )
                } else {
                    "HTTP/1.1 401 Unauthorized\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                        .to_string()
                };
                let _ = socket.write_all(response.as_bytes()).await;
            }
        });
        port
    }

    #[tokio::test]
    async fn a_backend_answering_after_a_gil_stall_verifies_within_the_port_validation_budget() {
        let stall = Duration::from_millis(2_500);
        assert!(stall > LOCAL_HTTP_TIMEOUT);
        assert!(stall < crate::process::PORT_VALIDATION_PROBE_TIMEOUT);

        let port = owned_backend_that_answers_after(stall).await;
        let owner = BackendOwnerState::from_metadata(
            std::env::temp_dir().join("unsloth-gil-stall-default-budget.json"),
            metadata(std::process::id(), Some(port)),
        );
        let probe = probe_owned_backend_state(owner, Some(port), false).await;
        assert!(!matches!(probe, OwnedBackendProbe::Verified(_)), "{probe:?}");

        let port = owned_backend_that_answers_after(stall).await;
        let owner = BackendOwnerState::from_metadata(
            std::env::temp_dir().join("unsloth-gil-stall-validation-budget.json"),
            metadata(std::process::id(), Some(port)),
        );
        let started = std::time::Instant::now();
        let probe = probe_owned_backend_state_with_timeout(
            owner,
            Some(port),
            false,
            crate::process::PORT_VALIDATION_PROBE_TIMEOUT,
        )
        .await;
        assert!(
            matches!(probe, OwnedBackendProbe::Verified(VerifiedOwnedBackend { port: verified, .. }) if verified == port),
            "{probe:?}"
        );
        assert!(started.elapsed() < stall + Duration::from_secs(2));
    }

    #[tokio::test]
    async fn a_port_taken_over_by_another_backend_is_reported_as_an_owner_mismatch() {
        for body in [
            r#"{"status":"alive","service":"Unsloth UI Backend","studio_root_id":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","supports_desktop_auth":true,"supports_desktop_backend_ownership":true}"#,
            r#"{"status":"alive","service":"Unsloth UI Backend","studio_root_id":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","supports_desktop_auth":true,"supports_desktop_backend_ownership":true,"desktop_owner":{"kind":"tauri","token_sha256":"0000000000000000000000000000000000000000000000000000000000000000"}}"#,
        ] {
            let (port, _, server) = http_sequence_server(vec![("200 OK", body)]).await;
            let owner = BackendOwnerState::from_metadata(
                std::env::temp_dir().join("unsloth-port-taken-over.json"),
                metadata(std::process::id(), Some(port)),
            );

            let probe = probe_owned_backend_state_with_timeout(
                owner,
                Some(port),
                false,
                Duration::from_secs(5),
            )
            .await;
            server.await.unwrap();

            assert!(
                probe_saw_a_different_owner(&probe),
                "a port answering for a different owner read as silence: {probe:?}"
            );
        }
    }

    async fn silent_port() -> (u16, tokio::task::JoinHandle<()>) {
        let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0))
            .await
            .unwrap();
        let port = listener.local_addr().unwrap().port();
        let task = tokio::spawn(async move {
            let mut held = Vec::new();
            while let Ok((socket, _)) = listener.accept().await {
                held.push(socket);
            }
        });
        (port, task)
    }

    async fn delayed_json_port(
        delay: Duration,
        body: &'static str,
    ) -> (u16, tokio::task::JoinHandle<()>) {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0))
            .await
            .unwrap();
        let port = listener.local_addr().unwrap().port();
        let task = tokio::spawn(async move {
            while let Ok((mut socket, _)) = listener.accept().await {
                tokio::spawn(async move {
                    let mut raw = Vec::new();
                    let mut chunk = [0u8; 2048];
                    while !raw.windows(4).any(|w| w == b"\r\n\r\n") {
                        match socket.read(&mut chunk).await {
                            Ok(0) | Err(_) => return,
                            Ok(count) => raw.extend_from_slice(&chunk[..count]),
                        }
                    }
                    tokio::time::sleep(delay).await;
                    let response = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        body.len(),
                        body
                    );
                    let _ = socket.write_all(response.as_bytes()).await;
                });
            }
        });
        (port, task)
    }

    const OWNED_BUT_INCOMPATIBLE: &str = r#"{"status":"alive","service":"Unsloth UI Backend","studio_root_id":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","desktop_owner":{"kind":"tauri","token_sha256":"943501cb7d1feb2aa8cde1bf09b80092c25b95dbafaca9ccc12d6785b229a6fd"}}"#;

    #[tokio::test]
    async fn the_portless_scan_waits_for_one_timeout_not_one_per_silent_port() {
        let timeout = Duration::from_millis(600);
        let mut ports = Vec::new();
        let mut servers = Vec::new();
        for _ in 0..5 {
            let (port, server) = silent_port().await;
            ports.push(port);
            servers.push(server);
        }
        let owner = BackendOwnerState::from_metadata(
            std::env::temp_dir().join("unsloth-silent-scan.json"),
            metadata(std::process::id(), None),
        );

        let started = std::time::Instant::now();
        let probe = probe_owned_backend_state_on_ports(owner, ports, false, timeout).await;
        let elapsed = started.elapsed();
        for server in servers {
            server.abort();
        }

        assert!(matches!(
            probe,
            OwnedBackendProbe::NotVerified { ref reason } if reason == "owned_backend_not_found"
        ));
        assert!(
            elapsed < timeout * 3,
            "silent ports were probed one after another: {elapsed:?}"
        );
    }

    #[tokio::test]
    async fn the_portless_scan_keeps_port_order_when_a_later_port_answers_first() {
        let (slow, slow_server) =
            delayed_json_port(Duration::from_millis(300), OWNED_BUT_INCOMPATIBLE).await;
        let (fast, fast_server) = delayed_json_port(Duration::ZERO, OWNED_BUT_INCOMPATIBLE).await;
        let closed = closed_port();
        for ports in [vec![slow, fast], vec![closed, slow, fast], vec![fast, slow]] {
            let first = *ports.iter().find(|port| **port != closed).unwrap();
            let owner = BackendOwnerState::from_metadata(
                std::env::temp_dir().join("unsloth-ordered-scan.json"),
                metadata(std::process::id(), None),
            );
            let probe =
                probe_owned_backend_state_on_ports(owner, ports, false, Duration::from_secs(5))
                    .await;
            match probe {
                OwnedBackendProbe::Unmanageable { port, reason } => {
                    assert_eq!(port, first);
                    assert_eq!(reason, "desktop_protocol_incompatible");
                }
                other => panic!("expected the first answering port to decide: {other:?}"),
            }
        }
        slow_server.abort();
        fast_server.abort();
    }

    #[tokio::test]
    async fn an_early_answer_aborts_the_liveness_probes_still_in_flight() {
        use tokio::io::AsyncReadExt;
        let (first, first_server) =
            delayed_json_port(Duration::from_millis(300), OWNED_BUT_INCOMPATIBLE).await;
        let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0))
            .await
            .unwrap();
        let silent = listener.local_addr().unwrap().port();
        let (closed_tx, closed_rx) = tokio::sync::oneshot::channel();
        let silent_server = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut chunk = [0u8; 2048];
            while !matches!(socket.read(&mut chunk).await, Ok(0) | Err(_)) {}
            let _ = closed_tx.send(());
        });
        let owner = BackendOwnerState::from_metadata(
            std::env::temp_dir().join("unsloth-abort-scan.json"),
            metadata(std::process::id(), None),
        );
        let probe = probe_owned_backend_state_on_ports(
            owner,
            vec![first, silent],
            false,
            Duration::from_secs(30),
        )
        .await;
        assert!(matches!(probe, OwnedBackendProbe::Unmanageable { port, .. } if port == first));
        tokio::time::timeout(Duration::from_secs(5), closed_rx)
            .await
            .expect("a liveness probe outlived the scan that no longer reads it")
            .unwrap();
        first_server.abort();
        silent_server.abort();
    }

    #[tokio::test]
    async fn owner_metadata_then_probe_matches_the_one_shot_probe() {
        let path = temp_metadata_path("split");
        let (live, live_server) = delayed_json_port(Duration::ZERO, OWNED_BUT_INCOMPATIBLE).await;
        let dead = dead_child_pid();
        let mut malformed = metadata(dead, Some(live));
        malformed.token_sha256 = "0".repeat(64);
        let cases: Vec<(Option<DesktopBackendMetadata>, Option<&str>)> = vec![
            (None, Some(ROOT_ID)),
            (Some(malformed), Some(ROOT_ID)),
            (
                Some(metadata(std::process::id(), Some(live))),
                Some(ROOT_ID),
            ),
            (Some(metadata(u32::MAX - 1, Some(live))), Some(ROOT_ID)),
            (Some(metadata(dead, Some(live))), Some(ROOT_ID)),
            (Some(metadata(dead, Some(live))), None),
            (Some(metadata(dead, Some(closed_port()))), Some(ROOT_ID)),
        ];
        for (case, expected) in cases {
            let write = || match &case {
                Some(metadata) => write_metadata(&path, metadata).unwrap(),
                None => {
                    let _ = std::fs::remove_file(&path);
                }
            };
            write();
            let one_shot = probe_verified_owned_backend_at_path_with_expected(&path, expected)
                .await
                .map(|probe| format!("{probe:?}"));
            let one_shot_file = path.exists();
            write();
            let split = verified_owned_backend_metadata_at_path_with_expected(&path, expected);
            let split_file = path.exists();
            let split = match split {
                Ok(half) => half.finish().await.map(|probe| format!("{probe:?}")),
                Err(error) => Err(error),
            };
            assert_eq!(split, one_shot);
            assert_eq!(split_file, one_shot_file);
        }
        live_server.abort();
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_dir(path.parent().unwrap());
    }

    #[tokio::test]
    async fn a_port_that_says_nothing_is_not_reported_as_an_owner_mismatch() {
        // A closed or stalled port is not evidence of a takeover; only a parsed answer is.
        let port = closed_port();
        let owner = BackendOwnerState::from_metadata(
            std::env::temp_dir().join("unsloth-silent-port.json"),
            metadata(std::process::id(), Some(port)),
        );

        let probe =
            probe_owned_backend_state_with_timeout(owner, Some(port), false, Duration::from_secs(5))
                .await;

        assert!(!probe_saw_a_different_owner(&probe), "{probe:?}");
        assert!(matches!(
            probe,
            OwnedBackendProbe::NotVerified { ref reason } if reason == "owned_backend_not_found"
        ));
    }

    #[test]
    fn legacy_manageability_backend_stays_lifecycle_controllable() {
        // studio_install_ok is CLI-side, so a manageability-1 backend must still be adoptable.
        assert_eq!(lifecycle_control_block_reason(&owned_liveness(1)), None);
        assert_eq!(
            lifecycle_control_block_reason(&owned_liveness(
                crate::preflight::DESKTOP_MANAGEABILITY_VERSION
            )),
            None
        );

        let mut no_ownership = owned_liveness(1);
        no_ownership.supports_desktop_backend_ownership = Some(false);
        assert_eq!(
            lifecycle_control_block_reason(&no_ownership).as_deref(),
            Some("desktop_backend_ownership_unsupported")
        );

        let mut no_auth = owned_liveness(1);
        no_auth.supports_desktop_auth = Some(false);
        assert_eq!(
            lifecycle_control_block_reason(&no_auth).as_deref(),
            Some("desktop_auth_unsupported")
        );

        let mut old_protocol = owned_liveness(1);
        old_protocol.desktop_protocol_version = Some(0);
        assert_eq!(
            lifecycle_control_block_reason(&old_protocol).as_deref(),
            Some("desktop_protocol_incompatible")
        );

        let mut no_manageability = owned_liveness(1);
        no_manageability.desktop_manageability_version = None;
        assert_eq!(
            lifecycle_control_block_reason(&no_manageability).as_deref(),
            Some("desktop_manageability_unsupported")
        );
    }

    #[test]
    fn liveness_verification_requires_root_kind_and_token_sha() {
        let metadata = metadata(1, Some(8888));
        let liveness = owned_liveness(1);
        assert!(liveness_verifies_metadata(&liveness, &metadata));

        let mut wrong_root = liveness;
        wrong_root.studio_root_id =
            Some("bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb".to_string());
        assert!(!liveness_verifies_metadata(&wrong_root, &metadata));
    }

    #[tokio::test]
    async fn unreachable_recorded_port_is_not_verified_not_error() {
        let port = closed_port();
        let path = temp_metadata_path("closed-recorded-port");
        let metadata = metadata(dead_child_pid(), Some(port));
        write_metadata(&path, &metadata).unwrap();

        let probe = probe_verified_owned_backend_at_path_with_expected(&path, Some(ROOT_ID))
            .await
            .unwrap();

        assert!(matches!(
            probe,
            OwnedBackendProbe::NotVerified { reason } if reason == "owned_backend_not_found"
        ));
        assert!(path.exists());
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    fn temp_root_id_path(test_name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "unsloth-root-id-{test_name}-{}-{}-{}",
            std::process::id(),
            now_ms(),
            hex_bytes(&rand::random::<[u8; 4]>())
        ));
        dir.join("share").join("studio_install_id")
    }

    #[test]
    fn missing_studio_root_id_is_created_once_and_then_preserved() {
        let path = temp_root_id_path("create");

        let created = ensure_studio_root_id_at(&path, true).unwrap().unwrap();
        assert!(is_valid_studio_root_id(&created));
        assert_eq!(std::fs::read_to_string(&path).unwrap(), created);

        assert_eq!(
            ensure_studio_root_id_at(&path, true).unwrap(),
            Some(created.clone())
        );
        assert_eq!(std::fs::read_to_string(&path).unwrap(), created);

        let _ = std::fs::remove_dir_all(path.parent().unwrap().parent().unwrap());
    }

    #[cfg(unix)]
    #[test]
    fn created_studio_root_id_is_private_to_the_user() {
        use std::os::unix::fs::PermissionsExt;

        let path = temp_root_id_path("permissions");
        ensure_studio_root_id_at(&path, true).unwrap().unwrap();

        let file_mode = std::fs::metadata(&path).unwrap().permissions().mode();
        assert_eq!(file_mode & 0o777, 0o600);
        let dir_mode = std::fs::metadata(path.parent().unwrap())
            .unwrap()
            .permissions()
            .mode();
        assert_eq!(dir_mode & 0o777, 0o700);
        let leftovers: Vec<_> = std::fs::read_dir(path.parent().unwrap())
            .unwrap()
            .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
            .filter(|name| name != "studio_install_id" && name != STUDIO_INSTALL_ID_LOCK_FILE)
            .collect();
        assert!(leftovers.is_empty(), "unexpected leftovers: {leftovers:?}");

        let lock_mode = std::fs::metadata(path.parent().unwrap().join(STUDIO_INSTALL_ID_LOCK_FILE))
            .unwrap()
            .permissions()
            .mode();
        assert_eq!(lock_mode & 0o777, 0o600);

        let _ = std::fs::remove_dir_all(path.parent().unwrap().parent().unwrap());
    }

    #[test]
    fn malformed_studio_root_id_is_an_error_not_a_silent_rewrite() {
        let path = temp_root_id_path("malformed");
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, "not-a-root-id").unwrap();

        let error = ensure_studio_root_id_at(&path, true).unwrap_err();
        assert!(error.contains(&path.display().to_string()), "{error}");
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "not-a-root-id");

        let _ = std::fs::remove_dir_all(path.parent().unwrap().parent().unwrap());
    }

    // Injected reader, not a real race: the window is one unlink wide.
    fn denial() -> std::io::Error {
        std::io::Error::new(std::io::ErrorKind::PermissionDenied, "Access is denied.")
    }

    #[test]
    fn a_reader_denied_while_the_temp_name_is_unlinked_still_gets_the_id() {
        let mut seen = 0;
        let raw = read_studio_root_id_to_string_with(Path::new("id"), |_| {
            seen += 1;
            if seen < 3 {
                Err(denial())
            } else {
                Ok("an-id".to_string())
            }
        })
        .unwrap();
        assert_eq!(raw, "an-id");
        assert_eq!(seen, 3, "the read should have been retried until it succeeded");
    }

    #[test]
    fn a_denial_that_never_clears_is_still_reported() {
        let mut seen = 0;
        let error = read_studio_root_id_to_string_with(Path::new("id"), |_| {
            seen += 1;
            Err(denial())
        })
        .unwrap_err();
        assert_eq!(error.kind(), std::io::ErrorKind::PermissionDenied);
        assert_eq!(seen, STUDIO_ROOT_ID_READ_ATTEMPTS);
    }

    #[test]
    fn a_missing_id_is_answered_without_waiting() {
        let mut seen = 0;
        let error = read_studio_root_id_to_string_with(Path::new("id"), |_| {
            seen += 1;
            Err(std::io::Error::from(std::io::ErrorKind::NotFound))
        })
        .unwrap_err();
        assert_eq!(error.kind(), std::io::ErrorKind::NotFound);
        assert_eq!(seen, 1, "a missing id must not be retried");
    }

    #[test]
    fn an_unrelated_read_error_is_not_retried() {
        let mut seen = 0;
        let error = read_studio_root_id_to_string_with(Path::new("id"), |_| {
            seen += 1;
            Err(std::io::Error::from(std::io::ErrorKind::InvalidData))
        })
        .unwrap_err();
        assert_eq!(error.kind(), std::io::ErrorKind::InvalidData);
        assert_eq!(seen, 1, "only a denial is treated as transient");
    }

    #[test]
    fn blank_studio_root_id_is_replaced_like_a_missing_one() {
        for blank in ["", "\n"] {
            let path = temp_root_id_path("blank");
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(&path, blank).unwrap();

            let created = ensure_studio_root_id_at(&path, true).unwrap().unwrap();
            assert!(is_valid_studio_root_id(&created));
            assert_eq!(std::fs::read_to_string(&path).unwrap(), created);

            let _ = std::fs::remove_dir_all(path.parent().unwrap().parent().unwrap());
        }
    }

    #[test]
    fn stale_blank_observer_cannot_delete_a_competing_callers_id() {
        let path = temp_root_id_path("stale-blank-observer");
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, "").unwrap();

        let (blank_seen_tx, blank_seen_rx) = std::sync::mpsc::channel();
        let (resume_tx, resume_rx) = std::sync::mpsc::channel();
        let first_path = path.clone();
        let first = std::thread::spawn(move || {
            ensure_studio_root_id_at_with_blank_observer(&first_path, true, || {
                blank_seen_tx.send(()).unwrap();
                resume_rx.recv().unwrap();
            })
            .unwrap()
            .unwrap()
        });
        blank_seen_rx.recv().unwrap();

        let contender = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(path.parent().unwrap().join(STUDIO_INSTALL_ID_LOCK_FILE))
            .unwrap();
        let lock_error = contender.try_lock().unwrap_err();
        assert!(matches!(lock_error, std::fs::TryLockError::WouldBlock));

        let (second_tx, second_rx) = std::sync::mpsc::channel();
        let second_path = path.clone();
        let second = std::thread::spawn(move || {
            second_tx
                .send(ensure_studio_root_id_at(&second_path, true))
                .unwrap();
        });

        resume_tx.send(()).unwrap();
        let first_id = first.join().unwrap();
        let second_id = second_rx.recv().unwrap().unwrap().unwrap();
        second.join().unwrap();
        let persisted = std::fs::read_to_string(&path).unwrap();

        assert_eq!(first_id, persisted);
        assert_eq!(second_id, persisted);

        // Windows cannot delete a file that still has an open handle.
        drop(contender);
        let _ = std::fs::remove_dir_all(path.parent().unwrap().parent().unwrap());
    }

    #[test]
    fn studio_root_id_is_not_created_without_a_managed_install() {
        let path = temp_root_id_path("not-installed");

        assert_eq!(ensure_studio_root_id_at(&path, false).unwrap(), None);
        assert!(!path.parent().unwrap().exists());
    }

    #[test]
    fn existing_studio_root_id_is_read_without_the_install_lock() {
        let path = temp_root_id_path("unlockable");
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, ROOT_ID).unwrap();
        // A directory at the lock path makes the lock file impossible to open.
        std::fs::create_dir_all(path.parent().unwrap().join(STUDIO_INSTALL_ID_LOCK_FILE)).unwrap();

        assert_eq!(
            ensure_studio_root_id_at(&path, true).unwrap(),
            Some(ROOT_ID.to_string())
        );

        let _ = std::fs::remove_dir_all(path.parent().unwrap().parent().unwrap());
    }

    #[test]
    fn concurrent_creators_converge_on_one_studio_root_id() {
        let path = temp_root_id_path("concurrent");
        let barrier = std::sync::Arc::new(std::sync::Barrier::new(8));

        let handles: Vec<_> = (0..8)
            .map(|_| {
                let path = path.clone();
                let barrier = std::sync::Arc::clone(&barrier);
                std::thread::spawn(move || {
                    barrier.wait();
                    ensure_studio_root_id_at(&path, true).unwrap().unwrap()
                })
            })
            .collect();
        let ids: Vec<String> = handles
            .into_iter()
            .map(|handle| handle.join().unwrap())
            .collect();

        let persisted = std::fs::read_to_string(&path).unwrap();
        assert!(is_valid_studio_root_id(&persisted));
        for id in &ids {
            assert_eq!(id, &persisted);
        }
        let leftovers: Vec<_> = std::fs::read_dir(path.parent().unwrap())
            .unwrap()
            .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
            .filter(|name| name != "studio_install_id" && name != STUDIO_INSTALL_ID_LOCK_FILE)
            .collect();
        assert!(leftovers.is_empty(), "unexpected leftovers: {leftovers:?}");

        let _ = std::fs::remove_dir_all(path.parent().unwrap().parent().unwrap());
    }

    #[test]
    fn no_hard_link_fallback_publishes_only_a_complete_destination() {
        let path = temp_root_id_path("rename-fallback");
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let tmp = path.parent().unwrap().join("fallback.tmp");
        let body = b"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

        let claimed = claim_private_file_with_link(&tmp, &path, body, |prepared, destination| {
            assert_eq!(std::fs::read(prepared).unwrap(), body);
            assert!(!destination.exists());
            Err(std::io::Error::new(
                std::io::ErrorKind::Unsupported,
                "hard links disabled for test",
            ))
        })
        .unwrap();

        assert!(claimed);
        assert_eq!(std::fs::read(&path).unwrap(), body);
        assert!(!tmp.exists());

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&path).unwrap().permissions().mode();
            assert_eq!(mode & 0o777, 0o600);
        }

        let _ = std::fs::remove_dir_all(path.parent().unwrap().parent().unwrap());
    }

    #[test]
    fn spawned_backends_always_receive_the_owner_environment() {
        let pending = PendingBackendOwner {
            token: TOKEN.to_string(),
            studio_root_id: ROOT_ID.to_string(),
        };
        let mut cmd = std::process::Command::new("unsloth");
        apply_owner_env(&mut cmd, &pending);

        let env: std::collections::HashMap<String, String> = cmd
            .get_envs()
            .filter_map(|(key, value)| {
                Some((
                    key.to_string_lossy().into_owned(),
                    value?.to_string_lossy().into_owned(),
                ))
            })
            .collect();

        assert_eq!(env.get(OWNER_TOKEN_ENV).map(String::as_str), Some(TOKEN));
        assert_eq!(
            env.get(OWNER_KIND_ENV).map(String::as_str),
            Some(OWNER_KIND_TAURI)
        );
        assert_eq!(
            env.get(OWNER_PID_ENV).map(String::as_str),
            Some(std::process::id().to_string().as_str())
        );
    }

    #[test]
    fn current_app_pid_is_not_adoptable() {
        assert_eq!(
            previous_app_pid_status(std::process::id()),
            PreviousAppPidStatus::AliveOrCurrent
        );
    }

    /// Serves `bodies` on ONE connection; returns the request lines seen and connections accepted.
    fn keep_alive_server(
        bodies: Vec<&'static str>,
    ) -> (u16, std::thread::JoinHandle<(Vec<String>, usize)>) {
        let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
        listener.set_nonblocking(false).unwrap();
        let port = listener.local_addr().unwrap().port();
        let handle = std::thread::spawn(move || {
            let (mut socket, _) = listener.accept().unwrap();
            socket
                .set_read_timeout(Some(Duration::from_secs(5)))
                .unwrap();
            let mut seen = Vec::new();
            for body in bodies {
                let mut raw = Vec::new();
                let mut byte = [0u8; 1];
                while !raw.ends_with(b"\r\n\r\n") {
                    if socket.read(&mut byte).unwrap_or(0) == 0 {
                        return (seen, 1);
                    }
                    raw.push(byte[0]);
                }
                let head = String::from_utf8_lossy(&raw).to_string();
                let length = head
                    .lines()
                    .find_map(|line| line.strip_prefix("Content-Length: "))
                    .and_then(|value| value.trim().parse::<usize>().ok())
                    .unwrap_or(0);
                let mut request_body = vec![0u8; length];
                socket.read_exact(&mut request_body).unwrap();
                seen.push(head.lines().next().unwrap_or_default().to_string());
                let response = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
                    body.len()
                );
                socket.write_all(response.as_bytes()).unwrap();
            }
            listener.set_nonblocking(true).unwrap();
            let extra = usize::from(listener.accept().is_ok());
            (seen, 1 + extra)
        });
        (port, handle)
    }

    #[test]
    fn verified_shutdown_sends_the_secret_only_on_the_connection_that_proved_the_install() {
        let liveness = Box::leak(
            format!(r#"{{"status":"alive","service":"Unsloth UI Backend","studio_root_id":"{ROOT_ID}"}}"#)
                .into_boxed_str(),
        );
        let (port, server) = keep_alive_server(vec![
            liveness,
            r#"{"access_token":"session-token"}"#,
            r#"{"status":"shutting_down"}"#,
        ]);

        assert_eq!(
            verified_port_http_shutdown_with(port, ROOT_ID, "desktop-secret"),
            Ok(())
        );
        let (seen, connections) = server.join().unwrap();
        assert_eq!(
            seen,
            vec![
                "GET /api/liveness HTTP/1.1",
                "POST /api/auth/desktop-login HTTP/1.1",
                "POST /api/shutdown HTTP/1.1",
            ]
        );
        assert_eq!(connections, 1);
    }

    #[test]
    fn verified_shutdown_sends_no_login_to_another_install() {
        let (port, server) = keep_alive_server(vec![
            r#"{"status":"alive","service":"Unsloth UI Backend","studio_root_id":"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"}"#,
            r#"{"access_token":"session-token"}"#,
        ]);

        assert!(verified_port_http_shutdown_with(port, ROOT_ID, "desktop-secret").is_err());
        let (seen, _) = server.join().unwrap();
        assert_eq!(seen, vec!["GET /api/liveness HTTP/1.1"]);
    }

    #[test]
    fn verified_shutdown_sends_no_login_to_a_desktop_owned_backend() {
        let liveness = Box::leak(
            format!(
                r#"{{"status":"alive","service":"Unsloth UI Backend","studio_root_id":"{ROOT_ID}","desktop_owner":{{"kind":"tauri","token_sha256":"abc"}}}}"#
            )
            .into_boxed_str(),
        );
        let (port, server) =
            keep_alive_server(vec![liveness, r#"{"access_token":"session-token"}"#]);

        assert!(verified_port_http_shutdown_with(port, ROOT_ID, "desktop-secret").is_err());
        let (seen, _) = server.join().unwrap();
        assert_eq!(seen, vec!["GET /api/liveness HTTP/1.1"]);
    }

    #[test]
    fn only_a_refusal_proves_a_port_free() {
        let closed = {
            let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
            listener.local_addr().unwrap().port()
        };
        let budget = PORT_REFUSAL_BUDGET;
        assert!(port_refuses_connections_blocking(closed, budget));

        let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let open = listener.local_addr().unwrap().port();
        assert!(!port_refuses_connections_blocking(open, budget));
    }

    #[test]
    fn a_connect_that_times_out_is_not_a_free_port() {
        use std::io::{Error, ErrorKind};
        let failed = |kind: ErrorKind| connect_was_refused::<()>(&Err(Error::from(kind)));
        assert!(failed(ErrorKind::ConnectionRefused));
        assert!(!failed(ErrorKind::TimedOut));
        assert!(!failed(ErrorKind::WouldBlock));
        assert!(!failed(ErrorKind::ConnectionReset));
    }
}
