use crate::diagnostics::{self, DiagnosticsState};
use crate::process::BackendState;
use log::{info, warn};
use reqwest::Client;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::time::Duration;

static DESKTOP_AUTH_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

#[derive(Debug, Serialize, Deserialize)]
#[serde(untagged)]
pub enum DesktopAuthResponse {
    LoginRequired {
        login_required: LoginRequired,
        login_mode: MultiLoginMode,
    },
    Tokens {
        access_token: String,
        refresh_token: String,
    },
    // Built here, never parsed from the backend.
    SignedOut {
        signed_out: LoginRequired,
    },
}

// Literal values keep malformed successful responses from becoming a session.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(try_from = "bool", into = "bool")]
pub struct LoginRequired;

impl TryFrom<bool> for LoginRequired {
    type Error = &'static str;

    fn try_from(value: bool) -> Result<Self, Self::Error> {
        if value {
            Ok(Self)
        } else {
            Err("login_required must be true")
        }
    }
}

impl From<LoginRequired> for bool {
    fn from(_: LoginRequired) -> Self {
        true
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum MultiLoginMode {
    #[serde(rename = "multi")]
    Multi,
}

#[derive(Debug, Serialize, Deserialize)]
struct DesktopAuthRequest {
    secret: String,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum PortSource {
    Cached,
    Discovered,
}

#[derive(Clone, Copy, Debug)]
struct BackendPort {
    port: u16,
    source: PortSource,
}

#[derive(Debug)]
enum AuthError {
    Connectivity(String),
    StaleResponder(String),
    Failed(String),
}

impl AuthError {
    fn message(self) -> String {
        match self {
            Self::Connectivity(message) | Self::StaleResponder(message) | Self::Failed(message) => {
                message
            }
        }
    }
}

fn auth_secret_path(home: &Path, filename: &str) -> PathBuf {
    crate::studio_home::studio_root_for_home(home)
        .join("auth")
        .join(filename)
}

fn auth_url(port: u16, route: &str) -> String {
    format!("http://127.0.0.1:{port}/api/auth/{route}")
}

fn home_dir() -> Result<PathBuf, String> {
    dirs::home_dir().ok_or_else(|| "Could not determine home directory".to_string())
}

fn desktop_secret_path() -> Result<PathBuf, String> {
    Ok(auth_secret_path(&home_dir()?, ".desktop_secret"))
}

// A file, not webview storage: WebView2 commits localStorage lazily, so a quit soon after Log out lost it.
fn signed_out_marker_path() -> Result<PathBuf, String> {
    Ok(auth_secret_path(&home_dir()?, ".desktop_signed_out"))
}

fn set_signed_out(path: &Path, signed_out: bool) -> Result<(), String> {
    let result = if signed_out {
        path.parent()
            .map_or(Ok(()), std::fs::create_dir_all)
            .and_then(|()| std::fs::write(path, b"1"))
    } else {
        match std::fs::remove_file(path) {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
            other => other,
        }
    };
    result.map_err(|e| format!("Could not record the desktop sign-out: {}", e))
}

fn signed_out_response(marker: &Path) -> Option<DesktopAuthResponse> {
    marker.exists().then_some(DesktopAuthResponse::SignedOut {
        signed_out: LoginRequired,
    })
}

#[tauri::command]
pub async fn desktop_mark_signed_out() -> Result<(), String> {
    // Under the auth lock, so no exchange already past the marker check can land after this returns.
    let _auth_guard = DESKTOP_AUTH_LOCK.lock().await;
    set_signed_out(&signed_out_marker_path()?, true)
}

#[tauri::command]
pub async fn desktop_clear_signed_out() -> Result<(), String> {
    let _auth_guard = DESKTOP_AUTH_LOCK.lock().await;
    set_signed_out(&signed_out_marker_path()?, false)
}

fn read_secret_if_exists(path: &Path) -> Result<Option<String>, String> {
    match std::fs::read_to_string(path) {
        Ok(s) => Ok(Some(s.trim().to_string())),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => {
            warn!(
                "Desktop auth: ignoring unreadable auth secret at {}: {}",
                path.display(),
                e
            );
            Ok(None)
        }
    }
}

fn backend_gone(port: u16) -> String {
    format!("Port {port} no longer serves the Unsloth server this app was connected to. Retry to connect again.")
}

/// `window_port` is where the window sends its requests, so signing in anywhere else would not help it.
async fn current_backend_port(
    state: &BackendState,
    window_port: Option<u16>,
) -> Result<BackendPort, String> {
    if let Some(adopted) =
        crate::process::owned_backend_snapshot(state)?.filter(|snapshot| snapshot.is_adopted)
    {
        // It can be gone too, and this app has no child process to tell it by.
        let probe = crate::desktop_backend_owner::probe_owned_backend_state_with_timeout(
            adopted.owner,
            adopted.port,
            false,
            SIGN_IN_TIMEOUT,
        )
        .await;
        return match (probe, adopted.port) {
            (crate::desktop_backend_owner::OwnedBackendProbe::Verified(verified), _) => {
                Ok(BackendPort {
                    port: verified.port,
                    source: PortSource::Cached,
                })
            }
            // "Not ready" makes the window retry forever without a word.
            (_, Some(gone)) => Err(backend_gone(gone)),
            _ => Err("Backend is not ready".to_string()),
        };
    }

    let (cached_port, known_port) = {
        let proc = state.lock().map_err(|e| e.to_string())?;
        if let Some(port) = proc.owned_backend_port() {
            return Ok(BackendPort {
                port,
                source: PortSource::Cached,
            });
        }
        if proc.has_owned_backend() {
            (None, None)
        } else {
            (proc.port, window_port.or(proc.port))
        }
    };

    let mut found = None;
    if let Some(port) = known_port {
        // That server can be gone and another install's on its port: ask before the secret goes there.
        if crate::preflight::attachable_backend_on(port, SIGN_IN_TIMEOUT).await {
            if cached_port == known_port {
                return Ok(BackendPort {
                    port,
                    source: PortSource::Cached,
                });
            }
            found = known_port;
        }
    }

    if state
        .lock()
        .map(|proc| proc.has_owned_backend())
        .map_err(|e| e.to_string())?
    {
        return Err("Backend is not ready".to_string());
    }

    if found.is_none() {
        found = discover_compatible_backend_port().await;
    }
    let port = match (found, known_port) {
        (Some(port), _) if window_port.is_none_or(|window| window == port) => port,
        (found, Some(gone)) if found.or(cached_port).is_some() => return Err(backend_gone(gone)),
        _ => return Err("Backend is not ready".to_string()),
    };

    {
        let mut proc = state.lock().map_err(|e| e.to_string())?;
        if proc.port == cached_port {
            proc.port = Some(port);
        }
    }

    Ok(BackendPort {
        port,
        source: PortSource::Discovered,
    })
}

async fn discover_compatible_backend_port() -> Option<u16> {
    crate::preflight::attached_backend_port().await
}

fn update_backend_port(state: &BackendState, port: u16) -> Result<(), String> {
    let mut proc = state.lock().map_err(|e| e.to_string())?;
    proc.port = Some(port);
    Ok(())
}

fn classify_auth_send_error(error: reqwest::Error) -> AuthError {
    let message = format!("Desktop auth failed: {}", error);
    if error.is_connect() || error.is_timeout() {
        AuthError::Connectivity(message)
    } else {
        AuthError::Failed(message)
    }
}

// Long enough for a backend still importing its ML stack at startup.
const SIGN_IN_TIMEOUT: Duration = Duration::from_secs(30);

fn desktop_auth_client() -> Result<Client, reqwest::Error> {
    crate::loopback_http::client(SIGN_IN_TIMEOUT)
}

fn should_retry_with_discovered_port(source: PortSource, error: &AuthError) -> bool {
    matches!(
        (source, error),
        (
            PortSource::Cached,
            AuthError::Connectivity(_) | AuthError::StaleResponder(_)
        )
    )
}

fn can_retry_on_discovered_port(state: &BackendState, source: PortSource) -> Result<bool, String> {
    if source != PortSource::Cached {
        return Ok(false);
    }
    state
        .lock()
        .map(|proc| !proc.has_owned_backend())
        .map_err(|e| e.to_string())
}

async fn exchange_desktop_secret(
    client: &Client,
    port: u16,
    secret: &str,
) -> Result<Option<DesktopAuthResponse>, AuthError> {
    let response = client
        .post(auth_url(port, "desktop-login"))
        .json(&DesktopAuthRequest {
            secret: secret.to_string(),
        })
        .send()
        .await
        .map_err(classify_auth_send_error)?;

    if response.status() == reqwest::StatusCode::NOT_FOUND {
        return Err(AuthError::StaleResponder(
            "Running Unsloth backend is too old for this desktop app. Update that backend and restart."
                .to_string(),
        ));
    }
    if response.status() == reqwest::StatusCode::UNAUTHORIZED {
        return Ok(None);
    }
    if !response.status().is_success() {
        return Err(AuthError::StaleResponder("Desktop auth failed".to_string()));
    }

    response
        .json::<DesktopAuthResponse>()
        .await
        .map(Some)
        .map_err(|e| AuthError::Failed(format!("Desktop auth failed: {}", e)))
}

const PROVISION_GATE_WAIT: std::time::Duration = std::time::Duration::from_secs(20);

async fn provision_desktop_auth() -> Result<(), String> {
    let bin = crate::process::resolve_backend_binary()?;
    let mut cmd = crate::process::build_managed_cli_command_tokio(
        &bin,
        &["studio", "provision-desktop-auth"],
    )
    .map_err(|e| format!("Desktop auth provisioning failed: {}", e))?;
    cmd.stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::piped());
    crate::process::apply_managed_cli_context_tokio(&mut cmd)
        .map_err(|error| format!("Desktop auth provisioning failed: {}", error))?;
    #[cfg(target_os = "linux")]
    crate::process::scrub_appimage_python_env_tokio(&mut cmd);

    // Drop inherited roots so provisioning writes where the Rust auth code reads.
    cmd.env_remove("UNSLOTH_STUDIO_HOME");
    cmd.env_remove("STUDIO_HOME");
    if let Some(root) = crate::studio_home::chosen_root() {
        cmd.env(crate::studio_home::STUDIO_HOME_ENV, root);
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(crate::process::CREATE_NO_WINDOW);
    }

    let child = crate::process::retry_while_runtime_gate_busy(PROVISION_GATE_WAIT, || {
        crate::process::with_studio_runtime_launch_guard(|| {
            cmd.spawn().map_err(|error| error.to_string())
        })
    })
    .await
    .map_err(|e| format!("Desktop auth provisioning failed: {}", e))?;
    let output = tokio::time::timeout(std::time::Duration::from_secs(30), child.wait_with_output())
        .await
        .map_err(|_| "Desktop auth provisioning timed out after 30s".to_string())?
        .map_err(|e| format!("Desktop auth provisioning failed: {}", e))?;
    if output.status.success() {
        return Ok(());
    }
    let stderr = String::from_utf8_lossy(&output.stderr);
    Err(format!(
        "Desktop auth provisioning failed: {}",
        stderr.trim()
    ))
}

async fn retry_on_discovered_port(
    client: &Client,
    state: &BackendState,
    previous: BackendPort,
    secret: &str,
) -> Result<Option<(Option<DesktopAuthResponse>, BackendPort)>, String> {
    if !can_retry_on_discovered_port(state, previous.source)? {
        return Ok(None);
    }
    let Some(port) = discover_compatible_backend_port().await else {
        return Ok(None);
    };
    if port == previous.port {
        return Ok(None);
    }

    update_backend_port(state, port)?;
    let backend = BackendPort {
        port,
        source: PortSource::Discovered,
    };
    exchange_desktop_secret(client, port, secret)
        .await
        .map(|tokens| Some((tokens, backend)))
        .map_err(AuthError::message)
}

async fn authenticate_with_stale_port_retry(
    client: &Client,
    state: &BackendState,
    backend: BackendPort,
    secret: &str,
) -> Result<(Option<DesktopAuthResponse>, BackendPort), String> {
    match exchange_desktop_secret(client, backend.port, secret).await {
        Ok(Some(tokens)) => Ok((Some(tokens), backend)),
        Ok(None) => {
            // 401: the secret is stale. Keep this backend so the retry provisions a secret for it.
            Ok((None, backend))
        }
        Err(error) if should_retry_with_discovered_port(backend.source, &error) => {
            if let Some(retried) = retry_on_discovered_port(client, state, backend, secret).await? {
                return Ok(retried);
            }
            Err(error.message())
        }
        Err(error) => Err(error.message()),
    }
}

#[tauri::command]
pub async fn desktop_auth(
    state: tauri::State<'_, BackendState>,
    diagnostics: tauri::State<'_, DiagnosticsState>,
    port: Option<u16>,
) -> Result<DesktopAuthResponse, String> {
    let result = desktop_auth_inner(&state, diagnostics.inner(), port).await;
    if let Err(message) = &result {
        let port = state.lock().ok().and_then(|proc| proc.port);
        diagnostics::record_auth_failure(&diagnostics, "desktop_auth", port, message);
    }
    result
}

async fn desktop_auth_inner(
    state: &BackendState,
    diagnostics: &DiagnosticsState,
    window_port: Option<u16>,
) -> Result<DesktopAuthResponse, String> {
    let _auth_guard = DESKTOP_AUTH_LOCK.lock().await;
    if let Some(signed_out) = signed_out_response(&signed_out_marker_path()?) {
        return Ok(signed_out);
    }
    let mut backend = current_backend_port(state, window_port).await?;
    if backend.source == PortSource::Discovered {
        diagnostics::record_attached_external_backend(diagnostics, backend.port);
    }
    let client = desktop_auth_client().map_err(|e| format!("Desktop auth failed: {}", e))?;

    for attempt in 0..2 {
        if attempt == 1 {
            info!("Desktop auth: provisioning local desktop secret");
            provision_desktop_auth().await?;
            // That can take a while, and another server can be on the port by now.
            backend = current_backend_port(state, Some(backend.port)).await?;
        }

        let path = desktop_secret_path()?;
        let Some(secret) = read_secret_if_exists(&path)? else {
            continue;
        };

        info!("Desktop auth: exchanging desktop secret");
        let (tokens, resolved_backend) =
            authenticate_with_stale_port_retry(&client, state, backend, &secret).await?;
        backend = resolved_backend;
        if backend.source == PortSource::Discovered {
            diagnostics::record_attached_external_backend(diagnostics, backend.port);
        }
        if let Some(tokens) = tokens {
            if let Ok(mut refused) = PATH_KEY_REFUSED_AT.lock() {
                *refused = None;
            }
            return Ok(tokens);
        }
    }

    Err(
        "Desktop auth failed. Update or repair the managed Unsloth install, then restart Unsloth."
            .to_string(),
    )
}

#[derive(Deserialize)]
struct PathKeyResponse {
    key: String,
}

// The window asks every few seconds, and each refusal counts against the sign-in attempts the server allows.
const PATH_KEY_RETRY: Duration = Duration::from_secs(5 * 60);
static PATH_KEY_REFUSED_AT: std::sync::Mutex<Option<std::time::Instant>> =
    std::sync::Mutex::new(None);

/// The key the live server checks file and folder grants with. One this process started was given
/// `own_key`; any other is asked each time, so a restarted server is never signed for with its old key.
pub(crate) async fn path_lease_key(
    state: &BackendState,
    own_key: &[u8],
    window_port: Option<u16>,
) -> Result<Vec<u8>, String> {
    let started_here = |state: &BackendState| {
        crate::process::owned_backend_snapshot(state)
            .map(|snapshot| snapshot.is_some_and(|snapshot| !snapshot.is_adopted))
    };
    if started_here(state)? {
        return Ok(own_key.to_vec());
    }
    let _auth_guard = DESKTOP_AUTH_LOCK.lock().await;
    if signed_out_marker_path()?.exists() {
        return Err("Sign in to use local files.".to_string());
    }
    let backend = current_backend_port(state, window_port).await?;
    if started_here(state)? {
        return Ok(own_key.to_vec());
    }
    if PATH_KEY_REFUSED_AT
        .lock()
        .is_ok_and(|at| at.is_some_and(|at| at.elapsed() < PATH_KEY_RETRY))
    {
        return Err(path_key_error("sign in again"));
    }
    let key = path_key_from(state, backend.port).await?;
    if key.is_none() {
        if let Ok(mut refused) = PATH_KEY_REFUSED_AT.lock() {
            *refused = Some(std::time::Instant::now());
        }
    }
    key.ok_or_else(|| path_key_error("sign in again"))
}

fn path_key_error(reason: impl std::fmt::Display) -> String {
    format!("The running Unsloth server did not allow local files: {reason}")
}

/// `None`: refused even with a new secret. A password change retires the secret, and a password sign-in makes no new one.
async fn path_key_from(state: &BackendState, mut port: u16) -> Result<Option<Vec<u8>>, String> {
    for attempt in 0..2 {
        if attempt == 1 {
            info!("Desktop auth: provisioning local desktop secret for file access");
            if let Err(error) = provision_desktop_auth().await {
                warn!("{error}");
                return Ok(None);
            }
            port = current_backend_port(state, Some(port)).await?.port;
        }
        let Some(secret) = read_secret_if_exists(&desktop_secret_path()?)? else {
            continue;
        };
        if let Some(key) = request_path_key(port, &secret).await? {
            return Ok(Some(key));
        }
    }
    Ok(None)
}

/// `None`: the server refused the secret.
async fn request_path_key(port: u16, secret: &str) -> Result<Option<Vec<u8>>, String> {
    let response = desktop_auth_client()
        .map_err(path_key_error)?
        .post(auth_url(port, "desktop-path-key"))
        .json(&DesktopAuthRequest {
            secret: secret.to_string(),
        })
        .send()
        .await
        .map_err(path_key_error)?;
    if response.status() == reqwest::StatusCode::UNAUTHORIZED {
        return Ok(None);
    }
    if !response.status().is_success() {
        return Err(path_key_error(response.status()));
    }
    let body: PathKeyResponse = response.json().await.map_err(path_key_error)?;
    crate::native_backend_lease::decode_secret(&body.key)
        .map(Some)
        .ok_or_else(|| path_key_error("invalid key"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    async fn login_server(status: &str) -> u16 {
        login_server_with_body(status, "").await
    }

    async fn login_server_with_body(status: &str, body: &str) -> u16 {
        delayed_login_server(status, body, Duration::ZERO).await
    }

    async fn delayed_login_server(status: &str, body: &str, delay: Duration) -> u16 {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let status = status.to_string();
        let body = body.to_string();

        tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let mut buffer = [0; 1024];
            let _ = stream.read(&mut buffer).await.unwrap();
            tokio::time::sleep(delay).await;
            let response = format!(
                "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            stream.write_all(response.as_bytes()).await.unwrap();
        });

        port
    }

    const ROOT_ID: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    #[cfg(unix)]
    const OTHER_ID: &str = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";

    /// Runs `body` in a child process whose HOME holds a ROOT_ID install, isolating HOME and port from other tests.
    #[cfg(unix)]
    fn with_install_home(test_name: &str, body: impl FnOnce(&Path)) {
        const CHILD_ENV: &str = "UNSLOTH_TEST_ATTACH_CHILD";
        if let Some(home) = std::env::var_os(CHILD_ENV).map(PathBuf::from) {
            let id = install_id_path(&home);
            std::fs::create_dir_all(id.parent().unwrap()).unwrap();
            std::fs::write(id, ROOT_ID).unwrap();
            body(&home);
            println!("{CHILD_ENV} ran");
            return;
        }
        let home = tempfile::tempdir().unwrap();
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", test_name, "--nocapture"])
            .env(CHILD_ENV, home.path())
            .env("HOME", home.path())
            .env_remove(crate::desktop_port::PORT_ENV)
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success() && stdout.contains("UNSLOTH_TEST_ATTACH_CHILD ran"),
            "{stdout}{}",
            String::from_utf8_lossy(&output.stderr)
        );
    }

    #[cfg(unix)]
    fn install_id_path(home: &Path) -> PathBuf {
        home.join(".unsloth/studio/share/studio_install_id")
    }

    /// An Unsloth server of install `root_id`; the count is of the requests its login route got.
    #[cfg(unix)]
    async fn unsloth_server(
        root_id: &'static str,
        login: &'static str,
    ) -> (u16, std::sync::Arc<std::sync::atomic::AtomicUsize>) {
        let (listener, port) = loop {
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let port = listener.local_addr().unwrap().port();
            if crate::desktop_port::is_allowed(port) {
                break (listener, port);
            }
        };
        let logins = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let counted = logins.clone();
        tokio::spawn(async move {
            loop {
                let (mut stream, _) = listener.accept().await.unwrap();
                let mut buffer = [0; 2048];
                let n = stream.read(&mut buffer).await.unwrap();
                let (status, body) = if buffer[..n].starts_with(b"GET /api/health ") {
                    (
                        "200 OK",
                        format!(
                            r#"{{"status":"healthy","service":"Unsloth UI Backend","desktop_protocol_version":1,"desktop_manageability_version":2,"supports_desktop_auth":true,"supports_desktop_backend_ownership":true,"studio_root_id":"{root_id}"}}"#
                        ),
                    )
                } else {
                    counted.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    (login, String::new())
                };
                let response = format!(
                    "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                stream.write_all(response.as_bytes()).await.unwrap();
            }
        });
        (port, logins)
    }

    #[cfg(unix)]
    #[test]
    fn attaching_to_a_terminal_server_never_starts_the_cli() {
        use std::os::unix::fs::PermissionsExt;
        use std::sync::atomic::Ordering;

        const NAME: &str =
            "desktop_auth::tests::attaching_to_a_terminal_server_never_starts_the_cli";
        with_install_home(NAME, |home| {
            let bin = home.join(".unsloth/studio/unsloth_studio/bin/unsloth");
            std::fs::create_dir_all(bin.parent().unwrap()).unwrap();
            std::fs::write(
                &bin,
                "#!/bin/sh\nprintf '%s\\n' \"$*\" >> \"$0.calls\"\nexit 1\n",
            )
            .unwrap();
            std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).unwrap();
            let cli_calls =
                || std::fs::read_to_string(bin.with_extension("calls")).unwrap_or_default();

            tokio::runtime::Runtime::new().unwrap().block_on(async {
                let (port, logins) = unsloth_server(ROOT_ID, "401 Unauthorized").await;
                std::env::set_var(crate::desktop_port::PORT_ENV, port.to_string());

                assert_eq!(discover_compatible_backend_port().await, Some(port));
                assert_eq!(cli_calls(), "", "attaching started the managed CLI");
                // Asked again each time: neither the login route nor the install id is remembered.
                assert_eq!(discover_compatible_backend_port().await, Some(port));
                assert_eq!(logins.load(Ordering::SeqCst), 2);
                std::fs::write(install_id_path(home), OTHER_ID).unwrap();
                assert_eq!(discover_compatible_backend_port().await, None);
                assert_eq!(logins.load(Ordering::SeqCst), 2);
                assert_eq!(cli_calls(), "");
            });
        });
    }

    #[cfg(unix)]
    #[test]
    fn a_remembered_port_that_another_install_took_never_gets_the_secret() {
        use std::sync::atomic::Ordering;

        const NAME: &str =
            "desktop_auth::tests::a_remembered_port_that_another_install_took_never_gets_the_secret";
        with_install_home(NAME, |home| {
            tokio::runtime::Runtime::new().unwrap().block_on(async {
                let (own, _) = unsloth_server(ROOT_ID, "401 Unauthorized").await;
                let (foreign, foreign_logins) = unsloth_server(OTHER_ID, "200 OK").await;
                std::env::set_var(crate::desktop_port::PORT_ENV, own.to_string());
                let state = crate::process::new_backend_state();

                state.lock().unwrap().port = Some(foreign);
                let found = current_backend_port(&state, None).await.unwrap();
                assert_eq!((found.port, found.source), (own, PortSource::Discovered));
                assert_eq!(state.lock().unwrap().port, Some(own));

                let kept = current_backend_port(&state, None).await.unwrap();
                assert_eq!((kept.port, kept.source), (own, PortSource::Cached));

                // The window still talks to the lost port: signing in on the new one would leave it there.
                state.lock().unwrap().port = Some(foreign);
                let error = current_backend_port(&state, Some(foreign))
                    .await
                    .unwrap_err();
                assert!(
                    error.contains(&format!("Port {foreign} no longer serves")),
                    "{error}"
                );
                // Retry moves the window first, and the port remembered from before does not matter.
                let moved = current_backend_port(&state, Some(own)).await.unwrap();
                assert_eq!((moved.port, moved.source), (own, PortSource::Discovered));
                assert_eq!(state.lock().unwrap().port, Some(own));

                // No server of this install left: an error the window shows, not a silent wait.
                state.lock().unwrap().port = Some(foreign);
                std::fs::write(install_id_path(home), "c".repeat(64)).unwrap();
                let error = current_backend_port(&state, None).await.unwrap_err();
                assert!(
                    error.contains(&format!("Port {foreign} no longer serves")),
                    "{error}"
                );
                assert_eq!(foreign_logins.load(Ordering::SeqCst), 0);
            });
        });
    }

    #[cfg(unix)]
    #[test]
    fn a_server_started_elsewhere_is_asked_for_its_key_each_time() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        const NAME: &str =
            "desktop_auth::tests::a_server_started_elsewhere_is_asked_for_its_key_each_time";
        with_install_home(NAME, |home| {
            use std::os::unix::fs::PermissionsExt;
            // Stands in for the managed CLI: writes the secret in `next-secret`, and `next-id` makes the running server another install's.
            let bin = home.join(".unsloth/studio/unsloth_studio/bin/unsloth");
            std::fs::create_dir_all(bin.parent().unwrap()).unwrap();
            std::fs::write(
                &bin,
                format!(
                    "#!/bin/sh\necho x >> '{0}/calls'\ncp '{0}/next-secret' '{1}'\n[ ! -e '{0}/next-id' ] || mv '{0}/next-id' '{2}'\n",
                    home.display(),
                    auth_secret_path(home, ".desktop_secret").display(),
                    install_id_path(home).display()
                ),
            )
            .unwrap();
            std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).unwrap();
            let provisioned = || {
                std::fs::read_to_string(home.join("calls"))
                    .unwrap_or_default()
                    .lines()
                    .count()
            };

            tokio::runtime::Runtime::new().unwrap().block_on(async {
                let own_key = [7u8; 32];
                let state = crate::process::new_backend_state();
                let (listener, port) = loop {
                    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
                    let port = listener.local_addr().unwrap().port();
                    if crate::desktop_port::is_allowed(port) {
                        break (listener, port);
                    }
                };
                std::env::set_var(crate::desktop_port::PORT_ENV, port.to_string());
                state.lock().unwrap().port = Some(port);
                let asked = std::sync::Arc::new(AtomicUsize::new(0));
                let counted = asked.clone();
                let logins = std::sync::Arc::new(AtomicUsize::new(0));
                let counted_logins = logins.clone();
                let owner_token = std::sync::Arc::new(std::sync::Mutex::new("owner-token"));
                let served_token = owner_token.clone();
                tokio::spawn(async move {
                    loop {
                        let (mut stream, _) = listener.accept().await.unwrap();
                        let mut buffer = [0; 2048];
                        let n = stream.read(&mut buffer).await.unwrap();
                        let token = crate::desktop_backend_owner::token_sha256(*served_token.lock().unwrap());
                        let request = String::from_utf8_lossy(&buffer[..n]).to_string();
                        let owner = format!(r#","desktop_owner":{{"kind":"tauri","token_sha256":"{token}"}}"#);
                        let liveness = request.starts_with("GET /api/liveness ");
                        let owner = if liveness { owner.as_str() } else { "" };
                        let (status, body) = if liveness || request.starts_with("GET /api/health ") {
                            ("200 OK", format!(
                                r#"{{"status":"healthy","service":"Unsloth UI Backend","desktop_protocol_version":1,"desktop_manageability_version":2,"supports_desktop_auth":true,"supports_desktop_backend_ownership":true,"studio_root_id":"{ROOT_ID}"{owner}}}"#
                            ))
                        } else if request.starts_with("POST /api/auth/desktop-path-key ") {
                            let count = counted.fetch_add(1, Ordering::SeqCst) as u8;
                            if request.contains("stale-secret") {
                                ("401 Unauthorized", String::new())
                            } else {
                                let key = crate::native_backend_lease::encode_secret_env(&[count; 32]);
                                ("200 OK", format!(r#"{{"key":"{key}"}}"#))
                            }
                        } else if request.starts_with("POST /api/auth/desktop-login ")
                            && request.contains("good-secret")
                        {
                            counted_logins.fetch_add(1, Ordering::SeqCst);
                            ("200 OK", r#"{"access_token":"a","refresh_token":"r"}"#.to_string())
                        } else {
                            ("401 Unauthorized", String::new())
                        };
                        let response = format!(
                            "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                            body.len()
                        );
                        stream.write_all(response.as_bytes()).await.unwrap();
                    }
                });
                let ask = || path_lease_key(&state, &own_key, Some(port));

                let secret = auth_secret_path(home, ".desktop_secret");
                std::fs::create_dir_all(secret.parent().unwrap()).unwrap();
                std::fs::write(&secret, "good-secret").unwrap();
                let marker = auth_secret_path(home, ".desktop_signed_out");
                std::fs::write(&marker, "1").unwrap();
                assert!(ask().await.is_err(), "signed out");
                assert_eq!(asked.load(Ordering::SeqCst), 0);
                std::fs::remove_file(&marker).unwrap();

                assert_eq!(ask().await.unwrap(), [0u8; 32]);
                assert_eq!(ask().await.unwrap(), [1u8; 32]);

                // An adopted survivor was given the key of the app that started it.
                let owner =
                    crate::desktop_backend_owner::test_owner_state(ROOT_ID, "owner-token", port);
                state.lock().unwrap().owned = Some(
                    crate::process::OwnedBackendHandle::adopted(owner, port, 2, 3),
                );
                assert_eq!(ask().await.unwrap(), [2u8; 32]);
                *owner_token.lock().unwrap() = "another-server";
                assert!(ask().await.is_err(), "another server took the adopted port");
                assert_eq!(asked.load(Ordering::SeqCst), 3);
                let diagnostics = diagnostics::new_diagnostics_state();
                let sign_in = || desktop_auth_inner(&state, &diagnostics, Some(port));
                let error = sign_in().await.unwrap_err();
                assert!(error.contains("no longer serves"), "the window must show it: {error}");
                state.lock().unwrap().owned = None;
                assert_eq!(provisioned(), 0);

                // A password change retired the secret: one new one is made.
                std::fs::write(&secret, "stale-secret").unwrap();
                std::fs::write(home.join("next-secret"), "good-secret").unwrap();
                assert_eq!(ask().await.unwrap(), [4u8; 32]);
                assert_eq!((asked.load(Ordering::SeqCst), provisioned()), (5, 1));

                // Refused even then: the readiness poll must not spend the sign-in attempts.
                std::fs::write(&secret, "stale-secret").unwrap();
                std::fs::write(home.join("next-secret"), "stale-secret").unwrap();
                for _ in 0..3 {
                    assert!(ask().await.is_err());
                }
                assert_eq!((asked.load(Ordering::SeqCst), provisioned()), (7, 2));

                // Another server takes the port while the new secret is made: it gets neither request.
                *PATH_KEY_REFUSED_AT.lock().unwrap() = None;
                std::fs::write(home.join("next-secret"), "good-secret").unwrap();
                let swap_server = || {
                    std::fs::write(&secret, "stale-secret").unwrap();
                    std::fs::write(install_id_path(home), ROOT_ID).unwrap();
                    std::fs::write(home.join("next-id"), OTHER_ID).unwrap();
                };
                swap_server();
                assert!(ask().await.is_err(), "swapped before the key request");
                assert_eq!((asked.load(Ordering::SeqCst), provisioned()), (8, 3));
                swap_server();
                assert!(sign_in().await.is_err(), "swapped before the sign-in");
                assert_eq!((logins.load(Ordering::SeqCst), provisioned()), (0, 4));

                std::fs::write(install_id_path(home), ROOT_ID).unwrap();
                assert_eq!(ask().await.unwrap(), [8u8; 32]);
                std::fs::write(&secret, "stale-secret").unwrap();
                assert!(sign_in().await.is_ok());
                assert_eq!((logins.load(Ordering::SeqCst), provisioned()), (1, 5));

                std::fs::write(install_id_path(home), OTHER_ID).unwrap();
                assert!(ask().await.is_err(), "another install's server");
                assert_eq!(asked.load(Ordering::SeqCst), 9);
            });
        });
    }

    #[tokio::test]
    async fn desktop_login_waits_for_a_slow_response() {
        let body = r#"{"access_token":"access","refresh_token":"refresh"}"#;
        let port = delayed_login_server("200 OK", body, Duration::from_secs(6)).await;
        let response =
            exchange_desktop_secret(&desktop_auth_client().unwrap(), port, "desktop-secret")
                .await
                .unwrap();
        assert!(matches!(response, Some(DesktopAuthResponse::Tokens { .. })));
    }

    #[tokio::test]
    async fn desktop_login_required_is_a_success_without_tokens() {
        let body = r#"{"login_required":true,"login_mode":"multi"}"#;
        let port = login_server_with_body("200 OK", body).await;
        let response = exchange_desktop_secret(&Client::new(), port, "desktop-secret")
            .await
            .unwrap()
            .unwrap();
        assert!(matches!(response, DesktopAuthResponse::LoginRequired { .. }));
        assert_eq!(serde_json::to_string(&response).unwrap(), body);
    }

    #[tokio::test]
    async fn desktop_single_account_keeps_the_token_response_bytes() {
        let body = r#"{"access_token":"access","refresh_token":"refresh","token_type":"bearer","must_change_password":false}"#;
        let port = login_server_with_body("200 OK", body).await;
        let response = exchange_desktop_secret(&Client::new(), port, "desktop-secret")
            .await
            .unwrap()
            .unwrap();
        assert!(matches!(response, DesktopAuthResponse::Tokens { .. }));
        assert_eq!(
            serde_json::to_string(&response).unwrap(),
            r#"{"access_token":"access","refresh_token":"refresh"}"#
        );
    }

    #[test]
    fn malformed_desktop_success_never_becomes_login_required() {
        for body in [
            r#"{}"#,
            r#"{"login_required":false,"login_mode":"multi"}"#,
            r#"{"login_required":true,"login_mode":"single"}"#,
            r#"{"login_required":true}"#,
            r#"{"access_token":"access"}"#,
        ] {
            assert!(serde_json::from_str::<DesktopAuthResponse>(body).is_err());
        }
    }

    #[test]
    fn retry_discovery_only_for_cached_recoverable_errors() {
        assert!(should_retry_with_discovered_port(
            PortSource::Cached,
            &AuthError::Connectivity("connection refused".to_string())
        ));
        assert!(should_retry_with_discovered_port(
            PortSource::Cached,
            &AuthError::StaleResponder("old responder".to_string())
        ));
        assert!(!should_retry_with_discovered_port(
            PortSource::Discovered,
            &AuthError::Connectivity("connection refused".to_string())
        ));
        assert!(!should_retry_with_discovered_port(
            PortSource::Cached,
            &AuthError::Failed("Desktop auth failed".to_string())
        ));
    }

    #[test]
    fn owned_handle_disables_discovered_auth_retry() {
        const TOKEN: &str = "desktop-owner-token";

        let state = crate::process::new_backend_state();
        assert!(can_retry_on_discovered_port(&state, PortSource::Cached).unwrap());
        assert!(!can_retry_on_discovered_port(&state, PortSource::Discovered).unwrap());

        let owner = crate::desktop_backend_owner::test_owner_state(ROOT_ID, TOKEN, 8890);
        state.lock().unwrap().owned = Some(crate::process::OwnedBackendHandle::adopted(
            owner, 8890, 2, 3,
        ));

        assert!(!can_retry_on_discovered_port(&state, PortSource::Cached).unwrap());
    }

    #[test]
    fn read_secret_handles_missing_trimmed_and_invalid_files() {
        let base =
            std::env::temp_dir().join(format!("unsloth-desktop-secret-{}", std::process::id()));
        let missing = base.with_extension("missing");
        let trimmed = base.with_extension("trimmed");
        let invalid = base.with_extension("invalid");
        let _ = std::fs::remove_file(&missing);
        std::fs::write(&trimmed, "  desktop-secret\n").unwrap();
        std::fs::write(&invalid, [0xff, 0xfe]).unwrap();

        assert_eq!(read_secret_if_exists(&missing).unwrap(), None);
        assert_eq!(
            read_secret_if_exists(&trimmed).unwrap(),
            Some("desktop-secret".to_string())
        );
        assert_eq!(read_secret_if_exists(&invalid).unwrap(), None);
        let _ = std::fs::remove_file(trimmed);
        let _ = std::fs::remove_file(invalid);
    }

    #[tokio::test]
    async fn exchange_desktop_secret_handles_unauthorized_and_not_found() {
        let port = login_server("401 Unauthorized").await;
        let tokens = exchange_desktop_secret(&Client::new(), port, "desktop-stale")
            .await
            .unwrap();
        assert!(tokens.is_none());

        let port = login_server("404 Not Found").await;
        let error = exchange_desktop_secret(&Client::new(), port, "desktop-secret")
            .await
            .unwrap_err()
            .message();
        assert_eq!(
            error,
            "Running Unsloth backend is too old for this desktop app. Update that backend and restart."
        );
    }

    #[test]
    fn signed_out_marker_holds_desktop_auth_until_a_sign_in_clears_it() {
        let dir = tempfile::tempdir().unwrap();
        let marker = dir.path().join("auth").join(".desktop_signed_out");
        assert!(signed_out_response(&marker).is_none());
        set_signed_out(&marker, true).unwrap();
        let response = signed_out_response(&marker).unwrap();
        assert_eq!(
            serde_json::to_string(&response).unwrap(),
            r#"{"signed_out":true}"#
        );
        set_signed_out(&marker, false).unwrap();
        set_signed_out(&marker, false).unwrap();
        assert!(signed_out_response(&marker).is_none());
    }
}
