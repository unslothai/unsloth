mod backend;
pub(crate) mod managed;
mod pid_records;
mod types;
mod version;

use crate::desktop_backend_owner::{
    OwnedBackendProbe, OwnedBackendReadiness, VerifiedOwnedBackend,
};
use backend::probe_existing_backends;
use log::{info, warn};
pub use managed::managed_install_not_ready_reason;
pub(crate) use managed::start_launch_cli_probe;
use managed::probe_managed_install;
use std::path::PathBuf;
use types::{BackendProbe, ManagedProbe};
pub use types::{DesktopPreflightDisposition, DesktopPreflightResult, ExternalBackendConflict};
#[cfg(test)]
pub(crate) use version::DESKTOP_MANAGEABILITY_VERSION;
pub(crate) use version::{
    backend_version_stale_reason, compare_versions, expected_backend_version, parse_version,
    DESKTOP_BACKEND_MANAGEABILITY_VERSION, DESKTOP_PROTOCOL_VERSION,
};

#[cfg(test)]
use backend::{backend_desktop_auth_status, backend_health};
#[cfg(test)]
use managed::{
    begin_launch_cli_probe, install_launch_cli_probe, install_launch_cli_probe_like_setup,
    install_launch_cli_probe_task, launch_cli_probe_task,
};
#[cfg(test)]
use managed::probe_managed_bin;
#[cfg(test)]
use version::{
    backend_version_compatible, backend_version_outdated_reason,
    managed_backend_version_stale_reason, MIN_DESKTOP_BACKEND_VERSION,
};

fn release_auto_repair() -> bool {
    !cfg!(debug_assertions)
}

/// Whether repair cannot reach the managed install (missing profile/path, or env held elsewhere).
fn managed_profile_unreachable(managed: &ManagedProbe) -> bool {
    match managed {
        ManagedProbe::Unavailable { reason } | ManagedProbe::Stale { reason, .. } => {
            managed::blocks_auto_repair(reason)
        }
        ManagedProbe::Ready { .. } | ManagedProbe::Missing => false,
    }
}

fn stale_auto_repair(managed: &ManagedProbe) -> bool {
    release_auto_repair() && !managed_profile_unreachable(managed)
}

/// The unreachable profile wins: the frontend answers every other reason with "update".
fn stale_reason(managed: &ManagedProbe, reason: &str) -> String {
    if managed_profile_unreachable(managed) {
        info!("Desktop preflight: stale backend ({reason}) reported as an unusable managed context");
        return match managed {
            ManagedProbe::Unavailable { reason } | ManagedProbe::Stale { reason, .. } => {
                reason.clone()
            }
            _ => managed::WORKING_DIRECTORY_UNAVAILABLE.to_string(),
        };
    }
    reason.to_string()
}

/// Our running install, update or repair leaves a half-written env; never mutate over it.
pub fn busy_managed_environment(result: DesktopPreflightResult) -> DesktopPreflightResult {
    let disposition = match result.disposition {
        DesktopPreflightDisposition::AttachedReady
        | DesktopPreflightDisposition::OwnedReady
        | DesktopPreflightDisposition::ExternalConflict => return result,
        DesktopPreflightDisposition::OwnedStale => DesktopPreflightDisposition::OwnedStale,
        DesktopPreflightDisposition::NotInstalled
        | DesktopPreflightDisposition::ManagedReady
        | DesktopPreflightDisposition::ManagedStale => DesktopPreflightDisposition::ManagedStale,
    };
    DesktopPreflightResult {
        disposition,
        reason: Some(managed::MANAGED_ENVIRONMENT_UPDATING.to_string()),
        can_auto_repair: false,
        ..result
    }
}

fn managed_bin_for_result(managed: &ManagedProbe) -> Option<PathBuf> {
    match managed {
        ManagedProbe::Ready { bin } | ManagedProbe::Stale { bin, .. } => Some(bin.clone()),
        ManagedProbe::Missing | ManagedProbe::Unavailable { .. } => None,
    }
}

fn choose_preflight(managed: ManagedProbe, backend: BackendProbe) -> DesktopPreflightResult {
    match (backend, managed) {
        (BackendProbe::ExternalConflict { port, reason }, managed) => DesktopPreflightResult {
            disposition: DesktopPreflightDisposition::ExternalConflict,
            reason: Some(reason),
            port: Some(port),
            can_auto_repair: false,
            managed_bin: managed_bin_for_result(&managed),
        },
        (BackendProbe::Ready { port }, managed) => DesktopPreflightResult {
            disposition: DesktopPreflightDisposition::AttachedReady,
            reason: None,
            port: Some(port),
            can_auto_repair: false,
            managed_bin: managed_bin_for_result(&managed),
        },
        (_, managed) => match managed {
            ManagedProbe::Ready { bin } => DesktopPreflightResult {
                disposition: DesktopPreflightDisposition::ManagedReady,
                reason: None,
                port: None,
                can_auto_repair: false,
                managed_bin: Some(bin),
            },
            ManagedProbe::Stale { bin, reason } => DesktopPreflightResult {
                disposition: DesktopPreflightDisposition::ManagedStale,
                can_auto_repair: release_auto_repair() && !managed::blocks_auto_repair(&reason),
                reason: Some(reason),
                port: None,
                managed_bin: Some(bin),
            },
            ManagedProbe::Missing => DesktopPreflightResult {
                disposition: DesktopPreflightDisposition::NotInstalled,
                reason: None,
                port: None,
                can_auto_repair: false,
                managed_bin: None,
            },
            // Not "install Unsloth": the install may exist on an unmounted profile.
            ManagedProbe::Unavailable { reason } => DesktopPreflightResult {
                disposition: DesktopPreflightDisposition::ManagedStale,
                reason: Some(reason),
                port: None,
                can_auto_repair: false,
                managed_bin: None,
            },
        },
    }
}

fn owned_unmanageable_reason(reason: &str) -> String {
    format!("desktop_owned_backend_unmanageable:{reason}")
}

fn choose_owned_preflight(
    managed: &ManagedProbe,
    owned: &VerifiedOwnedBackend,
) -> DesktopPreflightResult {
    match &owned.readiness {
        OwnedBackendReadiness::Ready => DesktopPreflightResult {
            disposition: DesktopPreflightDisposition::OwnedReady,
            reason: None,
            port: Some(owned.port),
            can_auto_repair: false,
            managed_bin: managed_bin_for_result(managed),
        },
        OwnedBackendReadiness::Stale { reason } => DesktopPreflightResult {
            disposition: DesktopPreflightDisposition::OwnedStale,
            reason: Some(stale_reason(managed, reason)),
            port: Some(owned.port),
            can_auto_repair: stale_auto_repair(managed),
            managed_bin: managed_bin_for_result(managed),
        },
    }
}

fn choose_unmanageable_owned_preflight(
    managed: &ManagedProbe,
    port: u16,
    reason: String,
) -> DesktopPreflightResult {
    DesktopPreflightResult {
        disposition: DesktopPreflightDisposition::ExternalConflict,
        reason: Some(owned_unmanageable_reason(&reason)),
        port: Some(port),
        can_auto_repair: false,
        managed_bin: managed_bin_for_result(managed),
    }
}

fn choose_owned_transitional_preflight(
    managed: &ManagedProbe,
    port: Option<u16>,
) -> DesktopPreflightResult {
    DesktopPreflightResult {
        disposition: DesktopPreflightDisposition::ExternalConflict,
        reason: Some("desktop_owned_backend_starting".to_string()),
        port,
        can_auto_repair: false,
        managed_bin: managed_bin_for_result(managed),
    }
}

fn mutation_blocker_from_probe(
    probe: BackendProbe,
    live_local_backend: &dyn Fn(u16) -> Option<u32>,
) -> Option<ExternalBackendConflict> {
    match probe {
        BackendProbe::ExternalConflict { port, reason } => {
            Some(ExternalBackendConflict { port, reason })
        }
        // The per-port record tells an id-less local backend from a forwarded one.
        BackendProbe::Unrelated { port, reason } => match live_local_backend(port) {
            Some(pid) => {
                info!("Desktop preflight: mutation blocked by local backend {pid} on port {port}");
                Some(ExternalBackendConflict { port, reason })
            }
            None => {
                info!("Desktop preflight: mutation may proceed past port {port} ({reason}): no live backend of this install is recorded there");
                None
            }
        },
        BackendProbe::Ready { port } => Some(ExternalBackendConflict {
            port,
            reason: "same_root_external_backend_active".to_string(),
        }),
        _ => None,
    }
}

pub async fn mutation_blocking_backend_ignoring(
    ignored_ports: &[u16],
) -> Option<ExternalBackendConflict> {
    backend::probe_backend_ports(ignored_ports)
        .await
        .into_iter()
        .find_map(|probe| {
            mutation_blocker_from_probe(probe, &pid_records::live_backend_pid_on_port)
        })
}

/// Whether `port` still serves a backend the app would attach to; the probe sends no real secret.
pub async fn attachable_backend_on(port: u16, timeout: std::time::Duration) -> bool {
    matches!(
        backend::probe_backend_port(port, timeout).await,
        BackendProbe::Ready { .. }
    )
}

/// Never starts the managed install's CLI.
pub async fn attached_backend_port() -> Option<u16> {
    match probe_existing_backends(&[]).await {
        BackendProbe::Ready { port } => Some(port),
        _ => None,
    }
}

pub async fn launch_starts_managed_backend() -> bool {
    let (backend, owned) = tokio::join!(
        probe_existing_backends(&[]),
        crate::desktop_backend_owner::probe_verified_owned_backend()
    );
    matches!(backend, BackendProbe::Missing | BackendProbe::Old { .. })
        && !matches!(
            owned,
            Ok(OwnedBackendProbe::Verified(_) | OwnedBackendProbe::Unmanageable { .. })
        )
}

pub async fn desktop_preflight_result_with_state(
    state: &crate::process::BackendState,
) -> Result<(DesktopPreflightResult, Option<(u64, bool)>), String> {
    desktop_preflight_result_for(state, probe_managed_install()).await
}

async fn desktop_preflight_result_for(
    state: &crate::process::BackendState,
    managed: impl std::future::Future<Output = ManagedProbe>,
) -> Result<(DesktopPreflightResult, Option<(u64, bool)>), String> {
    let state_owns_backend = matches!(crate::process::owned_backend_snapshot(state), Ok(Some(_)));
    let (managed, backend, owned) = tokio::join!(
        managed,
        probe_existing_backends(&[]),
        async {
            if state_owns_backend {
                crate::desktop_backend_owner::verified_owned_backend_metadata()
            } else {
                crate::desktop_backend_owner::probe_verified_owned_backend()
                    .await
                    .map(crate::desktop_backend_owner::VerifiedOwnedBackendMetadata::Decided)
            }
        }
    );

    if let Some(snapshot) = crate::process::owned_backend_snapshot(state)? {
        if snapshot.awaiting_window {
            let exited = crate::process::clear_spawned_backend_if_exited(
                state,
                snapshot.generation,
                "the window asked for the launch backend",
            );
            let managed = match managed {
                // A starting backend holds the gate itself.
                ManagedProbe::Stale { bin, reason }
                    if !exited && reason == managed::MANAGED_ENVIRONMENT_BUSY =>
                {
                    ManagedProbe::Ready { bin }
                }
                managed => managed,
            };
            return Ok((choose_preflight(managed, BackendProbe::Missing), None));
        }
        match crate::desktop_backend_owner::probe_owned_backend_state(
            snapshot.owner,
            snapshot.port,
            snapshot.is_adopted,
        )
        .await
        {
            OwnedBackendProbe::Verified(verified) => {
                if snapshot.port.is_none() {
                    crate::process::record_owned_backend_port_if_current(
                        state,
                        snapshot.generation,
                        verified.port,
                    );
                }
                let result = choose_owned_preflight(&managed, &verified);
                let watchdog_generation = if snapshot.is_adopted
                    && result.disposition == DesktopPreflightDisposition::OwnedReady
                {
                    Some((snapshot.generation, false))
                } else {
                    None
                };
                return Ok((result, watchdog_generation));
            }
            OwnedBackendProbe::Unmanageable { port, reason } => {
                return Ok((
                    choose_unmanageable_owned_preflight(&managed, port, reason),
                    None,
                ));
            }
            OwnedBackendProbe::NoMetadata
            | OwnedBackendProbe::RemovedMalformed
            | OwnedBackendProbe::NotVerified { .. } => {
                if snapshot.is_adopted {
                    crate::process::clear_adopted_backend_if_current(
                        state,
                        snapshot.generation,
                        snapshot.port,
                        "state owner probe no longer verifies",
                    );
                    return Ok((choose_preflight(managed, backend), None));
                }
                // A dead child with no stdout EOF would block every launch.
                if crate::process::clear_spawned_backend_if_exited(
                    state,
                    snapshot.generation,
                    "state owner probe no longer verifies",
                ) {
                    return Ok((choose_preflight(managed, backend), None));
                }
                return Ok((
                    choose_owned_transitional_preflight(&managed, snapshot.port),
                    None,
                ));
            }
        }
    }

    let owned = match owned {
        Ok(metadata) => metadata.finish().await,
        Err(error) => Err(error),
    };
    let owned = match owned {
        Ok(owned) => owned,
        Err(error) => {
            warn!(
                "Desktop-owned backend probe failed; continuing without adoption: {}",
                error
            );
            return Ok((choose_preflight(managed, backend), None));
        }
    };

    match owned {
        OwnedBackendProbe::Verified(verified) => {
            let result = choose_owned_preflight(&managed, &verified);
            let adopted = crate::process::adopt_verified_backend(state, verified)?;
            let watchdog_generation =
                if result.disposition == DesktopPreflightDisposition::OwnedReady {
                    Some((adopted.generation, adopted.newly_adopted))
                } else {
                    None
                };
            Ok((result, watchdog_generation))
        }
        OwnedBackendProbe::Unmanageable { port, reason } => Ok((
            choose_unmanageable_owned_preflight(&managed, port, reason),
            None,
        )),
        OwnedBackendProbe::NoMetadata
        | OwnedBackendProbe::RemovedMalformed
        | OwnedBackendProbe::NotVerified { .. } => Ok((choose_preflight(managed, backend), None)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    #[test]
    fn choose_preflight_classifies_core_cases() {
        let bin = || PathBuf::from("/managed/unsloth");
        let ready = || ManagedProbe::Ready { bin: bin() };
        let stale = || ManagedProbe::Stale {
            bin: bin(),
            reason: "old cli".to_string(),
        };
        let old_backend = || BackendProbe::Old {
            port: 8001,
            reason: "missing endpoint".to_string(),
        };
        let cases = [
            (
                stale(),
                BackendProbe::Ready { port: 8000 },
                DesktopPreflightDisposition::AttachedReady,
                Some(8000),
                None,
                false,
                Some(bin()),
            ),
            (
                ready(),
                BackendProbe::Ready { port: 8000 },
                DesktopPreflightDisposition::AttachedReady,
                Some(8000),
                None,
                false,
                Some(bin()),
            ),
            (
                ManagedProbe::Missing,
                BackendProbe::Ready { port: 8000 },
                DesktopPreflightDisposition::AttachedReady,
                Some(8000),
                None,
                false,
                None,
            ),
            (
                ready(),
                old_backend(),
                DesktopPreflightDisposition::ManagedReady,
                None,
                None,
                false,
                Some(bin()),
            ),
            (
                stale(),
                old_backend(),
                DesktopPreflightDisposition::ManagedStale,
                None,
                Some("old cli"),
                release_auto_repair(),
                Some(bin()),
            ),
            (
                ready(),
                BackendProbe::Missing,
                DesktopPreflightDisposition::ManagedReady,
                None,
                None,
                false,
                Some(bin()),
            ),
            (
                stale(),
                BackendProbe::Missing,
                DesktopPreflightDisposition::ManagedStale,
                None,
                Some("old cli"),
                release_auto_repair(),
                Some(bin()),
            ),
            (
                ManagedProbe::Missing,
                BackendProbe::Missing,
                DesktopPreflightDisposition::NotInstalled,
                None,
                None,
                false,
                None,
            ),
            (
                ManagedProbe::Unavailable {
                    reason: managed::WORKING_DIRECTORY_UNAVAILABLE.to_string(),
                },
                BackendProbe::Missing,
                DesktopPreflightDisposition::ManagedStale,
                None,
                Some(managed::WORKING_DIRECTORY_UNAVAILABLE),
                false,
                None,
            ),
        ];

        for (managed, backend, disposition, port, reason, can_auto_repair, managed_bin) in cases {
            let result = choose_preflight(managed, backend);
            assert_eq!(result.disposition, disposition);
            assert_eq!(result.port, port);
            assert_eq!(result.reason.as_deref(), reason);
            assert_eq!(result.can_auto_repair, can_auto_repair);
            assert_eq!(result.managed_bin, managed_bin);
        }
    }

    #[test]
    fn a_busy_environment_never_offers_a_repair_to_a_stale_backend() {
        let bin = PathBuf::from("/managed/unsloth");
        let busy = ManagedProbe::Stale {
            bin: bin.clone(),
            reason: managed::MANAGED_ENVIRONMENT_BUSY.to_string(),
        };

        assert!(managed_profile_unreachable(&busy));
        assert!(!stale_auto_repair(&busy));

        let owned = choose_owned_preflight(
            &busy,
            &VerifiedOwnedBackend {
                owner: crate::desktop_backend_owner::test_owner_state("root", "token", 8000),
                port: 8000,
                backend_pid: 2,
                generation: 3,
                readiness: OwnedBackendReadiness::Stale {
                    reason: "backend_outdated".to_string(),
                },
            },
        );

        for result in [owned, choose_preflight(busy, BackendProbe::Missing)] {
            assert!(!result.can_auto_repair, "{result:?}");
            assert_eq!(
                result.reason.as_deref(),
                Some(managed::MANAGED_ENVIRONMENT_BUSY),
                "{result:?}"
            );
        }
    }

    #[test]
    fn our_own_install_makes_every_managed_probe_wait() {
        let probed = |disposition| DesktopPreflightResult {
            disposition,
            reason: Some("cli_unusable".to_string()),
            port: None,
            can_auto_repair: true,
            managed_bin: Some(PathBuf::from("/managed/unsloth")),
        };

        use DesktopPreflightDisposition as D;
        for (probe, waits_as) in [
            (D::NotInstalled, D::ManagedStale),
            (D::ManagedReady, D::ManagedStale),
            (D::ManagedStale, D::ManagedStale),
            (D::OwnedStale, D::OwnedStale),
        ] {
            let busy = busy_managed_environment(probed(probe));
            assert_eq!(busy.disposition, waits_as);
            assert_eq!(
                busy.reason.as_deref(),
                Some(managed::MANAGED_ENVIRONMENT_UPDATING)
            );
            assert!(!busy.can_auto_repair);
            assert_eq!(busy.managed_bin, Some(PathBuf::from("/managed/unsloth")));
        }

        for disposition in [D::AttachedReady, D::OwnedReady, D::ExternalConflict] {
            let untouched = probed(disposition);
            assert_eq!(busy_managed_environment(untouched.clone()), untouched);
        }
    }

    #[test]
    fn repair_is_withheld_from_stale_backends_on_an_unreachable_profile() {
        let bin = PathBuf::from("/managed/unsloth");
        let unreachable = [
            ManagedProbe::Unavailable {
                reason: managed::WORKING_DIRECTORY_UNAVAILABLE.to_string(),
            },
            ManagedProbe::Stale {
                bin: bin.clone(),
                reason: managed::WORKING_DIRECTORY_UNAVAILABLE.to_string(),
            },
        ];
        let reachable = [
            ManagedProbe::Ready { bin: bin.clone() },
            ManagedProbe::Missing,
            ManagedProbe::Stale {
                bin: bin.clone(),
                reason: "cli_unusable".to_string(),
            },
        ];

        let owned = |managed: &ManagedProbe| {
            choose_owned_preflight(
                managed,
                &VerifiedOwnedBackend {
                    owner: crate::desktop_backend_owner::test_owner_state("root", "token", 8000),
                    port: 8000,
                    backend_pid: 2,
                    generation: 3,
                    readiness: OwnedBackendReadiness::Stale {
                        reason: "backend_outdated".to_string(),
                    },
                },
            )
        };

        for managed in &unreachable {
            assert!(managed_profile_unreachable(managed), "{managed:?}");
            assert!(!stale_auto_repair(managed), "{managed:?}");
            let result = owned(managed);
            assert_eq!(result.disposition, DesktopPreflightDisposition::OwnedStale);
            assert_eq!(result.port, Some(8000));
            assert!(!result.can_auto_repair, "{managed:?}");
            assert_eq!(
                result.reason.as_deref(),
                Some(managed::WORKING_DIRECTORY_UNAVAILABLE),
                "{managed:?}"
            );
        }

        for managed in &reachable {
            assert!(!managed_profile_unreachable(managed), "{managed:?}");
            assert_eq!(stale_auto_repair(managed), release_auto_repair());
            let result = owned(managed);
            assert_eq!(result.can_auto_repair, release_auto_repair(), "{managed:?}");
            assert_eq!(
                result.reason.as_deref(),
                Some("backend_outdated"),
                "{managed:?}"
            );
        }
    }

    #[test]
    fn external_conflict_blocks_managed_flow() {
        let result = choose_preflight(
            ManagedProbe::Ready {
                bin: PathBuf::from("/managed/unsloth"),
            },
            BackendProbe::ExternalConflict {
                port: 8888,
                reason: "same_root_external_backend_active".to_string(),
            },
        );

        assert_eq!(
            result.disposition,
            DesktopPreflightDisposition::ExternalConflict
        );
        assert_eq!(result.port, Some(8888));
        assert_eq!(
            result.reason,
            Some("same_root_external_backend_active".to_string())
        );
        assert!(!result.can_auto_repair);
        assert_eq!(result.managed_bin, Some(PathBuf::from("/managed/unsloth")));
    }

    #[test]
    fn mutation_blocker_blocks_ready_external_backends() {
        assert_eq!(
            mutation_blocker_from_probe(BackendProbe::Ready { port: 8890 }, &|_| None),
            Some(ExternalBackendConflict {
                port: 8890,
                reason: "same_root_external_backend_active".to_string(),
            })
        );
    }

    #[test]
    fn backend_version_gate_classifies_core_cases() {
        for version in [
            MIN_DESKTOP_BACKEND_VERSION,
            "2026.8.5",
            "2027.1.0",
            "2026.8.4.post1",
            "2026.8.4+local",
        ] {
            assert!(backend_version_compatible(Some(version)), "{version}");
        }
        for (version, reason) in [
            (None, "desktop_backend_version_missing"),
            (Some("not-a-version"), "desktop_backend_version_invalid"),
            (Some("2026.8.4.1"), "desktop_backend_version_invalid"),
            (Some("2026.8.4foo"), "desktop_backend_version_invalid"),
            (Some("2026.8.4.devx"), "desktop_backend_version_invalid"),
            (Some("2026.5.2"), "desktop_backend_version_too_old"),
            (Some("2026.8.4rc1"), "desktop_backend_version_too_old"),
            (Some("2026.8.4.dev1"), "desktop_backend_version_too_old"),
        ] {
            assert_eq!(
                backend_version_stale_reason(version).as_deref(),
                Some(reason)
            );
        }
        assert_eq!(
            backend_version_compatible(Some("dev")),
            cfg!(debug_assertions)
        );
    }

    #[test]
    fn managed_venv_behind_the_shipped_backend_is_outdated() {
        assert_eq!(
            backend_version_outdated_reason(Some("2026.8.4"), "2026.8.5").as_deref(),
            Some("desktop_backend_version_outdated")
        );
        for version in ["2026.8.5", "2026.8.6", "2027.1.0"] {
            assert_eq!(
                backend_version_outdated_reason(Some(version), "2026.8.5"),
                None,
                "{version}"
            );
        }
        for (version, reason) in [
            (None, "desktop_backend_version_missing"),
            (Some("not-a-version"), "desktop_backend_version_invalid"),
            (Some("2026.5.2"), "desktop_backend_version_too_old"),
        ] {
            assert_eq!(
                backend_version_outdated_reason(version, "2026.8.5").as_deref(),
                Some(reason)
            );
        }
        for older in ["2026.8.5-rc2", "2026.8.5rc2"] {
            assert_eq!(
                backend_version_outdated_reason(Some(older), "2026.8.5-rc10").as_deref(),
                Some("desktop_backend_version_outdated"),
                "{older}"
            );
            assert_eq!(
                backend_version_outdated_reason(Some("2026.8.5-rc10"), older),
                None,
                "{older}"
            );
        }
        assert_eq!(expected_backend_version(), MIN_DESKTOP_BACKEND_VERSION);
        assert_eq!(
            managed_backend_version_stale_reason(Some(MIN_DESKTOP_BACKEND_VERSION)),
            None
        );
        assert_eq!(
            managed_backend_version_stale_reason(Some("2026.5.2")).as_deref(),
            Some("desktop_backend_version_too_old")
        );
    }

    #[cfg(unix)]
    struct FakeCli {
        bin: PathBuf,
        dir: PathBuf,
    }

    #[cfg(unix)]
    impl Drop for FakeCli {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }

    #[cfg(unix)]
    fn fake_cli(test_name: &str, script: &str) -> FakeCli {
        use std::fs;
        use std::os::unix::fs::PermissionsExt;
        use std::time::{SystemTime, UNIX_EPOCH};

        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "unsloth-preflight-{test_name}-{}-{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).unwrap();
        let bin = dir.join("unsloth");
        fs::write(&bin, script).unwrap();
        let mut perms = fs::metadata(&bin).unwrap().permissions();
        perms.set_mode(0o755);
        fs::set_permissions(&bin, perms).unwrap();
        FakeCli { bin, dir }
    }

    #[cfg(unix)]
    static MANAGED_CAPABILITY_CACHE_TEST_LOCK: std::sync::LazyLock<tokio::sync::Mutex<()>> =
        std::sync::LazyLock::new(|| tokio::sync::Mutex::new(()));

    #[cfg(unix)]
    struct ManagedCapabilityCacheHome {
        path: PathBuf,
        previous: Option<std::ffi::OsString>,
        /// Declared last so the env lock outlives the restore in `Drop`.
        _env: std::sync::MutexGuard<'static, ()>,
    }

    #[cfg(unix)]
    impl ManagedCapabilityCacheHome {
        fn new(test_name: &str) -> Self {
            use std::time::{SystemTime, UNIX_EPOCH};

            let _env = crate::native_path_policy::PROCESS_ENV_LOCK
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos();
            let path = std::env::temp_dir().join(format!(
                "unsloth-preflight-cache-{test_name}-{}-{nanos}",
                std::process::id()
            ));
            std::fs::create_dir_all(&path).unwrap();
            let previous = std::env::var_os("UNSLOTH_TEST_DESKTOP_CAPABILITY_CACHE_HOME");
            std::env::set_var("UNSLOTH_TEST_DESKTOP_CAPABILITY_CACHE_HOME", &path);
            Self {
                path,
                previous,
                _env,
            }
        }
    }

    #[cfg(unix)]
    impl Drop for ManagedCapabilityCacheHome {
        fn drop(&mut self) {
            if let Some(previous) = &self.previous {
                std::env::set_var("UNSLOTH_TEST_DESKTOP_CAPABILITY_CACHE_HOME", previous);
            } else {
                std::env::remove_var("UNSLOTH_TEST_DESKTOP_CAPABILITY_CACHE_HOME");
            }
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

    #[cfg(unix)]
    fn managed_capability_cache_path_for_test() -> PathBuf {
        std::env::var_os("UNSLOTH_TEST_DESKTOP_CAPABILITY_CACHE_HOME")
            .map(PathBuf::from)
            .or_else(dirs::home_dir)
            .unwrap()
            .join(".unsloth")
            .join("studio")
            .join("desktop_capability_cache.json")
    }

    #[cfg(unix)]
    fn remove_managed_capability_cache() {
        let _ = std::fs::remove_file(managed_capability_cache_path_for_test());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn managed_cli_capability_probe_classifies_core_cases() {
        let _cache_guard = MANAGED_CAPABILITY_CACHE_TEST_LOCK.lock().await;
        let _cache_home = ManagedCapabilityCacheHome::new("core-cases");
        remove_managed_capability_cache();

        for (name, script, stale_reason) in [
            (
                "cap-missing",
                r#"#!/bin/sh
if [ "$1" = "-h" ]; then exit 0; fi
if [ "$1" = "studio" ] && [ "$2" = "provision-desktop-auth" ] && [ "$3" = "--help" ]; then exit 0; fi
exit 1
"#,
                Some("desktop_capability_probe_failed"),
            ),
            (
                "cap-true-helper-missing",
                r#"#!/bin/sh
if [ "$1" = "-h" ]; then exit 0; fi
if [ "$1" = "studio" ] && [ "$2" = "desktop-capabilities" ] && [ "$3" = "--json" ]; then
  printf '{"desktop_protocol_version":1,"desktop_manageability_version":2,"supports_api_only":true,"supports_provision_desktop_auth":true,"supports_desktop_backend_ownership":true,"studio_install_ok":true,"version":"2026.8.4"}'
  exit 0
fi
exit 1
"#,
                None,
            ),
            (
                "cap-false-helper-ready",
                r#"#!/bin/sh
if [ "$1" = "-h" ]; then exit 0; fi
if [ "$1" = "studio" ] && [ "$2" = "desktop-capabilities" ] && [ "$3" = "--json" ]; then
  printf '{"desktop_protocol_version":1,"desktop_manageability_version":2,"supports_api_only":true,"supports_provision_desktop_auth":false,"supports_desktop_backend_ownership":true,"desktop_auth_stale_reason":"cap_false","studio_install_ok":true,"version":"2026.8.4"}'
  exit 0
fi
if [ "$1" = "studio" ] && [ "$2" = "provision-desktop-auth" ] && [ "$3" = "--help" ]; then exit 0; fi
exit 1
"#,
                Some("cap_false"),
            ),
        ] {
            let fake = fake_cli(name, script);
            let bin = fake.bin.clone();
            match (probe_managed_bin(bin.clone()).await, stale_reason) {
                (ManagedProbe::Ready { bin: actual }, None) => assert_eq!(actual, bin),
                (
                    ManagedProbe::Stale {
                        bin: actual,
                        reason,
                    },
                    Some(expected),
                ) => {
                    assert_eq!((actual, reason.as_str()), (bin, expected));
                }
                (probe, expected) => panic!("unexpected probe {probe:?}, expected {expected:?}"),
            }
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn managed_cli_capability_help_probe_runs_before_cache() {
        use std::fs;

        let _cache_guard = MANAGED_CAPABILITY_CACHE_TEST_LOCK.lock().await;
        let _cache_home = ManagedCapabilityCacheHome::new("cache-hit");

        remove_managed_capability_cache();
        let fake = fake_cli(
            "cap-cache-hit",
            r#"#!/bin/sh
log="$0.calls"
modeh="$0.modeh"
modecap="$0.modecap"
printf '%s\n' "$*" >> "$log"
if [ "$1" = "-h" ]; then
  if [ -f "$modeh" ]; then exit 42; fi
  exit 0
fi
if [ "$1" = "studio" ] && [ "$2" = "desktop-capabilities" ] && [ "$3" = "--json" ]; then
  if [ -f "$modecap" ]; then exit 42; fi
  printf '{"desktop_protocol_version":1,"desktop_manageability_version":2,"supports_api_only":true,"supports_provision_desktop_auth":true,"supports_desktop_backend_ownership":true,"studio_install_ok":true,"version":"2026.8.4"}'
  exit 0
fi
exit 1
"#,
        );
        let bin = fake.bin.clone();
        let calls = bin.with_extension("calls");
        let modeh = bin.with_extension("modeh");
        let modecap = bin.with_extension("modecap");

        assert!(matches!(
            probe_managed_bin(bin.clone()).await,
            ManagedProbe::Ready { .. }
        ));
        let first_calls = fs::read_to_string(&calls).unwrap();
        assert!(first_calls.contains("-h"));
        assert!(first_calls.contains("studio desktop-capabilities --json"));

        fs::write(&modecap, "broken").unwrap();
        fs::write(&calls, "").unwrap();
        assert!(matches!(
            probe_managed_bin(bin.clone()).await,
            ManagedProbe::Ready { .. }
        ));
        assert_eq!(fs::read_to_string(&calls).unwrap(), "-h\n");

        fs::write(&modeh, "broken").unwrap();
        fs::write(&calls, "").unwrap();
        assert!(matches!(
            probe_managed_bin(bin).await,
            ManagedProbe::Stale { .. }
        ));
        assert_eq!(fs::read_to_string(&calls).unwrap(), "-h\n");

        remove_managed_capability_cache();
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn a_cache_hit_is_rechecked_when_the_tree_changes_during_help() {
        use std::fs;

        let _cache_guard = MANAGED_CAPABILITY_CACHE_TEST_LOCK.lock().await;
        let _cache_home = ManagedCapabilityCacheHome::new("cache-hit-tree-change");
        remove_managed_capability_cache();
        let fake = fake_cli(
            "cap-cache-hit-tree-change",
            r#"#!/bin/sh
printf '%s\n' "$*" >> "$0.calls"
if [ "$1" = "-h" ]; then
  if [ -f "$0.changeonh" ]; then rm -f "$0.changeonh"; touch -m -t 200101010000 "$0"; fi
  exit 0
fi
if [ "$1" = "studio" ] && [ "$2" = "desktop-capabilities" ] && [ "$3" = "--json" ]; then
  if [ -f "$0.modecap" ]; then exit 42; fi
  printf '{"desktop_protocol_version":1,"desktop_manageability_version":2,"supports_api_only":true,"supports_provision_desktop_auth":true,"supports_desktop_backend_ownership":true,"studio_install_ok":true,"version":"2026.8.4"}'
  exit 0
fi
exit 1
"#,
        );
        let bin = fake.bin.clone();
        let calls = bin.with_extension("calls");

        assert!(matches!(
            probe_managed_bin(bin.clone()).await,
            ManagedProbe::Ready { .. }
        ));
        fs::write(bin.with_extension("modecap"), "broken").unwrap();
        fs::write(bin.with_extension("changeonh"), "1").unwrap();
        fs::write(&calls, "").unwrap();

        let probe = probe_managed_bin(bin.clone()).await;
        let seen = fs::read_to_string(&calls).unwrap();
        assert!(
            matches!(probe, ManagedProbe::Stale { .. }),
            "a cache hit for the old tree was accepted: {probe:?}, calls {seen:?}"
        );
        assert!(seen.contains("studio desktop-capabilities --json"), "calls {seen:?}");

        remove_managed_capability_cache();
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn a_cache_miss_runs_help_and_the_capability_probe_at_once() {
        use std::fs;

        let _cache_guard = MANAGED_CAPABILITY_CACHE_TEST_LOCK.lock().await;
        let _cache_home = ManagedCapabilityCacheHome::new("miss-overlap");
        remove_managed_capability_cache();
        // Each probe waits (up to 5s) to see the other one start, so only overlapping probes pass.
        let fake = fake_cli(
            "miss-overlap",
            r#"#!/bin/sh
printf '%s\n' "$*" >> "$0.calls"
wait_for() {
  i=0
  while [ ! -f "$1" ]; do
    i=$((i + 1))
    if [ "$i" -gt 50 ]; then exit 42; fi
    sleep 0.1
  done
}
if [ "$1" = "-h" ]; then
  : > "$0.help_started"
  wait_for "$0.cap_started"
  exit 0
fi
if [ "$1" = "studio" ] && [ "$2" = "desktop-capabilities" ] && [ "$3" = "--json" ]; then
  : > "$0.cap_started"
  wait_for "$0.help_started"
  printf '{"desktop_protocol_version":1,"desktop_manageability_version":2,"supports_api_only":true,"supports_provision_desktop_auth":true,"supports_desktop_backend_ownership":true,"studio_install_ok":true,"version":"2026.8.4"}'
  exit 0
fi
exit 1
"#,
        );
        let bin = fake.bin.clone();
        assert!(matches!(
            probe_managed_bin(bin.clone()).await,
            ManagedProbe::Ready { .. }
        ));
        let calls = fs::read_to_string(bin.with_extension("calls")).unwrap();
        assert_eq!(calls.matches("-h\n").count(), 1);
        assert_eq!(calls.matches("studio desktop-capabilities --json\n").count(), 1);

        fs::write(bin.with_extension("calls"), "").unwrap();
        fs::write(bin.with_extension("cap_started"), "").unwrap();
        assert!(matches!(
            probe_managed_bin(bin.clone()).await,
            ManagedProbe::Ready { .. }
        ));
        assert_eq!(fs::read_to_string(bin.with_extension("calls")).unwrap(), "-h\n");

        remove_managed_capability_cache();
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn a_cache_miss_still_lets_a_failing_help_decide_over_a_capability_answer() {
        use std::fs;

        let _cache_guard = MANAGED_CAPABILITY_CACHE_TEST_LOCK.lock().await;
        let _cache_home = ManagedCapabilityCacheHome::new("miss-help-decides");
        remove_managed_capability_cache();
        let fake = fake_cli(
            "miss-help-decides",
            r#"#!/bin/sh
printf '%s\n' "$*" >> "$0.calls"
if [ "$1" = "-h" ]; then
  if [ -f "$0.modeh" ]; then exit 42; fi
  exit 0
fi
if [ "$1" = "studio" ] && [ "$2" = "desktop-capabilities" ] && [ "$3" = "--json" ]; then
  if [ -f "$0.modecap" ]; then exit 42; fi
  printf '{"desktop_protocol_version":1,"desktop_manageability_version":2,"supports_api_only":true,"supports_provision_desktop_auth":true,"supports_desktop_backend_ownership":true,"studio_install_ok":true,"version":"2026.8.4"}'
  exit 0
fi
exit 1
"#,
        );
        let bin = fake.bin.clone();
        let calls = bin.with_extension("calls");
        let modeh = bin.with_extension("modeh");
        let modecap = bin.with_extension("modecap");
        let reason_of = |probe: ManagedProbe| match probe {
            ManagedProbe::Stale { reason, .. } => reason,
            other => panic!("expected Stale, got {other:?}"),
        };

        // `-h` fails while desktop-capabilities answers: still unusable.
        fs::write(&modeh, "broken").unwrap();
        assert_eq!(
            reason_of(probe_managed_bin(bin.clone()).await),
            "cli_unusable"
        );

        fs::remove_file(&modeh).unwrap();
        fs::write(&calls, "").unwrap();
        assert!(matches!(
            probe_managed_bin(bin.clone()).await,
            ManagedProbe::Ready { .. }
        ));
        assert!(fs::read_to_string(&calls)
            .unwrap()
            .contains("studio desktop-capabilities --json\n"));
        remove_managed_capability_cache();

        fs::write(&modeh, "broken").unwrap();
        fs::write(&modecap, "broken").unwrap();
        assert_eq!(
            reason_of(probe_managed_bin(bin.clone()).await),
            "cli_unusable"
        );

        fs::remove_file(&modeh).unwrap();
        assert_eq!(
            reason_of(probe_managed_bin(bin.clone()).await),
            "desktop_capability_probe_failed"
        );

        remove_managed_capability_cache();
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn a_passing_launch_help_probe_stands_in_for_the_first_preflight_only() {
        use std::fs;

        let _cache_guard = MANAGED_CAPABILITY_CACHE_TEST_LOCK.lock().await;
        let _cache_home = ManagedCapabilityCacheHome::new("launch-help");
        remove_managed_capability_cache();
        let fake = fake_cli(
            "launch-help",
            r#"#!/bin/sh
log="$0.calls"
modeh="$0.modeh"
printf '%s\n' "$*" >> "$log"
if [ "$1" = "-h" ]; then
  if [ -f "$modeh" ]; then exit 42; fi
  exit 0
fi
if [ "$1" = "studio" ] && [ "$2" = "desktop-capabilities" ] && [ "$3" = "--json" ]; then
  printf '{"desktop_protocol_version":1,"desktop_manageability_version":2,"supports_api_only":true,"supports_provision_desktop_auth":true,"supports_desktop_backend_ownership":true,"studio_install_ok":true,"version":"2026.8.4"}'
  exit 0
fi
exit 1
"#,
        );
        let bin = fake.bin.clone();
        let calls = bin.with_extension("calls");
        let modeh = bin.with_extension("modeh");
        assert!(matches!(probe_managed_bin(bin.clone()).await, ManagedProbe::Ready { .. }));

        fs::write(&calls, "").unwrap();
        install_launch_cli_probe(bin.clone(), async {});
        assert!(matches!(probe_managed_bin(bin.clone()).await, ManagedProbe::Ready { .. }));
        assert_eq!(fs::read_to_string(&calls).unwrap(), "-h\n");

        fs::write(&calls, "").unwrap();
        assert!(matches!(probe_managed_bin(bin.clone()).await, ManagedProbe::Ready { .. }));
        assert_eq!(fs::read_to_string(&calls).unwrap(), "-h\n");

        fs::write(&modeh, "broken").unwrap();
        fs::write(&calls, "").unwrap();
        install_launch_cli_probe(bin.clone(), async {});
        assert!(matches!(probe_managed_bin(bin.clone()).await, ManagedProbe::Stale { .. }));
        assert_eq!(fs::read_to_string(&calls).unwrap(), "-h\n-h\n");

        fs::remove_file(&modeh).unwrap();
        let other = fake_cli("launch-help-other", "#!/bin/sh\nexit 0\n");
        install_launch_cli_probe(other.bin.clone(), async {});
        fs::write(&calls, "").unwrap();
        assert!(matches!(probe_managed_bin(bin.clone()).await, ManagedProbe::Ready { .. }));
        assert_eq!(fs::read_to_string(&calls).unwrap(), "-h\n");
        assert!(matches!(probe_managed_bin(other.bin.clone()).await, ManagedProbe::Stale { .. }));

        remove_managed_capability_cache();
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn setup_starts_the_backend_only_for_an_install_the_cache_answers_for() {
        use std::sync::atomic::{AtomicU32, Ordering};
        use std::sync::Arc;

        let _cache_guard = MANAGED_CAPABILITY_CACHE_TEST_LOCK.lock().await;
        let _cache_home = ManagedCapabilityCacheHome::new("launch-start");
        remove_managed_capability_cache();
        let fake = fake_cli(
            "launch-start",
            r#"#!/bin/sh
if [ "$1" = "-h" ]; then exit 0; fi
if [ "$1" = "studio" ] && [ "$2" = "desktop-capabilities" ] && [ "$3" = "--json" ]; then
  printf '{"desktop_protocol_version":1,"desktop_manageability_version":2,"supports_api_only":true,"supports_provision_desktop_auth":true,"supports_desktop_backend_ownership":true,"studio_install_ok":true,"version":"2026.8.4"}'
  exit 0
fi
exit 1
"#,
        );
        let starts = Arc::new(AtomicU32::new(0));
        let launch = |bin: PathBuf| {
            let starts = starts.clone();
            install_launch_cli_probe(bin.clone(), async move {
                starts.fetch_add(1, Ordering::SeqCst);
            });
            probe_managed_bin(bin)
        };

        assert!(matches!(launch(fake.bin.clone()).await, ManagedProbe::Ready { .. }));
        assert_eq!(starts.load(Ordering::SeqCst), 0);
        assert!(matches!(launch(fake.bin.clone()).await, ManagedProbe::Ready { .. }));
        assert_eq!(starts.load(Ordering::SeqCst), 1);
        std::fs::write(fake.dir.join("uv.lock"), "changed").unwrap();
        assert!(matches!(launch(fake.bin.clone()).await, ManagedProbe::Ready { .. }));
        assert_eq!(starts.load(Ordering::SeqCst), 1);

        remove_managed_capability_cache();
    }

    #[tokio::test]
    async fn the_window_is_asked_to_start_a_backend_setup_already_started() {
        let command = if cfg!(windows) {
            let mut command = std::process::Command::new("cmd.exe");
            command.args(["/C", "ping -n 30 127.0.0.1"]);
            command
        } else {
            let mut command = std::process::Command::new("/bin/sh");
            command.args(["-c", "exec sleep 30"]);
            command
        };
        let state = crate::process::new_backend_state();
        let child = process_wrap::std::CommandWrap::from(command).spawn().unwrap();
        let owner = crate::desktop_backend_owner::test_owner_state("root", "token", 8765);
        state.lock().unwrap().owned = Some(crate::process::OwnedBackendHandle::spawned(
            child, owner, 0, 1,
        ));
        let bin = PathBuf::from("/managed/unsloth");
        let disposition = |managed: ManagedProbe| async {
            let result = desktop_preflight_result_for(&state, async { managed }).await;
            result.unwrap().0.disposition
        };
        let ready = ManagedProbe::Ready { bin: bin.clone() };
        let stale = |reason: &str| ManagedProbe::Stale {
            bin: bin.clone(),
            reason: reason.to_string(),
        };

        assert_eq!(
            disposition(ready.clone()).await,
            DesktopPreflightDisposition::ExternalConflict
        );
        state.lock().unwrap().awaiting_window = true;
        for managed in [ready, stale(managed::MANAGED_ENVIRONMENT_BUSY)] {
            assert_eq!(
                disposition(managed).await,
                DesktopPreflightDisposition::ManagedReady
            );
        }
        assert_eq!(
            disposition(stale("cli_unusable")).await,
            DesktopPreflightDisposition::ManagedStale
        );

        if let Some(crate::process::OwnedBackendHandle::Spawned { child, .. }) =
            state.lock().unwrap().owned.as_mut()
        {
            child.kill().unwrap();
        };
        assert_eq!(
            disposition(stale(managed::MANAGED_ENVIRONMENT_BUSY)).await,
            DesktopPreflightDisposition::ManagedStale
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn a_launch_probe_on_a_cache_miss_answers_the_capability_probe_too() {
        use std::fs;

        let _cache_guard = MANAGED_CAPABILITY_CACHE_TEST_LOCK.lock().await;
        let _cache_home = ManagedCapabilityCacheHome::new("launch-capability");
        remove_managed_capability_cache();
        let fake = fake_cli(
            "launch-capability",
            r#"#!/bin/sh
printf '%s\n' "$*" >> "$0.calls"
if [ "$1" = "-h" ]; then exit 0; fi
if [ "$1" = "studio" ] && [ "$2" = "desktop-capabilities" ] && [ "$3" = "--json" ]; then
  if [ -f "$0.failonce" ]; then rm -f "$0.failonce"; exit 42; fi
  printf '{"desktop_protocol_version":1,"desktop_manageability_version":2,"supports_api_only":true,"supports_provision_desktop_auth":true,"supports_desktop_backend_ownership":true,"studio_install_ok":true,"version":"2026.8.4"}'
  exit 0
fi
exit 1
"#,
        );
        let bin = fake.bin.clone();
        let calls = bin.with_extension("calls");
        let fail_once = bin.with_extension("failonce");
        let read_calls = || fs::read_to_string(&calls).unwrap_or_default();
        let capability_calls = || {
            read_calls()
                .matches("studio desktop-capabilities --json\n")
                .count()
        };
        let ready = |probe: ManagedProbe| matches!(probe, ManagedProbe::Ready { .. });

        // Miss at launch: asked before any preflight, which then starts no Python.
        install_launch_cli_probe_like_setup(bin.clone());
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while capability_calls() == 0 && std::time::Instant::now() < deadline {
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
        assert_eq!(capability_calls(), 1, "{}", read_calls());
        assert!(ready(probe_managed_bin(bin.clone()).await));
        assert_eq!(read_calls().matches("-h\n").count(), 1, "{}", read_calls());
        assert_eq!(capability_calls(), 1, "{}", read_calls());
        fs::write(&calls, "").unwrap();
        assert!(ready(probe_managed_bin(bin.clone()).await));
        assert_eq!(read_calls(), "-h\n");

        // Hit at launch: `-h` only.
        fs::write(&calls, "").unwrap();
        install_launch_cli_probe_like_setup(bin.clone());
        assert!(ready(probe_managed_bin(bin.clone()).await));
        assert_eq!(read_calls(), "-h\n");

        // Tree changed after the launch probe: asked again.
        remove_managed_capability_cache();
        fs::write(&calls, "").unwrap();
        install_launch_cli_probe_like_setup(bin.clone());
        fs::write(fake.dir.join("uv.lock"), "changed").unwrap();
        assert!(ready(probe_managed_bin(bin.clone()).await));
        assert_eq!(capability_calls(), 2, "{}", read_calls());

        // A failed launch capability probe: asked again.
        remove_managed_capability_cache();
        fs::write(&calls, "").unwrap();
        fs::write(&fail_once, "").unwrap();
        install_launch_cli_probe_like_setup(bin.clone());
        assert!(ready(probe_managed_bin(bin.clone()).await));
        assert_eq!(capability_calls(), 2, "{}", read_calls());

        remove_managed_capability_cache();
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn a_tree_changed_while_the_launch_help_runs_is_not_admitted_on_the_launch_answer() {
        use std::fs;

        let _cache_guard = MANAGED_CAPABILITY_CACHE_TEST_LOCK.lock().await;
        let _cache_home = ManagedCapabilityCacheHome::new("launch-capability-stale");
        remove_managed_capability_cache();
        let fake = fake_cli(
            "launch-capability-stale",
            r#"#!/bin/sh
printf '%s\n' "$*" >> "$0.calls"
if [ "$1" = "-h" ]; then
  i=0
  while [ ! -f "$0.release" ]; do
    i=$((i + 1))
    if [ "$i" -gt 100 ]; then exit 42; fi
    sleep 0.1
  done
  exit 0
fi
if [ "$1" = "studio" ] && [ "$2" = "desktop-capabilities" ] && [ "$3" = "--json" ]; then
  if [ -f "$0.broken" ]; then
    printf '{"desktop_protocol_version":1,"desktop_manageability_version":2,"supports_api_only":true,"supports_provision_desktop_auth":true,"supports_desktop_backend_ownership":true,"studio_install_ok":false,"studio_install_reason":"studio_install_incomplete","version":"2026.8.4"}'
  else
    printf '{"desktop_protocol_version":1,"desktop_manageability_version":2,"supports_api_only":true,"supports_provision_desktop_auth":true,"supports_desktop_backend_ownership":true,"studio_install_ok":true,"version":"2026.8.4"}'
  fi
  exit 0
fi
exit 1
"#,
        );
        let bin = fake.bin.clone();
        let calls = bin.with_extension("calls");
        let read_calls = || fs::read_to_string(&calls).unwrap_or_default();
        let capability_calls = || {
            read_calls()
                .matches("studio desktop-capabilities --json\n")
                .count()
        };

        install_launch_cli_probe_like_setup(bin.clone());
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while capability_calls() == 0 && std::time::Instant::now() < deadline {
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
        assert_eq!(capability_calls(), 1, "{}", read_calls());
        tokio::time::sleep(std::time::Duration::from_millis(100)).await;

        // An update changes the tree after the preflight fingerprints it, before `-h` finishes.
        let change_tree_then_release_help = async {
            tokio::time::sleep(std::time::Duration::from_millis(200)).await;
            fs::write(fake.dir.join("uv.lock"), "changed").unwrap();
            fs::write(bin.with_extension("broken"), "").unwrap();
            fs::write(bin.with_extension("release"), "").unwrap();
        };
        let (probe, ()) = tokio::join!(
            probe_managed_bin(bin.clone()),
            change_tree_then_release_help
        );
        match probe {
            ManagedProbe::Stale { reason, .. } => {
                assert_eq!(reason, "studio_install_incomplete", "{}", read_calls())
            }
            other => panic!("expected Stale for the changed tree, got {other:?}"),
        }
        assert_eq!(read_calls().matches("-h\n").count(), 1, "{}", read_calls());
        assert_eq!(capability_calls(), 2, "{}", read_calls());

        remove_managed_capability_cache();
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn a_preflight_waits_for_a_launch_probe_holding_the_runtime_launch_guard() {
        let _cache_guard = MANAGED_CAPABILITY_CACHE_TEST_LOCK.lock().await;
        let _cache_home = ManagedCapabilityCacheHome::new("launch-guard");
        remove_managed_capability_cache();
        let fake = fake_cli(
            "launch-guard",
            r#"#!/bin/sh
if [ "$1" = "-h" ]; then exit 0; fi
if [ "$1" = "studio" ] && [ "$2" = "desktop-capabilities" ] && [ "$3" = "--json" ]; then
  printf '{"desktop_protocol_version":1,"desktop_manageability_version":2,"supports_api_only":true,"supports_provision_desktop_auth":true,"supports_desktop_backend_ownership":true,"studio_install_ok":true,"version":"2026.8.4"}'
  exit 0
fi
exit 1
"#,
        );
        let other = fake_cli("launch-guard-other", "#!/bin/sh\nexit 0\n");

        // A launch probe mid-spawn holds the guard: the preflight waits instead of reading busy.
        let (acquired_tx, acquired_rx) = tokio::sync::oneshot::channel();
        let handle = tauri::async_runtime::spawn_blocking(move || {
            crate::process::with_studio_runtime_launch_guard(|| {
                let _ = acquired_tx.send(());
                std::thread::sleep(std::time::Duration::from_millis(300));
                Ok(true)
            })
        });
        acquired_rx.await.unwrap();
        install_launch_cli_probe_task(other.bin.clone(), handle);
        match probe_managed_bin(fake.bin.clone()).await {
            ManagedProbe::Ready { .. } => {}
            other => panic!("expected Ready, got {other:?}"),
        }

        // Same, while the setup thread has not handed its probe over yet.
        let pending = begin_launch_cli_probe();
        let (acquired_tx, acquired_rx) = tokio::sync::oneshot::channel();
        let other_bin = other.bin.clone();
        std::thread::spawn(move || {
            let (held_tx, held_rx) = std::sync::mpsc::channel();
            let handle = tauri::async_runtime::spawn_blocking(move || {
                crate::process::with_studio_runtime_launch_guard(|| {
                    let _ = held_tx.send(());
                    std::thread::sleep(std::time::Duration::from_millis(300));
                    Ok(true)
                })
            });
            held_rx.recv().unwrap();
            let _ = acquired_tx.send(());
            std::thread::sleep(std::time::Duration::from_millis(100));
            let _ = pending.send(Some(launch_cli_probe_task(other_bin, handle)));
        });
        acquired_rx.await.unwrap();
        match probe_managed_bin(fake.bin.clone()).await {
            ManagedProbe::Ready { .. } => {}
            other => panic!("expected Ready, got {other:?}"),
        }

        remove_managed_capability_cache();
    }

    const EXPECTED_ROOT_ID: &str =
        "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    const OTHER_ROOT_ID: &str = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
    const OWNER_TOKEN: &str = "desktop-owner-token";

    fn install_test_owner() {
        crate::desktop_backend_owner::install_test_owner(EXPECTED_ROOT_ID, OWNER_TOKEN);
    }

    fn desktop_ready_health(root_id: &str) -> String {
        desktop_ready_health_with_owner(root_id, true)
    }

    fn desktop_owner_json(include_owner: bool) -> String {
        if include_owner {
            format!(
                r#", "desktop_owner":{{"kind":"tauri","token_sha256":"{}"}}"#,
                crate::desktop_backend_owner::token_sha256(OWNER_TOKEN)
            )
        } else {
            String::new()
        }
    }

    fn desktop_ready_health_with_owner(root_id: &str, include_owner: bool) -> String {
        let owner = desktop_owner_json(include_owner);
        // Only the desktop spawn sets the secret, so an ownerless backend never reports it.
        let leases = if include_owner {
            r#""native_path_leases_supported":true,"#
        } else {
            ""
        };
        format!(
            r#"{{"status":"healthy","service":"Unsloth UI Backend","version":"2026.8.4","desktop_protocol_version":1,"desktop_manageability_version":2,"supports_desktop_auth":true,"supports_desktop_backend_ownership":true,{leases}"studio_root_id":"{root_id}"{owner}}}"#
        )
    }

    async fn backend_server(health_body: impl Into<String>, route_status: &'static str) -> u16 {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let health_body = health_body.into();

        tokio::spawn(async move {
            for _ in 0..2 {
                let (mut stream, _) = listener.accept().await.unwrap();
                let mut buffer = [0; 2048];
                let n = stream.read(&mut buffer).await.unwrap();
                let request = String::from_utf8_lossy(&buffer[..n]);
                let (status, body) = if request.starts_with("GET /api/health ") {
                    ("200 OK", health_body.as_str())
                } else if request.starts_with("POST /api/auth/desktop-login ") {
                    (route_status, "")
                } else {
                    ("404 Not Found", "")
                };
                let response = format!(
                    "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                stream.write_all(response.as_bytes()).await.unwrap();
            }
        });

        port
    }

    async fn probe_test_backend(
        health_body: impl Into<String>,
        route_status: &'static str,
    ) -> BackendProbe {
        install_test_owner();
        let port = backend_server(health_body, route_status).await;
        let client = crate::loopback_http::client(std::time::Duration::from_secs(2)).unwrap();
        let health = backend_health(&client, port).await.unwrap();
        backend_desktop_auth_status(&client, port, &health, Some(EXPECTED_ROOT_ID)).await
    }

    #[tokio::test]
    async fn backend_health_without_desktop_capability_fields_is_still_candidate() {
        let port = backend_server(
            r#"{"status":"healthy","service":"Unsloth UI Backend"}"#,
            "401 Unauthorized",
        )
        .await;
        let client = crate::loopback_http::client(std::time::Duration::from_secs(2)).unwrap();

        assert!(backend_health(&client, port).await.is_some());
    }

    #[tokio::test]
    async fn backend_with_auth_support_but_missing_protocol_is_old() {
        let probe = probe_test_backend(
            format!(
                r#"{{"status":"healthy","service":"Unsloth UI Backend","version":"2026.8.4","desktop_manageability_version":2,"supports_desktop_auth":true,"supports_desktop_backend_ownership":true,"studio_root_id":"{EXPECTED_ROOT_ID}"{}}}"#,
                desktop_owner_json(true)
            ),
            "401 Unauthorized",
        )
        .await;

        assert!(matches!(probe, BackendProbe::Old { .. }));
    }

    #[tokio::test]
    async fn backend_health_with_desktop_capability_fields_and_401_is_ready() {
        let probe =
            probe_test_backend(desktop_ready_health(EXPECTED_ROOT_ID), "401 Unauthorized").await;

        assert!(matches!(probe, BackendProbe::Ready { .. }));
    }

    #[tokio::test]
    async fn legacy_manageability_same_root_backend_is_still_ready() {
        // studio_install_ok is CLI-side, so an older server reporting manageability 1 is not a conflict.
        let probe = probe_test_backend(
            format!(
                r#"{{"status":"healthy","service":"Unsloth UI Backend","version":"2026.8.4","desktop_protocol_version":1,"desktop_manageability_version":1,"supports_desktop_auth":true,"supports_desktop_backend_ownership":true,"native_path_leases_supported":true,"studio_root_id":"{EXPECTED_ROOT_ID}"{}}}"#,
                desktop_owner_json(true)
            ),
            "401 Unauthorized",
        )
        .await;

        assert!(matches!(probe, BackendProbe::Ready { .. }));
    }

    #[tokio::test]
    async fn backend_without_any_manageability_field_is_old() {
        let probe = probe_test_backend(
            format!(
                r#"{{"status":"healthy","service":"Unsloth UI Backend","version":"2026.8.4","desktop_protocol_version":1,"supports_desktop_auth":true,"supports_desktop_backend_ownership":true,"studio_root_id":"{EXPECTED_ROOT_ID}"{}}}"#,
                desktop_owner_json(true)
            ),
            "401 Unauthorized",
        )
        .await;

        assert!(matches!(
            probe,
            BackendProbe::Old { reason, .. } if reason == "desktop_manageability_unsupported"
        ));
    }

    #[tokio::test]
    async fn compatible_same_root_without_desktop_owner_is_ready() {
        let probe = probe_test_backend(
            desktop_ready_health_with_owner(EXPECTED_ROOT_ID, false),
            "401 Unauthorized",
        )
        .await;

        assert!(matches!(probe, BackendProbe::Ready { .. }));
    }

    #[tokio::test]
    async fn terminal_started_backend_without_native_path_leases_stays_adoptable() {
        // Every terminal-started server looks like this; refusing it would break attach.
        let probe = probe_test_backend(
            format!(
                r#"{{"status":"healthy","service":"Unsloth UI Backend","version":"2026.8.4","desktop_protocol_version":1,"desktop_manageability_version":2,"supports_desktop_auth":true,"supports_desktop_backend_ownership":true,"native_path_leases_supported":false,"studio_root_id":"{EXPECTED_ROOT_ID}"}}"#,
            ),
            "401 Unauthorized",
        )
        .await;

        assert!(matches!(probe, BackendProbe::Ready { .. }));
    }

    #[tokio::test]
    async fn backend_predating_the_lease_capability_field_stays_adoptable() {
        // Absent, not false: a backend predating the field reports nothing.
        let probe = probe_test_backend(
            format!(
                r#"{{"status":"healthy","service":"Unsloth UI Backend","version":"2026.8.4","desktop_protocol_version":1,"desktop_manageability_version":2,"supports_desktop_auth":true,"supports_desktop_backend_ownership":true,"studio_root_id":"{EXPECTED_ROOT_ID}"}}"#,
            ),
            "401 Unauthorized",
        )
        .await;

        assert!(matches!(probe, BackendProbe::Ready { .. }));
    }

    #[tokio::test]
    async fn owned_backend_without_native_path_leases_is_stale_not_a_conflict() {
        let probe = probe_test_backend(
            format!(
                r#"{{"status":"healthy","service":"Unsloth UI Backend","version":"2026.8.4","desktop_protocol_version":1,"desktop_manageability_version":2,"supports_desktop_auth":true,"supports_desktop_backend_ownership":true,"native_path_leases_supported":false,"studio_root_id":"{EXPECTED_ROOT_ID}"{}}}"#,
                desktop_owner_json(true)
            ),
            "401 Unauthorized",
        )
        .await;

        assert!(matches!(
            probe,
            BackendProbe::Old { reason, .. } if reason == "native_path_leases_unsupported"
        ));
    }

    #[tokio::test]
    async fn a_stale_version_is_still_reported_as_a_version_problem() {
        let probe = probe_test_backend(
            format!(
                r#"{{"status":"healthy","service":"Unsloth UI Backend","version":"2026.5.1","desktop_protocol_version":1,"desktop_manageability_version":2,"supports_desktop_auth":true,"supports_desktop_backend_ownership":true,"native_path_leases_supported":false,"studio_root_id":"{EXPECTED_ROOT_ID}"}}"#,
            ),
            "401 Unauthorized",
        )
        .await;

        assert!(matches!(
            probe,
            BackendProbe::ExternalConflict { reason, .. }
                if reason == "desktop_backend_version_too_old"
        ));
    }

    #[tokio::test]
    async fn stale_same_root_without_desktop_owner_is_external_conflict() {
        let probe = probe_test_backend(
            format!(
                r#"{{"status":"healthy","service":"Unsloth UI Backend","version":"2026.5.1","desktop_protocol_version":1,"desktop_manageability_version":2,"supports_desktop_auth":true,"supports_desktop_backend_ownership":true,"studio_root_id":"{EXPECTED_ROOT_ID}"}}"#,
            ),
            "401 Unauthorized",
        )
        .await;

        assert!(matches!(
            probe,
            BackendProbe::ExternalConflict {
                reason,
                ..
            } if reason == "desktop_backend_version_too_old"
        ));
    }

    #[tokio::test]
    async fn backend_root_id_mismatch_is_old_before_auth_probe() {
        let probe =
            probe_test_backend(desktop_ready_health(OTHER_ROOT_ID), "401 Unauthorized").await;

        assert!(matches!(
            probe,
            BackendProbe::Old {
                reason,
                ..
            } if reason == "studio_root_id_mismatch"
        ));
    }

    #[tokio::test]
    async fn backend_missing_root_id_is_unrelated_before_auth_probe() {
        let probe = probe_test_backend(
            r#"{"status":"healthy","service":"Unsloth UI Backend","desktop_protocol_version":1,"supports_desktop_auth":true}"#,
            "401 Unauthorized",
        )
        .await;

        assert!(matches!(
            probe,
            BackendProbe::Unrelated {
                reason,
                ..
            } if reason == "ambiguous_root_external_backend_active"
        ));
    }

    #[tokio::test]
    async fn backend_expected_root_id_missing_is_unrelated_before_auth_probe() {
        install_test_owner();
        let port = backend_server(desktop_ready_health(EXPECTED_ROOT_ID), "401 Unauthorized").await;
        let client = crate::loopback_http::client(std::time::Duration::from_secs(2)).unwrap();
        let health = backend_health(&client, port).await.unwrap();

        assert!(matches!(
            backend_desktop_auth_status(&client, port, &health, None).await,
            BackendProbe::Unrelated {
                reason,
                ..
            } if reason == "ambiguous_root_external_backend_active"
        ));
    }

    #[test]
    fn an_unrelated_backend_does_not_block_a_launch() {
        let result = choose_preflight(
            ManagedProbe::Ready {
                bin: PathBuf::from("/bin/unsloth"),
            },
            BackendProbe::Unrelated {
                port: 8888,
                reason: "ambiguous_root_external_backend_active".to_string(),
            },
        );

        assert_eq!(
            result.disposition,
            DesktopPreflightDisposition::ManagedReady
        );
        assert_eq!(result.port, None);
    }

    #[test]
    fn an_unrelated_backend_blocks_mutations_when_it_is_recorded_locally() {
        assert_eq!(
            mutation_blocker_from_probe(
                BackendProbe::Unrelated {
                    port: 8899,
                    reason: "ambiguous_root_external_backend_active".to_string(),
                },
                &|port| (port == 8899).then_some(4242)
            ),
            Some(ExternalBackendConflict {
                port: 8899,
                reason: "ambiguous_root_external_backend_active".to_string(),
            })
        );
    }

    #[test]
    fn an_unrecorded_unrelated_backend_does_not_block_a_repair() {
        assert_eq!(
            mutation_blocker_from_probe(
                BackendProbe::Unrelated {
                    port: 8888,
                    reason: "ambiguous_root_external_backend_active".to_string(),
                },
                &|_| None
            ),
            None
        );
    }

    #[test]
    fn an_external_conflict_blocks_mutations_without_a_local_record() {
        assert_eq!(
            mutation_blocker_from_probe(
                BackendProbe::ExternalConflict {
                    port: 8890,
                    reason: "desktop_backend_version_too_old".to_string(),
                },
                &|_| None
            ),
            Some(ExternalBackendConflict {
                port: 8890,
                reason: "desktop_backend_version_too_old".to_string(),
            })
        );
    }

    #[tokio::test]
    async fn backend_route_404_is_old() {
        let probe =
            probe_test_backend(desktop_ready_health(EXPECTED_ROOT_ID), "404 Not Found").await;

        assert!(matches!(
            probe,
            BackendProbe::Old {
                reason,
                ..
            } if reason == "desktop_login_not_found"
        ));
    }

    #[tokio::test]
    async fn backend_capability_false_is_old_even_when_route_401() {
        let probe = probe_test_backend(
            format!(
                r#"{{"status":"healthy","service":"Unsloth UI Backend","version":"2026.8.4","desktop_protocol_version":1,"desktop_manageability_version":2,"supports_desktop_auth":false,"supports_desktop_backend_ownership":true,"desktop_auth_stale_reason":"cap_false","studio_root_id":"{EXPECTED_ROOT_ID}"{}}}"#,
                desktop_owner_json(true)
            ),
            "401 Unauthorized",
        )
        .await;

        assert!(matches!(
            probe,
            BackendProbe::Old {
                reason,
                ..
            } if reason == "cap_false"
        ));
    }
}
