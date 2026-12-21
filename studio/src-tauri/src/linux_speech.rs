// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

//! The Ubuntu WebKitGTK build omits Web Speech. Use the user's local Speech
//! Dispatcher socket so desktop playback works even with a remote Studio backend.
use std::{
    env, io,
    path::PathBuf,
    process::Stdio,
    sync::{mpsc, Mutex},
    time::Duration,
};
use tauri::ipc::Channel;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::UnixStream;
use tokio::sync::oneshot;
use tokio::time::timeout;

type Connection = BufReader<UnixStream>;
const SETUP_TIMEOUT: Duration = Duration::from_secs(5);

fn socket_path() -> Option<PathBuf> {
    if let Ok(address) = env::var("SPEECHD_ADDRESS") {
        return address.strip_prefix("unix_socket:").map(PathBuf::from);
    }
    dirs::runtime_dir().map(|dir| dir.join("speech-dispatcher/speechd.sock"))
}

async fn connect() -> io::Result<Connection> {
    let path =
        socket_path().ok_or_else(|| io::Error::other("No local Speech Dispatcher socket"))?;
    if let Ok(stream) = UnixStream::connect(&path).await {
        return Ok(BufReader::new(stream));
    }
    // libspeechd's client can activate the per-user daemon on first use.
    tokio::process::Command::new("spd-say")
        .arg("--list-output-modules")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .kill_on_drop(true)
        .status()
        .await?;
    UnixStream::connect(path).await.map(BufReader::new)
}

// SSIP multiline replies use "NNN-data" and finish with "NNN description".
async fn reply(conn: &mut Connection) -> io::Result<(u16, Vec<String>)> {
    let mut data = Vec::new();
    loop {
        let mut line = String::new();
        conn.read_line(&mut line).await?;
        let code = line.get(..3).and_then(|v| v.parse().ok());
        match (code, line.as_bytes().get(3)) {
            (Some(n), Some(b' ')) if n < 400 || n >= 700 => return Ok((n, data)),
            (Some(_), Some(b'-')) => data.push(line[4..].trim_end().to_owned()),
            _ => {
                return Err(io::Error::other(
                    "Speech Dispatcher rejected or closed the request",
                ))
            }
        }
    }
}

async fn command(conn: &mut Connection, cmd: &str) -> io::Result<Vec<String>> {
    conn.get_mut().write_all(cmd.as_bytes()).await?;
    conn.get_mut().write_all(b"\r\n").await?;
    reply(conn).await.map(|(_, data)| data)
}

#[tauri::command]
pub async fn linux_system_voice_available() -> bool {
    timeout(SETUP_TIMEOUT, async {
        let mut conn = connect().await?;
        command(&mut conn, "LIST OUTPUT_MODULES").await
    })
    .await
    .is_ok_and(|r| r.is_ok_and(|mods| mods.iter().any(|m| !m.is_empty() && m != "dummy")))
}

#[derive(serde::Deserialize)]
pub struct Speech {
    text: String,
    lang: Option<String>,
    rate: f32,
    pitch: f32,
    volume: f32,
}

// Web Speech uses 1.0 as normal rate/pitch but full volume; SSIP VOLUME +100 is
// the synthesizer default (speechd.conf DefaultVolume), so volume maps 0..1 to -100..100.
fn levels(speech: &Speech) -> [(&'static str, i32); 3] {
    let level = |v: f32| v.round().clamp(-100.0, 100.0) as i32;
    [
        ("RATE", level((speech.rate - 1.0) * 100.0)),
        ("PITCH", level((speech.pitch - 1.0) * 100.0)),
        ("VOLUME", level(speech.volume * 200.0 - 100.0)),
    ]
}

async fn prepare(speech: &Speech) -> io::Result<Connection> {
    let mut conn = connect().await?;
    command(&mut conn, "SET SELF CLIENT_NAME unsloth:studio:read-aloud").await?;
    command(&mut conn, "SET SELF PRIORITY TEXT").await?;
    command(&mut conn, "SET SELF NOTIFICATION END ON").await?;
    command(&mut conn, "SET SELF NOTIFICATION CANCEL ON").await?;
    if let Some(lang) = speech
        .lang
        .as_deref()
        .filter(|s| !s.is_empty() && s.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'-'))
    {
        command(&mut conn, &format!("SET SELF LANGUAGE {lang}")).await?;
    }
    for (setting, level) in levels(speech) {
        command(&mut conn, &format!("SET SELF {setting} {level}")).await?;
    }
    command(&mut conn, "SPEAK").await?;
    Ok(conn)
}

fn speech_data(text: &str) -> String {
    // SSIP terminates data with a single dot. Dot-stuff every leading dot
    // and normalize line endings so arbitrary chat text stays speech data.
    let mut data = String::new();
    for line in text.replace("\r\n", "\n").replace('\r', "\n").split('\n') {
        if line.starts_with('.') {
            data.push('.');
        }
        data.push_str(line);
        data.push_str("\r\n");
    }
    data.push('.');
    data
}

async fn play(speech: Speech, mut stop: oneshot::Receiver<()>) -> io::Result<bool> {
    let mut conn = tokio::select! {
        biased;
        _ = &mut stop => return Ok(false),
        ready = timeout(SETUP_TIMEOUT, prepare(&speech)) => ready??,
    };
    timeout(
        SETUP_TIMEOUT,
        command(&mut conn, &speech_data(&speech.text)),
    )
    .await??;
    tokio::select! {
        biased;
        _ = &mut stop => {
            // Cancel only our connection, including if the speech is still queued.
            conn.get_mut().write_all(b"CANCEL SELF\r\n").await?;
            Ok(false)
        }
        event = reply(&mut conn) => match event?.0 {
            702 => Ok(true), // END
            703 => Ok(false), // CANCELED
            _ => Err(io::Error::other("Unexpected Speech Dispatcher event")),
        },
    }
}

struct Utterance {
    id: u32,
    stop: Option<oneshot::Sender<()>>,
    finished: mpsc::Receiver<()>,
}

#[derive(Default)]
pub struct Playback {
    next_id: u32,
    active: Option<Utterance>,
}

#[tauri::command]
pub fn start_linux_system_voice(
    state: tauri::State<'_, Mutex<Playback>>,
    speech: Speech,
    ended: Channel<Result<bool, String>>,
) -> u32 {
    let mut state = state.lock().unwrap_or_else(|e| e.into_inner());
    state.next_id = state.next_id.wrapping_add(1);
    let id = state.next_id;
    let (stop, stopped) = oneshot::channel();
    // Dropping the previous sender also stops the previous utterance.
    let (done, finished) = mpsc::channel();
    state.active = Some(Utterance {
        id,
        stop: Some(stop),
        finished,
    });
    tauri::async_runtime::spawn(async move {
        let result = play(speech, stopped)
            .await
            .map_err(|err| format!("System voice: {err}"));
        let _ = done.send(());
        let _ = ended.send(result);
    });
    id
}

#[tauri::command]
pub fn stop_linux_system_voice(state: tauri::State<'_, Mutex<Playback>>, id: u32) {
    let mut state = state.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(active) = state.active.as_mut().filter(|active| active.id == id) {
        active.stop.take();
    }
}

// A reloaded page has lost the ID, and Web Speech also stops on navigation.
pub fn stop_active(playback: &Mutex<Playback>) {
    playback.lock().unwrap_or_else(|e| e.into_inner()).active = None;
}

// The service outlives Studio and will finish queued speech even after a socket closes.
pub fn stop_before_exit(playback: &Mutex<Playback>) {
    let active = playback
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .active
        .take();
    if let Some(active) = active {
        drop(active.stop);
        let _ = active.finished.recv_timeout(Duration::from_millis(750));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arbitrary_lines_stay_inside_a_single_plain_text_utterance() {
        assert_eq!(
            speech_data("Hello\r\n.\rCANCEL ALL\n..abc"),
            "Hello\r\n..\r\nCANCEL ALL\r\n...abc\r\n."
        );
    }

    #[test]
    fn default_settings_keep_the_synthesizer_default_volume() {
        let speech = |rate, pitch, volume| Speech {
            text: String::new(),
            lang: None,
            rate,
            pitch,
            volume,
        };
        assert_eq!(
            levels(&speech(1.0, 1.0, 1.0)),
            [("RATE", 0), ("PITCH", 0), ("VOLUME", 100)]
        );
        assert_eq!(
            levels(&speech(0.5, 0.0, 0.0)),
            [("RATE", -50), ("PITCH", -100), ("VOLUME", -100)]
        );
        assert_eq!(levels(&speech(2.0, 2.0, 0.5))[2], ("VOLUME", 0));
    }

    #[test]
    fn reload_stops_the_active_utterance() {
        let (stop, mut stopped) = oneshot::channel();
        let (_done, finished) = mpsc::channel();
        let playback = Mutex::new(Playback {
            next_id: 1,
            active: Some(Utterance {
                id: 1,
                stop: Some(stop),
                finished,
            }),
        });
        stop_active(&playback);
        assert!(matches!(
            stopped.try_recv(),
            Err(oneshot::error::TryRecvError::Closed)
        ));
    }

    #[tokio::test]
    async fn reads_multiline_dispatcher_replies_and_distinguishes_end_from_cancel() {
        let (client, mut server) = UnixStream::pair().unwrap();
        server.write_all(b"216-espeak-ng\r\n216 OK MODULES\r\n702-12\r\n702-1\r\n702 END\r\n703-13\r\n703-1\r\n703 CANCELED\r\n").await.unwrap();
        let mut client = BufReader::new(client);
        assert_eq!(
            reply(&mut client).await.unwrap(),
            (216, vec!["espeak-ng".to_string()])
        );
        assert_eq!(reply(&mut client).await.unwrap().0, 702);
        assert_eq!(reply(&mut client).await.unwrap().0, 703);
        drop(server);
        assert!(reply(&mut client).await.is_err());
    }
}
