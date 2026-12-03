//! The local web server: the overlay page for OBS, a status page, and the
//! WebSocket that carries caption events.
//!
//! It listens on this PC only unless told otherwise. Two checks keep other
//! web pages away from the captions:
//!
//! * The `Host` header must be an IP address or `localhost`. A page that
//!   tricks the browser into resolving its own name to this PC fails here.
//! * If the browser sends an `Origin`, it must be this server. A page from
//!   another site cannot open the WebSocket.

use std::net::{IpAddr, SocketAddr};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::SyncSender;
use std::time::Instant;

use anyhow::{Context, Result};
use axum::Router;
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::{Request, State};
use axum::http::header::{CACHE_CONTROL, CONTENT_TYPE, HOST, ORIGIN, X_CONTENT_TYPE_OPTIONS};
use axum::http::{HeaderValue, StatusCode};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use futures_util::{SinkExt, StreamExt};
use serde::{Deserialize, Serialize};
use tokio::sync::broadcast::error::RecvError;

use crate::pipeline::{Outputs, PipelineMsg, Status};

const OVERLAY_HTML: &str = include_str!("../../overlay/overlay.html");
const INDEX_HTML: &str = include_str!("../../overlay/index.html");

#[derive(Clone)]
struct AppState {
    outputs: Outputs,
    to_pipeline: SyncSender<PipelineMsg>,
    /// Overlays connected right now.
    overlays: Arc<AtomicUsize>,
}

/// True when a `Host` or `Origin` authority names this PC by address.
fn is_local_authority(authority: &str) -> bool {
    let host = if let Some(rest) = authority.strip_prefix('[') {
        // IPv6: [::1]:17777
        match rest.split_once(']') {
            Some((address, _)) => address,
            None => return false,
        }
    } else {
        authority
            .rsplit_once(':')
            .map_or(authority, |(host, _)| host)
    };
    host.eq_ignore_ascii_case("localhost") || host.parse::<IpAddr>().is_ok()
}

/// What the two header checks decide for a request.
fn request_allowed(host: Option<&str>, origin: Option<&str>) -> bool {
    let Some(host) = host else {
        return false;
    };
    if !is_local_authority(host) {
        return false;
    }
    match origin {
        None => true,
        Some(origin) => origin
            .strip_prefix("http://")
            .or_else(|| origin.strip_prefix("https://"))
            .is_some_and(|authority| authority.eq_ignore_ascii_case(host)),
    }
}

async fn guard(request: Request, next: Next) -> Response {
    let allowed = {
        let headers = request.headers();
        let text = |name| headers.get(name).and_then(|value| value.to_str().ok());
        request_allowed(text(HOST), text(ORIGIN))
    };
    if !allowed {
        return (
            StatusCode::FORBIDDEN,
            "Open this page by its address on this PC.",
        )
            .into_response();
    }
    let mut response = next.run(request).await;
    let headers = response.headers_mut();
    headers.insert(CACHE_CONTROL, HeaderValue::from_static("no-store"));
    headers.insert(X_CONTENT_TYPE_OPTIONS, HeaderValue::from_static("nosniff"));
    response
}

fn html(body: &'static str) -> Response {
    ([(CONTENT_TYPE, "text/html; charset=utf-8")], body).into_response()
}

async fn index() -> Response {
    html(INDEX_HTML)
}

async fn overlay() -> Response {
    html(OVERLAY_HTML)
}

#[derive(Serialize)]
struct StatusReply {
    app: &'static str,
    version: &'static str,
    overlays: usize,
    #[serde(flatten)]
    status: Status,
}

async fn status(State(state): State<AppState>) -> Response {
    let status = state.outputs.status.lock().unwrap().clone();
    axum::Json(StatusReply {
        app: "lite-captions",
        version: env!("CARGO_PKG_VERSION"),
        overlays: state.overlays.load(Ordering::Relaxed),
        status,
    })
    .into_response()
}

/// What an overlay may send.
#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum FromOverlay {
    /// The overlay has drawn this caption event.
    Painted { utt: u64, rev: u32 },
}

#[derive(Serialize)]
struct Hello {
    r#type: &'static str,
    app: &'static str,
    version: &'static str,
    protocol: u32,
}

async fn ws_upgrade(upgrade: WebSocketUpgrade, State(state): State<AppState>) -> Response {
    upgrade.on_upgrade(move |socket| async move {
        state.overlays.fetch_add(1, Ordering::Relaxed);
        overlay_session(socket, &state).await;
        state.overlays.fetch_sub(1, Ordering::Relaxed);
    })
}

async fn overlay_session(socket: WebSocket, state: &AppState) {
    let (mut sink, mut stream) = socket.split();
    // Subscribe before reading the snapshot, so nothing falls in between.
    let mut captions = state.outputs.overlay.subscribe();

    let hello = serde_json::to_string(&Hello {
        r#type: "hello",
        app: "lite-captions",
        version: env!("CARGO_PKG_VERSION"),
        protocol: lite_engine_api::PROTOCOL_VERSION,
    })
    .unwrap_or_default();
    if sink.send(Message::Text(hello.into())).await.is_err() {
        return;
    }
    // Rebuild the current screen. The markers tell the overlay that these
    // events are old, so it does not report them as freshly drawn.
    let snapshot = state.outputs.recent.lock().unwrap().snapshot();
    let replay = |on: bool| Message::Text(format!(r#"{{"type":"replay","on":{on}}}"#).into());
    if sink.send(replay(true)).await.is_err() {
        return;
    }
    for message in snapshot {
        if sink.send(Message::Text((&*message).into())).await.is_err() {
            return;
        }
    }
    if sink.send(replay(false)).await.is_err() {
        return;
    }

    loop {
        tokio::select! {
            outgoing = captions.recv() => match outgoing {
                Ok(message) => {
                    if sink.send(Message::Text((&*message).into())).await.is_err() {
                        return;
                    }
                }
                // This overlay was too slow and missed events. The next
                // event carries the whole utterance again, so just go on.
                Err(RecvError::Lagged(_)) => {}
                Err(RecvError::Closed) => return,
            },
            incoming = stream.next() => match incoming {
                Some(Ok(Message::Text(text))) => {
                    if let Ok(FromOverlay::Painted { utt, rev }) = serde_json::from_str(&text) {
                        let _ = state.to_pipeline.try_send(PipelineMsg::Painted {
                            utt,
                            rev,
                            at: Instant::now(),
                        });
                    }
                }
                Some(Ok(Message::Close(_))) | Some(Err(_)) | None => return,
                Some(Ok(_)) => {}
            },
        }
    }
}

/// Binds the port and starts serving on the given runtime. Returns the
/// address in use.
pub fn start(
    runtime: &tokio::runtime::Runtime,
    listen: IpAddr,
    port: u16,
    outputs: Outputs,
    to_pipeline: SyncSender<PipelineMsg>,
) -> Result<SocketAddr> {
    let address = SocketAddr::new(listen, port);
    // Bind here, not in the background, so a busy port is an error the user
    // sees at once.
    let listener = std::net::TcpListener::bind(address).with_context(|| {
        format!(
            "could not open {address}. Is LITE already running? \
             Close it, or pick another port with --port"
        )
    })?;
    listener.set_nonblocking(true)?;
    let local = listener.local_addr()?;

    let state = AppState {
        outputs,
        to_pipeline,
        overlays: Arc::new(AtomicUsize::new(0)),
    };
    let app = Router::new()
        .route("/", get(index))
        .route("/overlay", get(overlay))
        .route("/ws", get(ws_upgrade))
        .route("/api/status", get(status))
        // Browsers ask for this on their own. "Nothing here" keeps their
        // consoles clean.
        .route("/favicon.ico", get(|| async { StatusCode::NO_CONTENT }))
        .layer(middleware::from_fn(guard))
        .with_state(state);

    let _in_runtime = runtime.enter();
    let listener = tokio::net::TcpListener::from_std(listener)?;
    runtime.spawn(async move {
        if let Err(error) = axum::serve(listener, app).await {
            crate::warn!("the web server stopped: {error}");
        }
    });
    Ok(local)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_addresses_of_this_pc_are_accepted_as_host() {
        assert!(is_local_authority("127.0.0.1:17777"));
        assert!(is_local_authority("localhost:17777"));
        assert!(is_local_authority("LOCALHOST"));
        assert!(is_local_authority("[::1]:17777"));
        assert!(is_local_authority("192.168.1.20:17777"));
        // A name an attacker controls can be pointed at this PC.
        assert!(!is_local_authority("evil.example:17777"));
        assert!(!is_local_authority("127.0.0.1.evil.example"));
        assert!(!is_local_authority("[::1"));
        assert!(!is_local_authority(""));
    }

    #[test]
    fn other_sites_cannot_connect() {
        let host = Some("127.0.0.1:17777");
        // OBS and a browser on the page itself.
        assert!(request_allowed(host, Some("http://127.0.0.1:17777")));
        // Tools that are not browsers send no Origin.
        assert!(request_allowed(host, None));
        // A page from another site, a sandboxed page, a local file.
        assert!(!request_allowed(host, Some("https://evil.example")));
        assert!(!request_allowed(host, Some("null")));
        assert!(!request_allowed(host, Some("file://")));
        // Same address, different port: a different local program.
        assert!(!request_allowed(host, Some("http://127.0.0.1:8080")));
        // "localhost" and "127.0.0.1" are different origins to a browser.
        assert!(!request_allowed(host, Some("http://localhost:17777")));
        assert!(!request_allowed(None, None));
        assert!(!request_allowed(Some("evil.example"), None));
    }
}
