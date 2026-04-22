// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! ShmTransport — Transport trait impl over per-peer SPSC rings.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

use anyhow::{Context, Result};
use bytes::Bytes;
use dashmap::DashMap;
use futures::future::BoxFuture;
use tokio::net::UnixListener;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
use tracing::{error, info};
use velo_observability::VeloMetrics;

use crate::transport::{
    HealthCheckError, ShutdownState, Transport, TransportAdapter, TransportError,
    TransportErrorHandler,
};
use crate::{MessageType, PeerInfo, TransportKey, WorkerAddress};

use super::health::ConnHealth;
use super::reader::DecodedFrame;
use super::util::{our_hostname, our_uid, runtime_dir};
use super::writer::WriteTask;

/// Shared-memory transport for same-host, same-user peers.
pub struct ShmTransport {
    key: TransportKey,
    /// Set by `start()` — the backend tells us our InstanceId then, so we
    /// round-trip whichever ID the owning `VeloBackend`/`Messenger`
    /// generated. Used for the Hello handshake + per-connection ring
    /// filenames.
    our_instance_id: OnceLock<crate::InstanceId>,
    bootstrap_uds_path: PathBuf,
    local_address: WorkerAddress,
    peers: Arc<DashMap<crate::InstanceId, PeerInfo>>,
    pub(crate) connections: Arc<DashMap<crate::InstanceId, ConnHandle>>,
    pub(crate) runtime: OnceLock<tokio::runtime::Handle>,
    pub(crate) frame_sink: OnceLock<mpsc::Sender<DecodedFrame>>,
    cancel_token: CancellationToken,
    shutdown_state: OnceLock<ShutdownState>,
    pub(crate) ring_capacity: u64,
    pub(crate) ring_slot_size: usize,
    pub(crate) channel_capacity: usize,
    #[allow(dead_code)]
    connect_timeout: Duration,
    pub(crate) heartbeat_interval: Duration,
    pub(crate) stale_after: Duration,
    listener: Mutex<Option<UnixListener>>,
    #[allow(dead_code)]
    observability: OnceLock<Arc<VeloMetrics>>,
}

/// Handle to a connection's writer channel + health + cancel token.
#[derive(Clone)]
pub(crate) struct ConnHandle {
    pub tx: flume::Sender<WriteTask>,
    #[allow(dead_code)]
    pub _health: Arc<ConnHealth>,
    #[allow(dead_code)]
    pub _cancel: CancellationToken,
}

/// Builder for `ShmTransport`.
pub struct ShmTransportBuilder {
    bootstrap_socket_path: Option<PathBuf>,
    ring_capacity: u64,
    ring_slot_size: usize,
    channel_capacity: usize,
    connect_timeout: Duration,
    heartbeat_interval: Duration,
    stale_after: Duration,
    key: Option<TransportKey>,
}

impl ShmTransportBuilder {
    /// Create a new builder with defaults (4096-slot × 4 KiB rings, 1s
    /// heartbeat, 3s stale timeout).
    pub fn new() -> Self {
        Self {
            bootstrap_socket_path: None,
            ring_capacity: 4096,
            ring_slot_size: 4096,
            channel_capacity: 256,
            connect_timeout: Duration::from_secs(5),
            heartbeat_interval: Duration::from_secs(1),
            stale_after: Duration::from_secs(3),
            key: None,
        }
    }

    /// Set the bootstrap UDS socket path. If unset, defaults to
    /// `<runtime_dir>/<instance_id>.shm.sock`.
    pub fn bootstrap_socket_path(mut self, p: impl Into<PathBuf>) -> Self {
        self.bootstrap_socket_path = Some(p.into());
        self
    }

    /// Ring slot count (power of 2).
    pub fn ring_capacity(mut self, n: u64) -> Self {
        assert!(n.is_power_of_two(), "ring_capacity must be power of 2");
        self.ring_capacity = n;
        self
    }

    /// Ring slot size in bytes (>= 128).
    pub fn ring_slot_size(mut self, n: usize) -> Self {
        assert!(n >= 128, "ring_slot_size must be >= 128 bytes");
        self.ring_slot_size = n;
        self
    }

    /// Writer flume channel capacity.
    pub fn channel_capacity(mut self, n: usize) -> Self {
        self.channel_capacity = n;
        self
    }

    /// Bootstrap UDS connect timeout.
    pub fn connect_timeout(mut self, d: Duration) -> Self {
        self.connect_timeout = d;
        self
    }

    /// Heartbeat emission interval.
    pub fn heartbeat_interval(mut self, d: Duration) -> Self {
        self.heartbeat_interval = d;
        self
    }

    /// Watchdog cancels the connection after this much silence.
    pub fn stale_after(mut self, d: Duration) -> Self {
        self.stale_after = d;
        self
    }

    /// Override the transport key (default: `"shm"`).
    pub fn key(mut self, k: TransportKey) -> Self {
        self.key = Some(k);
        self
    }

    /// Build the `ShmTransport`.
    pub fn build(self) -> Result<ShmTransport> {
        // Bootstrap UDS path: caller-provided, or a random filename in the
        // runtime dir (we don't know our instance_id yet — the backend
        // assigns one via `start()`).
        let bootstrap = match self.bootstrap_socket_path {
            Some(p) => p,
            None => runtime_dir()?
                .join(format!("shm-{}.sock", uuid::Uuid::new_v4())),
        };
        // Clean up any stale socket from a prior process crash.
        let _ = std::fs::remove_file(&bootstrap);

        let listener = UnixListener::bind(&bootstrap)
            .with_context(|| format!("bind UDS bootstrap {}", bootstrap.display()))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let perms = std::fs::Permissions::from_mode(0o600);
            std::fs::set_permissions(&bootstrap, perms)?;
        }

        let mut entries: HashMap<String, Vec<u8>> = HashMap::new();
        entries.insert("shm".into(), bootstrap.to_string_lossy().as_bytes().to_vec());
        entries.insert("host".into(), our_hostname().into_bytes());
        entries.insert("uid".into(), our_uid().to_string().into_bytes());
        let encoded = rmp_serde::to_vec(&entries).context("encode WorkerAddress")?;
        let local_address = WorkerAddress::from_encoded(encoded);

        Ok(ShmTransport {
            key: self.key.unwrap_or_else(|| TransportKey::from("shm")),
            our_instance_id: OnceLock::new(),
            bootstrap_uds_path: bootstrap,
            local_address,
            peers: Arc::new(DashMap::new()),
            connections: Arc::new(DashMap::new()),
            runtime: OnceLock::new(),
            frame_sink: OnceLock::new(),
            cancel_token: CancellationToken::new(),
            shutdown_state: OnceLock::new(),
            ring_capacity: self.ring_capacity,
            ring_slot_size: self.ring_slot_size,
            channel_capacity: self.channel_capacity,
            connect_timeout: self.connect_timeout,
            heartbeat_interval: self.heartbeat_interval,
            stale_after: self.stale_after,
            listener: Mutex::new(Some(listener)),
            observability: OnceLock::new(),
        })
    }
}

impl Default for ShmTransportBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl ShmTransport {
    /// The InstanceId this transport is bound to. Returns `None` before
    /// `start()` has been called — the owning backend assigns the ID at
    /// start time.
    pub fn our_instance_id(&self) -> Option<crate::InstanceId> {
        self.our_instance_id.get().copied()
    }
}

impl Transport for ShmTransport {
    fn key(&self) -> TransportKey {
        self.key.clone()
    }

    fn address(&self) -> WorkerAddress {
        self.local_address.clone()
    }

    fn register(&self, peer_info: PeerInfo) -> Result<(), TransportError> {
        let addr = peer_info.worker_address();

        // Locality check: host + uid must match ours.
        let peer_host = addr
            .get_entry("host")
            .map_err(|_| TransportError::InvalidEndpoint)?
            .ok_or(TransportError::NoEndpoint)?;
        let peer_uid = addr
            .get_entry("uid")
            .map_err(|_| TransportError::InvalidEndpoint)?
            .ok_or(TransportError::NoEndpoint)?;
        if peer_host.as_ref() != our_hostname().as_bytes() {
            return Err(TransportError::LocalityMismatch);
        }
        if peer_uid.as_ref() != our_uid().to_string().as_bytes() {
            return Err(TransportError::LocalityMismatch);
        }

        // Bootstrap UDS path.
        let _bootstrap = addr
            .get_entry("shm")
            .map_err(|_| TransportError::InvalidEndpoint)?
            .ok_or(TransportError::NoEndpoint)?;

        self.peers.insert(peer_info.instance_id(), peer_info);
        Ok(())
    }

    fn send_message(
        &self,
        instance_id: crate::InstanceId,
        header: Bytes,
        payload: Bytes,
        message_type: MessageType,
        on_error: Arc<dyn TransportErrorHandler>,
    ) {
        let task = WriteTask {
            msg_type: message_type,
            header,
            payload,
            on_error,
        };

        // Fast path: connection exists.
        if let Some(handle) = self.connections.get(&instance_id) {
            match handle.tx.try_send(task) {
                Ok(()) => return,
                Err(flume::TrySendError::Full(t)) => {
                    // Backpressure — fall through to async slow path on the existing tx.
                    let tx = handle.tx.clone();
                    let rt = self.runtime.get().cloned();
                    drop(handle);
                    if let Some(rt) = rt {
                        rt.spawn(async move {
                            if let Err(flume::SendError(t)) = tx.send_async(t).await {
                                t.on_error("connection closed (backpressure path)");
                            }
                        });
                    } else {
                        t.on_error("transport not started");
                    }
                    return;
                }
                Err(flume::TrySendError::Disconnected(t)) => {
                    drop(handle);
                    self.connections
                        .remove_if(&instance_id, |_, h| h.tx.is_disconnected());
                    task_forward_slow(self, instance_id, t);
                    return;
                }
            }
        }

        task_forward_slow(self, instance_id, task);
    }

    fn start(
        &self,
        instance_id: crate::InstanceId,
        channels: TransportAdapter,
        rt: tokio::runtime::Handle,
    ) -> BoxFuture<'_, Result<()>> {
        self.runtime.set(rt.clone()).ok();
        self.shutdown_state
            .set(channels.shutdown_state.clone())
            .ok();
        // The backend picks the InstanceId; record whatever it passes.
        // If `start()` is invoked more than once with different IDs this
        // silently keeps the first (OnceLock semantics) — match the
        // "started once" contract used by other transports.
        let _ = self.our_instance_id.set(instance_id);

        // mpsc -> flume router. Reader tasks push DecodedFrame
        // (MessageType, header, payload) into this mpsc; the router
        // dispatches to the appropriate TransportAdapter channel based
        // on MessageType (same pattern as tcp::listener::route_frame).
        let (frame_tx, mut frame_rx) = mpsc::channel::<DecodedFrame>(1024);
        let _ = self.frame_sink.set(frame_tx);

        let adapter = channels.clone();
        rt.spawn(async move {
            while let Some((msg_type, header, payload)) = frame_rx.recv().await {
                let sender = match msg_type {
                    MessageType::Message => &adapter.message_stream,
                    MessageType::Response | MessageType::ShuttingDown => {
                        &adapter.response_stream
                    }
                    MessageType::Ack | MessageType::Event => &adapter.event_stream,
                };
                if sender.send_async((header, payload)).await.is_err() {
                    error!("shm router: downstream {:?} channel closed", msg_type);
                    break;
                }
            }
        });

        let listener = self
            .listener
            .lock()
            .expect("listener mutex")
            .take()
            .expect("start called twice");
        let connections = self.connections.clone();
        let cancel = self.cancel_token.clone();
        let our_id = instance_id;
        let ring_capacity = self.ring_capacity;
        let ring_slot_size = self.ring_slot_size;
        let channel_capacity = self.channel_capacity;
        let heartbeat_interval = self.heartbeat_interval;
        let stale_after = self.stale_after;
        let frame_sink = self.frame_sink.get().expect("frame_sink set above").clone();

        let accept_rt = rt.clone();
        let accept_runtime = rt.clone();
        accept_rt.spawn(async move {
            info!("ShmTransport accept loop starting");
            loop {
                let conn_fut = listener.accept();
                let uds = tokio::select! {
                    _ = cancel.cancelled() => return,
                    res = conn_fut => match res {
                        Ok((s, _)) => s,
                        Err(e) => {
                            error!("shm accept error: {}", e);
                            continue;
                        }
                    }
                };

                let fs = frame_sink.clone();
                let conns_c = connections.clone();
                let cancel_c = cancel.clone();
                let rt_dir = match super::util::runtime_dir() {
                    Ok(d) => d,
                    Err(e) => {
                        error!("runtime_dir: {}", e);
                        continue;
                    }
                };

                accept_runtime.spawn(async move {
                    let handshake = super::bootstrap::accept_and_handshake(
                        uds,
                        our_id,
                        &rt_dir,
                        ring_capacity,
                        ring_slot_size,
                    )
                    .await;
                    let (outbound, inbound, uds, peer_id) = match handshake {
                        Ok(t) => t,
                        Err(e) => {
                            error!("shm accept handshake: {}", e);
                            return;
                        }
                    };

                    let (tx, rx) = flume::bounded::<WriteTask>(channel_capacity);
                    let child_cancel = cancel_c.child_token();
                    let health = Arc::new(ConnHealth::new());

                    conns_c.insert(
                        peer_id,
                        ConnHandle {
                            tx: tx.clone(),
                            _health: health.clone(),
                            _cancel: child_cancel.clone(),
                        },
                    );

                    tokio::spawn(super::writer::writer_task(
                        outbound,
                        rx,
                        child_cancel.clone(),
                    ));
                    tokio::spawn(super::reader::reader_task(
                        inbound,
                        fs,
                        child_cancel.clone(),
                    ));
                    let (read_half, write_half) = uds.into_split();
                    tokio::spawn(super::health::heartbeat_sender(
                        write_half,
                        heartbeat_interval,
                        child_cancel.clone(),
                    ));
                    tokio::spawn(super::health::heartbeat_receiver(
                        read_half,
                        health.clone(),
                        child_cancel.clone(),
                    ));
                    tokio::spawn(super::health::heartbeat_watchdog(
                        health,
                        stale_after,
                        child_cancel,
                    ));
                });
            }
        });

        Box::pin(async move { Ok(()) })
    }

    fn shutdown(&self) {
        self.cancel_token.cancel();
        let _ = std::fs::remove_file(&self.bootstrap_uds_path);
    }

    fn check_health(
        &self,
        _instance_id: crate::InstanceId,
        _timeout: Duration,
    ) -> std::pin::Pin<
        Box<dyn std::future::Future<Output = Result<(), HealthCheckError>> + Send + '_>,
    > {
        Box::pin(async move { Ok(()) })
    }
}

fn task_forward_slow(
    t: &ShmTransport,
    id: crate::InstanceId,
    task: WriteTask,
) {
    let rt = match t.runtime.get() {
        Some(rt) => rt.clone(),
        None => {
            task.on_error("transport not started");
            return;
        }
    };
    if t.frame_sink.get().is_none() {
        task.on_error("transport not started (no frame_sink)");
        return;
    }
    let frame_sink = t.frame_sink.get().unwrap().clone();
    let peers = t.peers.clone();
    let connections = t.connections.clone();
    let our_id = match t.our_instance_id.get() {
        Some(id) => *id,
        None => {
            task.on_error("transport not started (no instance_id)");
            return;
        }
    };
    let cancel_root = t.cancel_token.clone();
    let ring_capacity = t.ring_capacity;
    let ring_slot_size = t.ring_slot_size;
    let channel_capacity = t.channel_capacity;
    let heartbeat_interval = t.heartbeat_interval;
    let stale_after = t.stale_after;

    rt.spawn(async move {
        let peer_info = match peers.get(&id) {
            Some(p) => p.clone(),
            None => {
                task.on_error("peer not registered");
                return;
            }
        };
        let rt_dir = match super::util::runtime_dir() {
            Ok(d) => d,
            Err(e) => {
                task.on_error(format!("runtime_dir: {}", e));
                return;
            }
        };
        let bootstrap_path = match peer_info.worker_address().get_entry("shm") {
            Ok(Some(b)) => PathBuf::from(
                std::str::from_utf8(b.as_ref()).unwrap_or_default(),
            ),
            _ => {
                task.on_error("peer missing shm endpoint");
                return;
            }
        };

        let (outbound, inbound, uds, _peer_id) = match super::bootstrap::connect_and_handshake(
            &bootstrap_path,
            our_id,
            &rt_dir,
            ring_capacity,
            ring_slot_size,
        )
        .await
        {
            Ok(v) => v,
            Err(e) => {
                task.on_error(format!("shm handshake: {}", e));
                return;
            }
        };

        let (tx, rx) = flume::bounded::<WriteTask>(channel_capacity);
        let cancel = cancel_root.child_token();
        let health = Arc::new(ConnHealth::new());

        // Send initial task.
        if tx.try_send(task).is_err() {
            return;
        }

        connections.insert(
            id,
            ConnHandle {
                tx: tx.clone(),
                _health: health.clone(),
                _cancel: cancel.clone(),
            },
        );

        tokio::spawn(super::writer::writer_task(outbound, rx, cancel.clone()));
        tokio::spawn(super::reader::reader_task(
            inbound,
            frame_sink.clone(),
            cancel.clone(),
        ));

        let (read_half, write_half) = uds.into_split();
        tokio::spawn(super::health::heartbeat_sender(
            write_half,
            heartbeat_interval,
            cancel.clone(),
        ));
        tokio::spawn(super::health::heartbeat_receiver(
            read_half,
            health.clone(),
            cancel.clone(),
        ));
        tokio::spawn(super::health::heartbeat_watchdog(
            health,
            stale_after,
            cancel,
        ));
    });
}
