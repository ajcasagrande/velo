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
#[allow(unused_imports)]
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
    our_instance_id: crate::InstanceId,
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
        let our_instance_id = crate::InstanceId::new_v4();
        let bootstrap = match self.bootstrap_socket_path {
            Some(p) => p,
            None => runtime_dir()?.join(format!("{}.shm.sock", our_instance_id)),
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
            our_instance_id,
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
    /// The InstanceId this transport was built with. Must be passed to
    /// `start()` — asserted at start time.
    pub fn our_instance_id(&self) -> crate::InstanceId {
        self.our_instance_id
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
        _instance_id: crate::InstanceId,
        _header: Bytes,
        _payload: Bytes,
        _message_type: MessageType,
        _on_error: Arc<dyn TransportErrorHandler>,
    ) {
        // Implemented in Task 14.
        unimplemented!("wired up in Task 14")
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
        assert_eq!(
            instance_id, self.our_instance_id,
            "ShmTransport was built with a different InstanceId"
        );
        Box::pin(async move {
            info!(
                "ShmTransport started, bootstrap UDS at {}",
                self.bootstrap_uds_path.display()
            );
            // Accept loop lands in Task 15.
            Ok(())
        })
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
