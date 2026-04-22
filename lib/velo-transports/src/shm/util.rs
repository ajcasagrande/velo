// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Host/uid/XDG helpers for ShmTransport.

use std::path::PathBuf;

/// Our hostname for the "host" entry in WorkerAddress. Reads
/// `/etc/hostname` with `gethostname(3)` fallback. Locality checks use
/// exact string equality, so this MUST match what peers compute.
pub(crate) fn our_hostname() -> String {
    if let Ok(h) = std::fs::read_to_string("/etc/hostname") {
        let trimmed = h.trim();
        if !trimmed.is_empty() {
            return trimmed.to_string();
        }
    }
    // Fallback: gethostname via nix.
    nix::unistd::gethostname()
        .ok()
        .and_then(|os| os.into_string().ok())
        .unwrap_or_else(|| "unknown-host".to_string())
}

/// Our uid for the "uid" entry in WorkerAddress. Peers can only talk over
/// shm to the same uid.
pub(crate) fn our_uid() -> u32 {
    nix::unistd::Uid::current().as_raw()
}

/// Per-uid runtime directory for velo-shm artifacts. Prefers
/// `$XDG_RUNTIME_DIR` (typically `/run/user/<uid>`) so the files get
/// cleaned up by systemd on logout; falls back to
/// `/dev/shm/velo-shm-<uid>-<pid>` for containers without an XDG runtime
/// dir. Directory is created with mode 0700 if it doesn't exist.
pub(crate) fn runtime_dir() -> std::io::Result<PathBuf> {
    let uid = our_uid();
    let path = std::env::var_os("XDG_RUNTIME_DIR")
        .map(|d| PathBuf::from(d).join(format!("velo-shm-{}", std::process::id())))
        .unwrap_or_else(|| {
            PathBuf::from(format!("/dev/shm/velo-shm-{uid}-{}", std::process::id()))
        });

    std::fs::create_dir_all(&path)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mut perms = std::fs::metadata(&path)?.permissions();
        perms.set_mode(0o700);
        std::fs::set_permissions(&path, perms)?;
    }
    Ok(path)
}
