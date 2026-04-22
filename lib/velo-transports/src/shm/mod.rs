// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared-memory transport for same-host, same-user peers.
//!
//! See `VELO_SHM_SPEC.md` in the downstream aiperf-rs/crates/bench-velo/
//! crate for design + performance rationale.

pub(crate) mod bootstrap;
pub(crate) mod health;
pub(crate) mod reader;
pub(crate) mod ring;
pub(crate) mod transport;
pub(crate) mod util;
pub(crate) mod writer;

pub use transport::{ShmTransport, ShmTransportBuilder};
