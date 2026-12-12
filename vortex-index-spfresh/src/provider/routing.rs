// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::fmt;
use std::path::Path;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::Mutex;

use vortex_index::IndexMetadata;
use vortex_io::VortexReadAt;

use super::RawRouting;
use super::SpFreshProvider;

/// A node may retain one verified raw generation across independent opens.
///
/// Only immutable routing, page hashes, the row map and their private file
/// lease survive. Every open obtains its own posting reader and permissions.
/// Concurrent misses may load independently. Replacing the entry does not
/// invalidate in-flight searches or remove their files.
pub struct SpFreshRoutingCache {
    max_bytes: u64,
    max_rows: u32,
    entry: Mutex<Option<Entry>>,
}

impl fmt::Debug for SpFreshRoutingCache {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SpFreshRoutingCache")
            .field("max_bytes", &self.max_bytes)
            .field("max_rows", &self.max_rows)
            .finish_non_exhaustive()
    }
}

impl SpFreshRoutingCache {
    /// Bound admission by total non-posting file bytes and mapped rows.
    /// These limits exclude active indexes, native allocations and query workspaces.
    /// A generation outside either bound can be opened but is never retained.
    pub fn new(max_bytes: u64, max_rows: u32) -> Self {
        Self {
            max_bytes,
            max_rows,
            entry: Mutex::new(None),
        }
    }
}

struct Entry {
    metadata: IndexMetadata,
    root: PathBuf,
    domain: Box<str>,
    uri: Arc<str>,
    routing: RawRouting,
}

pub(super) struct Slot<'a> {
    cache: &'a SpFreshRoutingCache,
    metadata: &'a IndexMetadata,
    root: &'a Path,
    domain: &'a str,
    uri: Arc<str>,
}

impl SpFreshProvider {
    pub(super) fn routing_slot<'a>(
        &'a self,
        metadata: &'a IndexMetadata,
        source: Option<&dyn VortexReadAt>,
        fixed_bytes: u64,
    ) -> Option<Slot<'a>> {
        let cache = self.routing_cache.as_deref()?;
        if fixed_bytes > cache.max_bytes {
            return None;
        }
        Some(Slot {
            cache,
            metadata,
            root: &self.scratch_root,
            domain: self.posting_cache.as_ref()?.1.domain(),
            uri: Arc::clone(source?.uri()?),
        })
    }
}

impl Slot<'_> {
    pub(super) fn lookup(&self) -> Option<RawRouting> {
        let guard = self.cache.entry.lock().unwrap_or_else(|e| e.into_inner());
        let entry = guard.as_ref()?;
        (entry.domain.as_ref() == self.domain
            && entry.uri == self.uri
            && entry.root == self.root
            && entry.metadata == *self.metadata)
            .then(|| entry.routing.clone())
    }

    pub(super) fn publish(self, routing: &RawRouting) {
        if routing.files.bundle.rows > self.cache.max_rows {
            return;
        }
        let entry = Entry {
            metadata: self.metadata.clone(),
            root: self.root.to_owned(),
            domain: self.domain.into(),
            uri: self.uri,
            routing: routing.clone(),
        };
        // Native teardown and lease cleanup can block. Release the mutex first.
        let previous = self
            .cache
            .entry
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .replace(entry);
        drop(previous);
    }
}
