// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! The only unsafe boundary; callers validate bundles before handing them to C++.

use std::ffi::CString;
use std::ffi::c_char;
use std::ffi::c_void;
use std::fmt;
use std::io;
use std::os::unix::ffi::OsStrExt;
use std::path::Path;
use std::ptr::NonNull;
use std::sync::Arc;
use std::sync::LazyLock;

use tokio::runtime::Builder as RuntimeBuilder;
use tokio::runtime::Runtime;
use vortex_buffer::ByteBuffer;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_err;
use vortex_io::VortexReadAt;
use vortex_io::runtime::BlockingRuntime;
use vortex_io::runtime::tokio::TokioRuntime;
use vortex_io::std_file::DEFAULT_CONCURRENCY;
use vortex_io::std_file::FileReadAt;

use crate::SpFreshBuildOptions;
use crate::SpFreshBundle;
use crate::postings::PostingRange;
use crate::postings::read_postings;

#[repr(C)]
struct PostingBuffer {
    data: *const u8,
    length: u64,
}

unsafe extern "C" {
    fn vortex_spfresh_build(
        root: *const c_char,
        vectors: *const f32,
        dimension: u32,
        rows: u32,
        heads: u32,
        posting_pages: u32,
        replicas: u32,
        error: *mut c_char,
    ) -> i32;
    fn vortex_spfresh_open(
        root: *const c_char,
        dimension: u32,
        rows: u32,
        posting_pages: u32,
        handle: *mut *mut c_void,
        error: *mut c_char,
    ) -> i32;
    fn vortex_spfresh_open_routed(
        root: *const c_char,
        dimension: u32,
        rows: u32,
        posting_pages: u32,
        posting_bytes: u64,
        handle: *mut *mut c_void,
        error: *mut c_char,
    ) -> i32;
    fn vortex_spfresh_prepare(
        handle: *mut c_void,
        query: *const f32,
        dimension: u32,
        k: u32,
        max_check: u32,
        probes: u32,
        pages: u32,
        allowed: *const u8,
        allowed_bytes: u32,
        plan: *mut *mut c_void,
        ranges: *mut *const PostingRange,
        count: *mut u32,
        error: *mut c_char,
    ) -> i32;
    fn vortex_spfresh_score(
        plan: *mut c_void,
        buffers: *const PostingBuffer,
        count: u32,
        k: u32,
        ids: *mut i32,
        distances: *mut f32,
        error: *mut c_char,
    ) -> i32;
    fn vortex_spfresh_free_plan(plan: *mut c_void);
    fn vortex_spfresh_search_heads(
        handle: *mut c_void,
        query: *const f32,
        dimension: u32,
        max_check: u32,
        probes: u32,
        heads: *mut i32,
        error: *mut c_char,
    ) -> i32;
    fn vortex_spfresh_close(handle: *mut c_void);
}

pub(crate) struct Native {
    handle: NonNull<c_void>,
    bundle: SpFreshBundle,
}

pub(crate) struct RawIndex {
    native: Arc<Native>,
    postings: Arc<dyn VortexReadAt>,
    posting_bytes: u64,
}

impl fmt::Debug for RawIndex {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RawIndex")
            .field("native", &self.native)
            .field("posting_bytes", &self.posting_bytes)
            .finish_non_exhaustive()
    }
}

impl fmt::Debug for Native {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Native")
            .field("bundle", &self.bundle)
            .finish_non_exhaustive()
    }
}

struct Prepared<'a> {
    native: &'a Native,
    plan: NonNull<c_void>,
    ranges: Vec<PostingRange>,
    k: u32,
}

// SAFETY: the plan contains owned data, no TLS, and a handle kept alive by native.
// Scoring takes exclusive ownership. A pending plan can be dropped on any thread.
unsafe impl Send for Prepared<'_> {}

impl Drop for Prepared<'_> {
    fn drop(&mut self) {
        // SAFETY: prepare transferred this plan exactly once. Its originating handle is live.
        unsafe { vortex_spfresh_free_plan(self.plan.as_ptr()) };
    }
}

// SAFETY: the C++ bridge serializes handle access during its CPU phases and
// detaches handle-owned workspaces from upstream TLS at every call boundary.
// Posting reads use an independent Send + Sync source. CPU calls have no thread affinity.
unsafe impl Send for Native {}
// SAFETY: shared Rust access only invokes those serialized C++ entrypoints. Drop
// requires exclusive ownership, so no call can race handle destruction.
unsafe impl Sync for Native {}

fn result(code: i32, error: &[u8; 1024]) -> VortexResult<()> {
    if code != 0 {
        let end = error
            .iter()
            .position(|byte| *byte == 0)
            .unwrap_or(error.len());
        vortex_bail!("SPFresh native: {}", String::from_utf8_lossy(&error[..end]));
    }
    Ok(())
}

impl Native {
    pub(crate) fn build(
        root: &Path,
        vectors: &[f32],
        bundle: SpFreshBundle,
        options: &SpFreshBuildOptions,
    ) -> VortexResult<()> {
        bundle.validate()?;
        options.validate(bundle.rows)?;
        if options.dimension != bundle.dimension
            || options.posting_page_limit != bundle.posting_page_limit
            || (bundle.rows as usize).checked_mul(bundle.dimension as usize) != Some(vectors.len())
        {
            vortex_bail!("Invalid native build vector shape");
        }
        let path = CString::new(root.as_os_str().as_bytes()).map_err(|err| vortex_err!("{err}"))?;
        let mut error = [0u8; 1024];
        // SAFETY: dimensions match the live input slice. The synchronous, serialized
        // L2 build borrows but never mutates or retains it. Scratch is private and
        // the error buffer is 1024 bytes; the bridge catches native exceptions.
        let code = unsafe {
            vortex_spfresh_build(
                path.as_ptr(),
                vectors.as_ptr(),
                bundle.dimension,
                bundle.rows,
                options.head_count,
                options.posting_page_limit,
                options.replicas,
                error.as_mut_ptr().cast(),
            )
        };
        result(code, &error)
    }

    pub(crate) fn open(root: &Path, bundle: SpFreshBundle) -> VortexResult<Self> {
        Self::open_handle(root, bundle, None)
    }
    pub(crate) fn open_routed(
        root: &Path,
        bundle: SpFreshBundle,
        posting_bytes: u64,
    ) -> VortexResult<Self> {
        Self::open_handle(root, bundle, Some(posting_bytes))
    }

    fn open_handle(
        root: &Path,
        bundle: SpFreshBundle,
        sealed_posting_bytes: Option<u64>,
    ) -> VortexResult<Self> {
        bundle.validate()?;
        let path = CString::new(root.as_os_str().as_bytes()).map_err(|err| vortex_err!("{err}"))?;
        let mut error = [0u8; 1024];
        let mut handle = std::ptr::null_mut();
        // SAFETY: path and output buffers live across the call. The caller holds
        // a verified lease of the validated native bundle; C++ catches exceptions.
        let code = unsafe {
            if let Some(posting_bytes) = sealed_posting_bytes {
                vortex_spfresh_open_routed(
                    path.as_ptr(),
                    bundle.dimension,
                    bundle.rows,
                    bundle.posting_page_limit,
                    posting_bytes,
                    &raw mut handle,
                    error.as_mut_ptr().cast(),
                )
            } else {
                vortex_spfresh_open(
                    path.as_ptr(),
                    bundle.dimension,
                    bundle.rows,
                    bundle.posting_page_limit,
                    &raw mut handle,
                    error.as_mut_ptr().cast(),
                )
            }
        };
        result(code, &error)?;
        Ok(Self {
            handle: NonNull::new(handle).ok_or_else(|| vortex_err!("Null SPFresh handle"))?,
            bundle,
        })
    }

    pub(crate) fn search_heads(
        &self,
        query: &[f32],
        max_check: u32,
        probes: u32,
    ) -> VortexResult<Vec<u32>> {
        if query.len() != self.bundle.dimension as usize
            || query.iter().any(|x| !x.is_finite())
            || !(1..=4096).contains(&probes)
            || max_check < probes
            || max_check > 1_048_576
        {
            vortex_bail!("Invalid SPFresh head query");
        }
        let mut heads = vec![-1i32; probes as usize];
        let mut error = [0u8; 1024];
        // SAFETY: live serialized handle, dimension-sized query, probes-sized
        // output and 1024-byte error buffer. No borrowed pointer survives return.
        let code = unsafe {
            vortex_spfresh_search_heads(
                self.handle.as_ptr(),
                query.as_ptr(),
                self.bundle.dimension,
                max_check,
                probes,
                heads.as_mut_ptr(),
                error.as_mut_ptr().cast(),
            )
        };
        result(code, &error)?;
        heads
            .into_iter()
            .filter(|id| *id != -1)
            .map(|id| {
                let id = u32::try_from(id)?;
                if id >= self.bundle.rows {
                    vortex_bail!("SPFresh head ID outside row domain");
                }
                Ok(id)
            })
            .collect()
    }
}

impl RawIndex {
    pub(crate) fn bind(
        native: Arc<Native>,
        postings: Arc<dyn VortexReadAt>,
        posting_bytes: u64,
    ) -> Self {
        Self {
            native,
            postings,
            posting_bytes,
        }
    }

    #[cfg(test)]
    pub(crate) fn open(root: &Path, bundle: SpFreshBundle) -> VortexResult<Self> {
        let posting_bytes = std::fs::metadata(root.join("postings.bin"))?.len();
        Ok(Self {
            native: Arc::new(Native::open(root, bundle)?),
            postings: Self::local_postings(root)?,
            posting_bytes,
        })
    }

    pub(crate) fn local_postings(root: &Path) -> VortexResult<Arc<dyn VortexReadAt>> {
        // A synchronous caller may drive search from the last worker in its own blocking pool.
        // Check the posting length and read its ranges on a dedicated blocking pool.
        // Keep the pool and its weak-handle adapter alive across generations.
        static IO: LazyLock<io::Result<(Runtime, TokioRuntime)>> = LazyLock::new(|| {
            let pool = RuntimeBuilder::new_current_thread()
                .max_blocking_threads(DEFAULT_CONCURRENCY)
                .thread_name("vortex-spfresh-io")
                .build()?;
            let adapter = TokioRuntime::from(pool.handle());
            Ok((pool, adapter))
        });
        let (_, io) = IO
            .as_ref()
            .map_err(|e| vortex_err!("SPFresh posting I/O pool: {e}"))?;
        Ok(Arc::new(FileReadAt::open(
            root.join("postings.bin"),
            io.handle(),
        )?))
    }

    #[cfg(test)]
    pub(crate) async fn search(
        &self,
        queries: &[f32],
        k: u32,
        max_check: u32,
        internal_results: u32,
        search_pages: u32,
    ) -> VortexResult<Vec<Vec<(u32, f32)>>> {
        self.search_filtered(queries, k, max_check, internal_results, search_pages, None)
            .await
    }

    pub(crate) async fn search_filtered(
        &self,
        queries: &[f32],
        k: u32,
        max_check: u32,
        probes: u32,
        pages: u32,
        allowed: Option<&[u8]>,
    ) -> VortexResult<Vec<Vec<(u32, f32)>>> {
        let dimension = self.native.bundle.dimension as usize;
        if queries.is_empty() || !queries.len().is_multiple_of(dimension) {
            vortex_bail!("Invalid native query shape");
        }
        let mut hits = Vec::with_capacity(queries.len() / dimension);
        for query in queries.chunks_exact(dimension) {
            let plan = self
                .native
                .prepare(query, k, max_check, probes, pages, allowed)?;
            let buffers =
                read_postings(self.postings.as_ref(), self.posting_bytes, &plan.ranges).await?;
            hits.push(plan.score(&buffers)?);
        }
        Ok(hits)
    }
}

impl Native {
    fn prepare(
        &self,
        query: &[f32],
        k: u32,
        max_check: u32,
        probes: u32,
        pages: u32,
        allowed: Option<&[u8]>,
    ) -> VortexResult<Prepared<'_>> {
        if query.len() != self.bundle.dimension as usize
            || allowed.is_some_and(|mask| mask.len() != self.bundle.rows.div_ceil(8) as usize)
        {
            vortex_bail!("Invalid native query or bitmap length");
        }
        let mut error = [0u8; 1024];
        let mut raw = std::ptr::null_mut();
        let mut ranges = std::ptr::null();
        let mut count = 0;
        // SAFETY: input lengths match the declared shape. C++ copies the query and bitmap.
        // All writable outputs and the 1024-byte error buffer live for the call.
        let code = unsafe {
            vortex_spfresh_prepare(
                self.handle.as_ptr(),
                query.as_ptr(),
                self.bundle.dimension,
                k,
                max_check,
                probes,
                pages,
                allowed.map_or(std::ptr::null(), |m| m.as_ptr()),
                allowed.map_or(0, |_| self.bundle.rows.div_ceil(8)),
                &raw mut raw,
                &raw mut ranges,
                &raw mut count,
                error.as_mut_ptr().cast(),
            )
        };
        result(code, &error)?;
        let mut plan = Prepared {
            native: self,
            plan: NonNull::new(raw).ok_or_else(|| vortex_err!("Null SPFresh plan"))?,
            k,
            ranges: Vec::new(),
        };
        if count > probes || (count != 0 && ranges.is_null()) {
            vortex_bail!("Invalid SPFresh plan range count");
        }
        if count != 0 {
            // SAFETY: the live native plan owns count contiguous initialized range descriptors.
            plan.ranges = unsafe { std::slice::from_raw_parts(ranges, count as usize) }.to_vec();
        }
        Ok(plan)
    }
}

impl Prepared<'_> {
    fn score(self, buffers: &[ByteBuffer]) -> VortexResult<Vec<(u32, f32)>> {
        if buffers.len() != self.ranges.len() {
            vortex_bail!("SPFresh plan buffer count mismatch");
        }
        let buffers: Vec<_> = buffers
            .iter()
            .map(|bytes| PostingBuffer {
                data: bytes.as_ptr(),
                length: bytes.len() as u64,
            })
            .collect();
        let count = u32::try_from(buffers.len())?;
        let mut ids = vec![-1; self.k as usize];
        let mut distances = vec![0.0; self.k as usize];
        let mut error = [0u8; 1024];
        // SAFETY: this call consumes a live plan once. Buffer handles retain the backing bytes
        // through the call. C++ checks each length and alignment before reading any records.
        // Both result arrays hold k elements. The native scorer retains no supplied pointer.
        let code = unsafe {
            vortex_spfresh_score(
                self.plan.as_ptr(),
                buffers.as_ptr(),
                count,
                self.k,
                ids.as_mut_ptr(),
                distances.as_mut_ptr(),
                error.as_mut_ptr().cast(),
            )
        };
        result(code, &error)?;
        ids.into_iter()
            .zip(distances)
            .filter(|&(id, _)| id != -1)
            .map(|(id, distance)| {
                let id = u32::try_from(id)?;
                if id >= self.native.bundle.rows || !distance.is_finite() || distance < 0.0 {
                    vortex_bail!("Invalid SPFresh native result");
                }
                Ok((id, distance))
            })
            .collect()
    }
}

impl Drop for Native {
    fn drop(&mut self) {
        // SAFETY: this handle was returned by open, is owned solely by self, and
        // cannot have outstanding calls when its final Rust owner is dropped.
        unsafe { vortex_spfresh_close(self.handle.as_ptr()) };
    }
}

#[cfg(test)]
mod tests;
