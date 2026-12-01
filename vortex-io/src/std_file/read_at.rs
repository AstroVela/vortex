// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::fs::File;
use std::io;
#[cfg(all(not(unix), not(windows)))]
use std::io::Read;
#[cfg(all(not(unix), not(windows)))]
use std::io::Seek;
#[cfg(unix)]
use std::os::unix::fs::FileExt;
#[cfg(windows)]
use std::os::windows::fs::FileExt;
use std::path::Path;
use std::sync::Arc;
use std::sync::Weak;

use futures::FutureExt;
use futures::future::BoxFuture;
use vortex_array::buffer::BufferHandle;
use vortex_array::memory::DefaultHostAllocator;
use vortex_array::memory::HostAllocator;
use vortex_array::memory::HostAllocatorRef;
use vortex_buffer::Alignment;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_err;
use vortex_utils::parallelism::get_available_parallelism;

use crate::CoalesceConfig;
use crate::VortexReadAt;
use crate::read_at::check_concurrency;
use crate::read_at::verify_size;
use crate::runtime::Handle;

/// Read exactly `buffer.len()` bytes from `file` starting at `offset`.
/// This is a platform-specific helper that uses the most efficient method available.
#[cfg(not(target_arch = "wasm32"))]
pub fn read_exact_at(file: &File, buffer: &mut [u8], offset: u64) -> io::Result<()> {
    #[cfg(unix)]
    {
        file.read_exact_at(buffer, offset)
    }
    #[cfg(windows)]
    {
        let mut bytes_read = 0;
        while bytes_read < buffer.len() {
            let read = file.seek_read(&mut buffer[bytes_read..], offset + bytes_read as u64)?;
            if read == 0 {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "failed to fill whole buffer",
                ));
            }
            bytes_read += read;
        }
        Ok(())
    }
    #[cfg(all(not(unix), not(windows)))]
    {
        use std::io::SeekFrom;
        let mut file_ref = file;
        file_ref.seek(SeekFrom::Start(offset))?;
        file_ref.read_exact(buffer)
    }
}

/// Default number of concurrent requests to allow for local file I/O.
pub const DEFAULT_CONCURRENCY: usize = 32;

/// An adapter type wrapping a [`File`] to implement [`VortexReadAt`].
pub struct FileReadAt {
    uri: Arc<str>,
    file: Arc<File>,
    handle: Handle,
    allocator: HostAllocatorRef,
}

impl FileReadAt {
    /// Open a file for reading.
    pub fn open(path: impl AsRef<Path>, handle: Handle) -> VortexResult<Self> {
        Self::open_with_allocator(path, handle, Arc::new(DefaultHostAllocator))
    }

    /// Open a file for reading using a custom writable buffer allocator.
    pub fn open_with_allocator(
        path: impl AsRef<Path>,
        handle: Handle,
        allocator: HostAllocatorRef,
    ) -> VortexResult<Self> {
        let path = path.as_ref();
        let uri = path.to_string_lossy().to_string().into();
        let file = Arc::new(File::open(path)?);
        Ok(Self {
            uri,
            file,
            handle,
            allocator,
        })
    }
}

impl VortexReadAt for FileReadAt {
    fn uri(&self) -> Option<&Arc<str>> {
        Some(&self.uri)
    }

    fn coalesce_config(&self) -> Option<CoalesceConfig> {
        Some(CoalesceConfig::file())
    }

    fn concurrency(&self) -> usize {
        DEFAULT_CONCURRENCY
    }

    fn size(&self) -> BoxFuture<'static, VortexResult<u64>> {
        let file = Arc::clone(&self.file);
        async move { Ok(file.metadata()?.len()) }.boxed()
    }

    fn read_at(
        &self,
        offset: u64,
        length: usize,
        alignment: Alignment,
    ) -> BoxFuture<'static, VortexResult<BufferHandle>> {
        let file = Arc::clone(&self.file);
        let handle = self.handle.clone();
        let allocator = Arc::clone(&self.allocator);
        async move {
            handle
                .spawn_blocking(move || {
                    let mut buffer = allocator.allocate(length, alignment)?;
                    read_exact_at(&file, buffer.as_mut_slice(), offset)?;
                    Ok(BufferHandle::new_host(buffer.freeze()))
                })
                .await
        }
        .boxed()
    }

    fn read_many(
        &self,
        ranges: Vec<(u64, usize)>,
        alignment: Alignment,
        max_concurrency: usize,
    ) -> BoxFuture<'_, VortexResult<Vec<BufferHandle>>> {
        self.read_batches(ranges, alignment, max_concurrency, None)
            .boxed()
    }

    fn read_many_at_size(
        &self,
        ranges: Vec<(u64, usize)>,
        alignment: Alignment,
        max_concurrency: usize,
        expected_size: u64,
    ) -> BoxFuture<'_, VortexResult<Vec<BufferHandle>>> {
        self.read_batches(ranges, alignment, max_concurrency, Some(expected_size))
            .boxed()
    }
}

impl FileReadAt {
    async fn read_batches(
        &self,
        ranges: Vec<(u64, usize)>,
        alignment: Alignment,
        max_concurrency: usize,
        mut expected_size: Option<u64>,
    ) -> VortexResult<Vec<BufferHandle>> {
        check_concurrency(max_concurrency)?;
        if ranges.is_empty() {
            if let Some(expected) = expected_size {
                let file = Arc::clone(&self.file);
                self.handle
                    .spawn_blocking(move || verify_size(expected, file.metadata()?.len()))
                    .await?;
            }
            return Ok(Vec::new());
        }
        // The file worker reads each chunk serially. Keep several chunks in flight on
        // multicore nodes without scheduling an individual task per file range.
        let workers = get_available_parallelism()
            .unwrap_or(1)
            .min(max_concurrency)
            .min(4);
        let chunk_len = ranges.len().div_ceil(workers).max(8);
        let caller = Arc::new(());
        let mut tasks = Vec::with_capacity(workers);
        for chunk in ranges.chunks(chunk_len) {
            let file = Arc::clone(&self.file);
            let allocator = Arc::clone(&self.allocator);
            let batch = chunk.to_vec();
            let waiting = Arc::downgrade(&caller);
            // One worker checks the descriptor for the entire batch.
            let expected = expected_size.take();
            tasks.push(self.handle.spawn_blocking(move || {
                if let Some(expected) = expected {
                    verify_size(expected, file.metadata()?.len())?;
                }
                read_file_batch(&file, allocator.as_ref(), batch, alignment, &waiting)
            }));
        }
        let result = futures::future::try_join_all(tasks).await;
        drop(caller);
        Ok(result?.into_iter().flatten().collect())
    }
}

fn read_file_batch(
    file: &File,
    allocator: &dyn HostAllocator,
    batch: Vec<(u64, usize)>,
    alignment: Alignment,
    waiting: &Weak<()>,
) -> VortexResult<Vec<BufferHandle>> {
    if waiting.strong_count() == 0 {
        vortex_bail!("Local range read cancelled");
    }
    let mut total = 0usize;
    let mut spans = Vec::with_capacity(batch.len());
    for (offset, len) in batch {
        let start = total
            .checked_next_multiple_of(*alignment)
            .ok_or_else(|| vortex_err!("Local range alignment overflow"))?;
        total = start
            .checked_add(len)
            .ok_or_else(|| vortex_err!("Local range size overflow"))?;
        spans.push((offset, start..total));
    }
    std::alloc::Layout::from_size_align(total, *alignment)
        .map_err(|err| vortex_err!("Invalid local read allocation: {err}"))?;
    let mut storage = allocator.allocate(total, alignment)?;
    let data = storage.as_mut_slice();
    let mut previous = 0;
    for (offset, span) in &spans {
        if waiting.strong_count() == 0 {
            vortex_bail!("Local range read cancelled");
        }
        data[previous..span.start].fill(0);
        read_exact_at(file, &mut data[span.clone()], *offset)?;
        previous = span.end;
    }
    let bytes = storage.freeze();
    Ok(spans
        .into_iter()
        .map(|(_, span)| BufferHandle::new_host(bytes.slice_with_alignment(span, alignment)))
        .collect::<Vec<_>>())
}
