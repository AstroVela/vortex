// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::num::NonZeroUsize;
use std::sync::Arc;

use futures::FutureExt;
use futures::future::BoxFuture;
use vortex::array::buffer::BufferHandle;
use vortex::buffer::Alignment;
use vortex::error::VortexResult;
use vortex::io::CoalesceConfig;
use vortex::io::ReadAuthorization;
use vortex::io::VortexReadAt;

use crate::stream::VortexCudaStream;

/// A wrapper that uses an allocator to produce the returned buffer handle.
#[derive(Clone)]
pub struct CopyDeviceReadAt<T: VortexReadAt + Clone> {
    read: T,
    stream: VortexCudaStream,
}

impl<T: VortexReadAt + Clone> CopyDeviceReadAt<T> {
    pub fn new(read: T, stream: VortexCudaStream) -> Self {
        Self { read, stream }
    }
}

impl<T: VortexReadAt + Clone> VortexReadAt for CopyDeviceReadAt<T> {
    fn uri(&self) -> Option<&Arc<str>> {
        self.read.uri()
    }

    fn read_authorization(&self) -> Option<Arc<ReadAuthorization>> {
        self.read.read_authorization()
    }

    fn max_read_size(&self) -> Option<NonZeroUsize> {
        self.read.max_read_size()
    }

    fn uses_tiered_cache(&self) -> bool {
        self.read.uses_tiered_cache()
    }

    fn coalesce_config(&self) -> Option<CoalesceConfig> {
        self.read.coalesce_config()
    }

    fn concurrency(&self) -> usize {
        self.read.concurrency()
    }

    fn size(&self) -> BoxFuture<'static, VortexResult<u64>> {
        self.read.size()
    }

    fn read_at(
        &self,
        offset: u64,
        length: usize,
        alignment: Alignment,
    ) -> BoxFuture<'static, VortexResult<BufferHandle>> {
        let read = self.read.clone();
        let stream = self.stream.clone();
        async move {
            let handle = read.read_at(offset, length, alignment).await?;
            let handle = if handle.is_on_device() {
                handle
            } else {
                stream.copy_to_device(handle.as_host().clone())?.await?
            };
            if let Some(authorize) = read.read_authorization() {
                authorize().await?;
            }
            Ok(handle)
        }
        .boxed()
    }
}
