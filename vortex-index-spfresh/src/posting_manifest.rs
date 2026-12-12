// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::fs::File;
use std::io::Read;
use std::path::Path;

use base16ct::HexDisplay;
use ring::digest;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_err;
use vortex_index::IndexArtifact;

pub(crate) const ROUTING: &str = "spfresh/native/routing.bin";
pub(crate) const HASHES: &str = "spfresh/posting-pages.sha256";
pub(crate) const PAGE: usize = 4096;
const MAGIC: &[u8; 8] = b"VXSPH001";
const HEADER: usize = 80;

fn fingerprint(raw: &[u8]) -> String {
    format!("sha256:{:x}", HexDisplay(raw))
}

fn encoded_size(posting_size: u64) -> u64 {
    HEADER as u64 + 32 * posting_size.div_ceil(PAGE as u64)
}

pub(crate) fn routing_budget(posting_size: u64, available: u64) -> VortexResult<u64> {
    available
        .checked_sub(encoded_size(posting_size))
        .ok_or_else(|| vortex_err!("SPFresh page hashes exceed native artifact byte limit"))
}

/// Hash the same immutable bytes copied by the generation's artifact store.
pub(crate) fn seal(path: &Path, object: &IndexArtifact, routing: &[u8]) -> VortexResult<Vec<u8>> {
    let mut input = File::open(path)?;
    if input.metadata()?.len() != object.size {
        vortex_bail!("SPFresh postings changed during import");
    }
    let mut out = Vec::from(*MAGIC);
    out.extend_from_slice(&object.size.to_le_bytes());
    out.resize(HEADER, 0);
    let mut full = digest::Context::new(&digest::SHA256);
    let mut remaining = object.size;
    let mut page = [0; PAGE];
    while remaining != 0 {
        let len = usize::try_from(remaining.min(PAGE as u64))?;
        input.read_exact(&mut page[..len])?;
        full.update(&page[..len]);
        out.extend_from_slice(digest::digest(&digest::SHA256, &page[..len]).as_ref());
        remaining -= len as u64;
    }
    let hash = full.finish();
    if input.read(&mut page[..1])? != 0 || fingerprint(hash.as_ref()) != object.checksum {
        vortex_bail!("SPFresh postings changed during import");
    }
    out[16..48].copy_from_slice(hash.as_ref());
    out[48..HEADER].copy_from_slice(digest::digest(&digest::SHA256, routing).as_ref());
    Ok(out)
}

#[cfg(feature = "native")]
pub(crate) struct PostingManifest {
    pub(crate) size: u64,
    bytes: bytes::Bytes,
    #[cfg(feature = "tiered-cache")]
    integrity: std::sync::OnceLock<String>,
}

#[cfg(feature = "native")]
impl PostingManifest {
    pub(crate) fn parse(
        bytes: bytes::Bytes,
        object: &IndexArtifact,
        routing: &IndexArtifact,
    ) -> VortexResult<Self> {
        if bytes.len() as u64 != encoded_size(object.size)
            || &bytes[..8] != MAGIC
            || bytes[8..16] != object.size.to_le_bytes()
            || fingerprint(&bytes[16..48]) != object.checksum
            || fingerprint(&bytes[48..HEADER]) != routing.checksum
        {
            vortex_bail!("Posting page manifest does not match the sealed artifact");
        }
        Ok(Self {
            size: object.size,
            bytes,
            #[cfg(feature = "tiered-cache")]
            integrity: std::sync::OnceLock::new(),
        })
    }

    fn check_range(&self, offset: u64, len: usize) -> VortexResult<()> {
        let end = offset.checked_add(u64::try_from(len)?);
        if !offset.is_multiple_of(PAGE as u64)
            || end.is_none_or(|end| {
                end > self.size || (end != self.size && !end.is_multiple_of(PAGE as u64))
            })
        {
            vortex_bail!("Posting read is outside authenticated pages");
        }
        Ok(())
    }

    fn verify_pages(&self, offset: u64, data: &[u8]) -> VortexResult<()> {
        let start = usize::try_from(offset / PAGE as u64)?;
        for (i, bytes) in data.chunks(PAGE).enumerate() {
            let pos = HEADER + 32 * (start + i);
            if digest::digest(&digest::SHA256, bytes).as_ref() != &self.bytes[pos..pos + 32] {
                vortex_bail!(
                    "SPFresh posting page checksum mismatch at page {}",
                    start + i
                );
            }
        }
        Ok(())
    }

    #[cfg(feature = "tiered-cache")]
    pub(crate) fn verify(&self, offset: u64, data: &[u8]) -> VortexResult<()> {
        self.check_range(offset, data.len())?;
        self.verify_pages(offset, data)
    }

    #[cfg(feature = "tiered-cache")]
    pub(crate) fn integrity(&self) -> &str {
        self.integrity
            .get_or_init(|| fingerprint(digest::digest(&digest::SHA256, &self.bytes).as_ref()))
    }
}

#[cfg(feature = "native")]
mod reader {
    use std::sync::Arc;

    use futures::FutureExt;
    use futures::future::BoxFuture;
    use vortex_array::buffer::BufferHandle;
    use vortex_buffer::Alignment;
    use vortex_error::VortexResult;
    use vortex_error::vortex_bail;
    use vortex_io::ReadAuthorization;
    use vortex_io::VortexReadAt;
    use vortex_io::read_at_bounded;

    use super::PostingManifest;

    pub(crate) struct VerifiedPostings {
        pub(crate) source: Arc<dyn VortexReadAt>,
        pub(crate) manifest: Arc<PostingManifest>,
    }

    impl VortexReadAt for VerifiedPostings {
        fn read_authorization(&self) -> Option<Arc<ReadAuthorization>> {
            self.source.read_authorization()
        }

        fn uses_tiered_cache(&self) -> bool {
            self.source.uses_tiered_cache()
        }

        fn concurrency(&self) -> usize {
            self.source.concurrency()
        }

        fn size(&self) -> BoxFuture<'static, VortexResult<u64>> {
            futures::future::ready(Ok(self.manifest.size)).boxed()
        }

        fn read_at(
            &self,
            offset: u64,
            length: usize,
            alignment: Alignment,
        ) -> BoxFuture<'static, VortexResult<BufferHandle>> {
            let source = Arc::clone(&self.source);
            let manifest = Arc::clone(&self.manifest);
            async move {
                manifest.check_range(offset, length)?;
                let bytes = read_at_bounded(source.as_ref(), offset, length, alignment)
                    .await?
                    .try_into_host()?
                    .await?;
                if bytes.len() != length {
                    vortex_bail!("Short version-pinned posting read");
                }
                manifest.verify_pages(offset, bytes.as_slice())?;
                Ok(BufferHandle::new_host(bytes))
            }
            .boxed()
        }
    }
}

#[cfg(feature = "native")]
pub(crate) use reader::VerifiedPostings;

#[cfg(test)]
#[cfg(feature = "native")]
mod tests {
    use std::io::Write;

    use bytes::Bytes;

    use super::*;

    fn artifact(path: &str, data: &[u8]) -> IndexArtifact {
        IndexArtifact {
            path: path.to_owned(),
            size: data.len() as u64,
            checksum: fingerprint(digest::digest(&digest::SHA256, data).as_ref()),
        }
    }

    #[test]
    fn manifest_binds_routing_payload_and_partial_last_page() -> VortexResult<()> {
        let mut input = tempfile::NamedTempFile::new()?;
        let postings = vec![0xab; PAGE + 7];
        input.write_all(&postings)?;
        let object = artifact("postings", &postings);
        let directory = artifact("routing", b"directory");
        let bytes: Bytes = seal(input.path(), &object, b"directory")?.into();
        let manifest = PostingManifest::parse(bytes.clone(), &object, &directory)?;
        #[cfg(feature = "tiered-cache")]
        {
            let mut inconsistent_pages = bytes.to_vec();
            inconsistent_pages[HEADER] ^= 1;
            let other = PostingManifest::parse(inconsistent_pages.into(), &object, &directory)?;
            assert_ne!(manifest.integrity(), other.integrity());
            assert!(other.verify_pages(0, &postings[..PAGE]).is_err());
        }
        manifest.check_range(PAGE as u64, 7)?;
        manifest.verify_pages(PAGE as u64, &postings[PAGE..])?;
        assert!(manifest.check_range(1, PAGE).is_err());
        assert!(manifest.check_range(PAGE as u64, 8).is_err());
        assert!(manifest.check_range(0, PAGE - 1).is_err());
        assert!(manifest.verify_pages(PAGE as u64, &[0; 7]).is_err());
        assert!(
            PostingManifest::parse(bytes.clone(), &object, &artifact("routing", b"other dir"))
                .is_err()
        );
        assert!(
            PostingManifest::parse(bytes.slice(..bytes.len() - 1), &object, &directory).is_err()
        );
        assert!(
            seal(
                input.path(),
                &artifact("postings", &vec![0xcc; postings.len()]),
                b"directory"
            )
            .is_err()
        );
        Ok(())
    }
}
