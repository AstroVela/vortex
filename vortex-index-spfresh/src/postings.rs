// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::ops::Range;

use futures::StreamExt;
use futures::TryStreamExt;
use futures::stream;
use vortex_buffer::Alignment;
use vortex_buffer::ByteBuffer;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_error::vortex_err;
use vortex_io::VortexReadAt;
use vortex_io::read_at_bounded;

/// Matches SpFreshPostingRange in bridge.h.
#[derive(Clone, Copy)]
#[repr(C)]
pub(crate) struct PostingRange {
    pub(crate) offset: u64,
    pub(crate) length: u32,
    record_offset: u32,
    records: u32,
}

pub(crate) async fn read_postings(
    reader: &dyn VortexReadAt,
    object_size: u64,
    ranges: &[PostingRange],
) -> VortexResult<Vec<ByteBuffer>> {
    if ranges.is_empty() {
        return Ok(Vec::new());
    }
    let mut ordered = Vec::with_capacity(ranges.len());
    for (ordinal, range) in ranges.iter().enumerate() {
        let end = range
            .offset
            .checked_add(u64::from(range.length))
            .ok_or_else(|| vortex_err!("SPFresh posting range overflow"))?;
        if range.length == 0 || end > object_size {
            vortex_bail!("Invalid SPFresh posting range");
        }
        ordered.push((ordinal, range.offset..end));
    }
    ordered.sort_unstable_by_key(|(_, range)| range.start);
    let read_limit = reader
        .max_read_size()
        .map_or(usize::MAX, |limit| limit.get());
    let max_group = read_limit.min(1 << 20) as u64;

    // Each group covers a contiguous union; entries still refer to their original probe.
    let mut groups: Vec<(Range<u64>, Range<usize>)> = Vec::new();
    for (i, (_, range)) in ordered.iter().enumerate() {
        if let Some((union, members)) = groups.last_mut() {
            let end = union.end.max(range.end);
            if range.start <= union.end && end - union.start <= max_group {
                union.end = end;
                members.end = i + 1;
                continue;
            }
        }
        groups.push((range.clone(), i..i + 1));
    }

    let physical = groups
        .iter()
        .map(|(range, _)| Ok((range.start, usize::try_from(range.end - range.start)?)))
        .collect::<VortexResult<Vec<_>>>()?;
    let alignment = Alignment::of::<f32>();
    let results = if physical.iter().any(|&(_, len)| len > read_limit) {
        vortex_ensure!(
            reader.size().await? == object_size,
            "Pinned posting length changed"
        );
        stream::iter(physical)
            .map(|(offset, length)| read_at_bounded(reader, offset, length, alignment))
            .buffered(reader.concurrency().clamp(1, 32))
            .try_collect::<Vec<_>>()
            .await?
    } else {
        reader
            .read_many_at_size(physical, alignment, 32, object_size)
            .await?
    };
    if results.len() != groups.len() {
        vortex_bail!("Wrong number of SPFresh posting buffers");
    }
    let mut buffers = vec![ByteBuffer::empty(); ranges.len()];
    for ((physical, members), result) in groups.into_iter().zip(results) {
        let start = physical.start;
        let bytes = result.try_into_host()?.await?;
        if bytes.len() != usize::try_from(physical.end - start)? {
            vortex_bail!("Short SPFresh posting read");
        }
        for (ordinal, range) in &ordered[members] {
            let begin = usize::try_from(range.start - start)?;
            let end = usize::try_from(range.end - start)?;
            buffers[*ordinal] = bytes.slice_with_alignment(begin..end, alignment);
        }
    }
    Ok(buffers)
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;

    use futures::executor::block_on;
    use futures::future::BoxFuture;
    use parking_lot::Mutex;
    use vortex_array::buffer::BufferHandle;
    use vortex_buffer::Alignment;
    use vortex_buffer::ByteBuffer;
    use vortex_error::VortexResult;
    use vortex_io::VortexReadAt;

    use super::PostingRange;
    use super::read_postings;

    struct Reader {
        bytes: ByteBuffer,
        reads: Mutex<Vec<(u64, usize)>>,
        short: bool,
        limit: Option<NonZeroUsize>,
    }

    impl VortexReadAt for Reader {
        fn max_read_size(&self) -> Option<NonZeroUsize> {
            self.limit
        }

        fn concurrency(&self) -> usize {
            2
        }
        fn size(&self) -> BoxFuture<'static, VortexResult<u64>> {
            self.bytes.size()
        }
        fn read_at(
            &self,
            offset: u64,
            length: usize,
            alignment: Alignment,
        ) -> BoxFuture<'static, VortexResult<BufferHandle>> {
            self.reads.lock().push((offset, length));
            assert!(self.limit.is_none_or(|limit| length <= limit.get()));
            self.bytes.read_at(
                offset,
                length - usize::from(self.short),
                alignment.max(Alignment::new(64)),
            )
        }
    }

    fn span(offset: u64, length: u32) -> PostingRange {
        PostingRange {
            offset,
            length,
            record_offset: 0,
            records: 0,
        }
    }

    #[test]
    fn coalesces_selected_bytes_in_probe_order_and_rejects_partial_reads() -> VortexResult<()> {
        let mut source = Reader {
            bytes: ByteBuffer::from((0u8..64).collect::<Vec<_>>()),
            reads: Mutex::default(),
            short: false,
            limit: None,
        };
        let ranges = [
            span(32, 8),
            span(4, 12),
            span(0, 8),
            span(16, 8),
            span(4, 12),
        ];
        let buffers = block_on(read_postings(&source, 64, &ranges))?;
        assert_eq!(*source.reads.get_mut(), [(0, 24), (32, 8)]);
        for (bytes, r) in buffers.iter().zip(ranges) {
            let begin = usize::try_from(r.offset)?;
            assert_eq!(
                bytes.as_slice(),
                &source.bytes[begin..begin + r.length as usize]
            );
        }
        assert_eq!(buffers[1].as_ptr(), buffers[4].as_ptr());
        source.reads.get_mut().clear();
        for bad in [span(60, 8), span(u64::MAX, 1)] {
            assert!(block_on(read_postings(&source, 64, &[ranges[0], bad])).is_err());
        }
        for wrong_size in [63, 65] {
            assert!(block_on(read_postings(&source, wrong_size, &ranges)).is_err());
        }
        assert!(source.reads.get_mut().is_empty());
        source.short = true;
        assert!(block_on(read_postings(&source, 64, &ranges)).is_err());
        Ok(())
    }

    #[test]
    fn splits_long_postings_at_the_source_limit() -> VortexResult<()> {
        let source = Reader {
            bytes: ByteBuffer::from((0u8..64).collect::<Vec<_>>()),
            reads: Mutex::default(),
            short: false,
            limit: NonZeroUsize::new(8),
        };
        let ranges = [span(16, 12), span(0, 8), span(8, 8)];
        let buffers = block_on(read_postings(&source, 64, &ranges))?;
        let mut reads = source.reads.lock().clone();
        reads.sort_unstable();
        assert_eq!(reads, [(0, 8), (8, 8), (16, 8), (24, 4)]);
        for (buffer, range) in buffers.iter().zip(ranges) {
            let start = usize::try_from(range.offset)?;
            assert_eq!(
                buffer.as_slice(),
                &source.bytes[start..start + range.length as usize]
            );
        }
        Ok(())
    }
}
