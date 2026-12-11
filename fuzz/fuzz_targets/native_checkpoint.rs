#![no_main]

use std::io;

use libfuzzer_sys::fuzz_target;
use qatq::{
    checkpoint::archive::RangeRead,
    checkpoint::native::{
        decode_block, decode_block_with_jobs, encode_dense_indexed_subblocks,
        encode_indexed_subblocks, encode_subblocks, SubblockReader,
    },
    TensorDType,
};

struct Memory<'a>(&'a [u8]);

impl RangeRead for Memory<'_> {
    fn read_exact_at(&mut self, offset: u64, out: &mut [u8]) -> io::Result<()> {
        let offset = usize::try_from(offset).map_err(io::Error::other)?;
        let bytes = self
            .0
            .get(offset..)
            .and_then(|tail| tail.get(..out.len()))
            .ok_or(io::ErrorKind::UnexpectedEof)?;
        out.copy_from_slice(bytes);
        Ok(())
    }
}

fuzz_target!(|data: &[u8]| {
    let _ = decode_block(data);
    let Some((&flags, tail)) = data.split_first() else {
        return;
    };
    let len = tail.len().min(128 * 1024) & !1;
    if len == 0 {
        return;
    }
    let raw = &tail[..len];
    let dtype = if flags & 1 == 0 {
        TensorDType::F16
    } else {
        TensorDType::BF16
    };
    let encode = match (flags >> 1) & 3 {
        0 => encode_subblocks,
        1 => encode_indexed_subblocks,
        _ => encode_dense_indexed_subblocks,
    };
    let (mut artifact, root) = encode(raw, dtype).expect("valid typed input");
    let jobs = 1 + usize::from(flags >> 4) % 4;
    assert_eq!(
        decode_block_with_jobs(&artifact, jobs).expect("native round trip"),
        (dtype, raw.to_vec())
    );
    if flags & 8 != 0 {
        let start = usize::from(flags) % (raw.len() / 2);
        let end = (start + 32).min(raw.len() / 2);
        let expected = &raw[start * 2..end * 2];
        let mut reader =
            SubblockReader::open(Memory(&artifact), artifact.len() as u64, &root).unwrap();
        assert_eq!(reader.read_values(start..end).unwrap(), expected);
        let (slice, _) = reader.export_values(start..end).unwrap();
        assert_eq!(decode_block(&slice).unwrap(), (dtype, expected.to_vec()));
    }
    // Indexed artifacts authenticate the payload bytes. Legacy artifacts
    // authenticate decoded bits and may admit another equivalent encoding.
    let index = match tail.first_chunk::<4>() {
        Some(position) => u32::from_le_bytes(*position) as usize,
        None => usize::from(flags),
    } % artifact.len();
    artifact[index] ^= 1;
    if let Ok((decoded_dtype, decoded)) = decode_block(&artifact) {
        assert!((flags >> 1) & 3 == 0);
        assert_eq!(decoded_dtype, dtype);
        assert_eq!(decoded, raw);
    }
});
