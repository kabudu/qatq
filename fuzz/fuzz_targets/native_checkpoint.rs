#![no_main]

use libfuzzer_sys::fuzz_target;
use qatq::{
    checkpoint::native::{
        decode_block, encode_dense_indexed_subblocks, encode_indexed_subblocks, encode_subblocks,
    },
    TensorDType,
};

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
    let (mut artifact, _) = encode(raw, dtype).expect("valid typed input");
    assert_eq!(
        decode_block(&artifact).expect("native round trip"),
        (dtype, raw.to_vec())
    );
    // Indexed artifacts authenticate the payload bytes. Legacy artifacts
    // authenticate decoded bits and may admit another equivalent encoding.
    let index = match tail.first_chunk::<2>() {
        Some(position) => usize::from(u16::from_le_bytes(*position)),
        None => usize::from(flags),
    } % artifact.len();
    artifact[index] ^= 1;
    if let Ok((decoded_dtype, decoded)) = decode_block(&artifact) {
        assert!((flags >> 1) & 3 == 0);
        assert_eq!(decoded_dtype, dtype);
        assert_eq!(decoded, raw);
    }
});
