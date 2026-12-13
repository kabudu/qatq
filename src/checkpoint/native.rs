//! Opt-in, independently verifiable native 16-bit tensor blocks.

use std::{io::Write, path::Path};

use super::{Dtype, MAX_BLOCK, block_sha256, open_regular, read_bounded, write_staged};
use crate::fast_paths::{
    transpose_u16_le_rot1_planes, transpose_u16_le_to_be_plane_slices,
    untranspose_u16_le_from_tail, untranspose_u16_le_into, zstd_compress,
    zstd_compress_planes_flushed_bounded, zstd_decompress_into, zstd_frame_matches,
};

mod subblock;
pub use subblock::{
    SubblockReader, encode_dense_indexed_subblocks, encode_indexed_subblocks, encode_subblocks,
};
pub(super) use subblock::{dimensions, fine};

const MAGIC: &[u8; 8] = b"QATQNT16";
const HEADER: usize = 8 + 1 + 1 + 4 + 32;

// PB01 embeds only bounded NT16 records. Check the typed content id
// before trusting an opaque copy from a pinned bundle.
pub(super) fn matches_record(body: &[u8], ty: Dtype, n: usize, id: &[u8; 32]) -> bool {
    body.len() > HEADER
        && body.len() <= HEADER + n
        && body.starts_with(MAGIC)
        && body[8] == ty.id()
        && body[10..14] == (n as u32).to_le_bytes()
        && body[14..HEADER] == id[..]
}

/// Encode a nonempty little-endian f16 or bf16 block of at most 1 MiB.
///
/// # Errors
/// Returns an error for an unsupported dtype, invalid size or compression failure.
pub fn encode_block(raw: &[u8], dtype: crate::TensorDType) -> Result<Vec<u8>, String> {
    let dtype = native_dtype(dtype)?;
    validate_length(raw.len())?;
    let compressed = if raw.len() < 128 {
        None
    } else {
        compress_lanes(raw, dtype, &mut Vec::new())?
    };
    let (mode, body) = compressed
        .as_ref()
        .map_or((0, raw), |(mode, body)| (*mode, body.as_slice()));
    let mut packed = Vec::with_capacity(HEADER + body.len());
    packed.extend_from_slice(MAGIC);
    packed.push(dtype.id());
    packed.push(mode);
    packed.extend_from_slice(&(raw.len() as u32).to_le_bytes());
    packed.extend_from_slice(&block_sha256(dtype, raw));
    packed.extend_from_slice(body);
    Ok(packed)
}

fn native_dtype(dtype: crate::TensorDType) -> Result<Dtype, String> {
    match dtype {
        crate::TensorDType::F16 => Ok(Dtype::F16),
        crate::TensorDType::BF16 => Ok(Dtype::Bf16),
        _ => Err("native codec requires f16 or bf16".into()),
    }
}

fn read_dtype(id: u8) -> Result<Dtype, String> {
    match id {
        1 => Ok(Dtype::F16),
        2 => Ok(Dtype::Bf16),
        _ => Err("invalid native tensor dtype".into()),
    }
}

fn validate_length(len: usize) -> Result<(), String> {
    if len == 0 || len > MAX_BLOCK || !len.is_multiple_of(2) {
        return Err("invalid native tensor byte length".into());
    }
    Ok(())
}

fn compress_lanes(
    raw: &[u8],
    dtype: Dtype,
    lanes: &mut Vec<u8>,
) -> Result<Option<(u8, Vec<u8>)>, String> {
    let count = raw.len() / 2;
    let (high, low) = split_lanes(raw, dtype, lanes);

    // Spread a fixed sample over the block. A near-uniform residual lane can
    // be stored directly, saving compression work on half the bytes.
    let mut seen = [false; 256];
    let raw_residual = count >= 512
        && (0..256)
            .filter(|&i| {
                let byte = low[i * count / 256] as usize;
                !std::mem::replace(&mut seen[byte], true)
            })
            .count()
            >= 155;
    if raw_residual {
        let high = zstd_compress(high, 1).map_err(|err| err.to_string())?;
        if high.len() < count {
            let mut body = Vec::with_capacity(count + high.len());
            body.extend_from_slice(low);
            body.extend_from_slice(&high);
            return Ok(Some((2, body)));
        }
    }

    Ok(
        zstd_compress_planes_flushed_bounded(lanes, count, 2, 1, raw.len() - 1)
            .map(|encoded| (1, encoded)),
    )
}

fn split_lanes<'a>(raw: &[u8], dtype: Dtype, lanes: &'a mut Vec<u8>) -> (&'a [u8], &'a [u8]) {
    lanes.resize(raw.len(), 0);
    let (high, low) = lanes.split_at_mut(raw.len() / 2);
    if dtype == Dtype::Bf16 {
        transpose_u16_le_rot1_planes(raw, high, low);
    } else {
        transpose_u16_le_to_be_plane_slices(raw, high, low);
    }
    (high, low)
}

fn decode_frame(encoded: &[u8], out: &mut [u8]) -> Result<(), String> {
    if !zstd_frame_matches(encoded, out.len()) {
        return Err("invalid native tensor Zstd frame".into());
    }
    let len = zstd_decompress_into(encoded, out).map_err(|err| err.to_string())?;
    if len != out.len() {
        return Err("invalid native tensor lane length".into());
    }
    Ok(())
}

/// Decode and verify a native 16-bit block, returning its dtype and exact bytes.
///
/// # Errors
/// Returns an error for an invalid or corrupted block. Decode allocates at most
/// 1 MiB of temporary decoded lanes and 1 MiB for the result.
pub fn decode_block(packed: &[u8]) -> Result<(crate::TensorDType, Vec<u8>), String> {
    decode_block_with_jobs(packed, 1)
}

/// Decode a native artifact with a budget of one through 16 workers.
///
/// Small and legacy artifacts decode serially. Work on large sub-block
/// artifacts is joined and verified before bytes are returned.
///
/// # Errors
/// Returns an error for invalid worker budgets or invalid or corrupt input.
pub fn decode_block_with_jobs(
    packed: &[u8],
    jobs: usize,
) -> Result<(crate::TensorDType, Vec<u8>), String> {
    if !(1..=super::parallel::MAX_JOBS).contains(&jobs) {
        return Err("checkpoint --jobs must be between 1 and 16".into());
    }
    if packed.starts_with(subblock::MAGIC)
        || packed.starts_with(subblock::INDEXED_MAGIC)
        || packed.starts_with(subblock::DENSE_MAGIC)
    {
        return subblock::decode(packed, jobs);
    }
    if packed.len() < HEADER || &packed[..8] != MAGIC {
        return Err("invalid native tensor header".into());
    }
    let dtype = read_dtype(packed[8])?;
    let len = u32::from_le_bytes(packed[10..14].try_into().expect("fixed header")) as usize;
    validate_length(len).map_err(|_| "invalid native tensor decoded length".to_owned())?;
    let body = &packed[HEADER..];
    let raw = if packed[9] == 0 && body.len() == len {
        body.to_vec()
    } else {
        let mut raw = vec![0; len];
        let mut scratch = Vec::new();
        decode_lanes(packed[9], body, dtype, &mut scratch, &mut raw)?;
        raw
    };
    if block_sha256(dtype, &raw) != packed[14..HEADER] {
        return Err("native tensor digest mismatch".into());
    }
    Ok((dtype.tensor().expect("native dtype was validated"), raw))
}

fn decode_lanes(
    mode: u8,
    body: &[u8],
    dtype: Dtype,
    scratch: &mut Vec<u8>,
    out: &mut [u8],
) -> Result<(), String> {
    let len = out.len();
    debug_assert!(len.is_multiple_of(2));
    let rot1 = dtype == Dtype::Bf16;
    match mode {
        1 if !body.is_empty() && body.len() < len => {
            if scratch.len() < len {
                scratch.resize(len, 0);
            }
            let lanes = &mut scratch[..len];
            decode_frame(body, lanes)?;
            let (high, low) = lanes.split_at(len / 2);
            untranspose_u16_le_into(high, low, rot1, out);
        }
        2 if body.len() > len / 2 && body.len() < len => {
            let (low, compressed) = body.split_at(len / 2);
            decode_frame(compressed, &mut out[len / 2..])?;
            untranspose_u16_le_from_tail(low, rot1, out);
        }
        _ => return Err("invalid native tensor representation".into()),
    }
    Ok(())
}

fn append_decoded_lanes(
    mode: u8,
    body: &[u8],
    dtype: Dtype,
    len: usize,
    scratch: &mut Vec<u8>,
    output: &mut Vec<[u8; 2]>,
) -> Result<(), String> {
    debug_assert!(len.is_multiple_of(2));
    let half = len / 2;
    let (high, low) = match mode {
        1 if !body.is_empty() && body.len() < len => {
            if scratch.len() < len {
                scratch.resize(len, 0);
            }
            let planes = &mut scratch[..len];
            decode_frame(body, planes)?;
            (&*planes).split_at(half)
        }
        2 if body.len() > half && body.len() < len => {
            if scratch.len() < half {
                scratch.resize(half, 0);
            }
            let (low, frame) = body.split_at(half);
            let high = &mut scratch[..half];
            decode_frame(frame, high)?;
            (&*high, low)
        }
        _ => return Err("invalid native tensor representation".into()),
    };
    let lanes = low.iter().copied().zip(high.iter().copied());
    if dtype == Dtype::Bf16 {
        output.extend(
            lanes.map(|(lo, hi)| u16::from_le_bytes([lo, hi]).rotate_right(1).to_le_bytes()),
        );
    } else {
        output.extend(lanes.map(|(lo, hi)| [lo, hi]));
    }
    Ok(())
}

pub(super) fn run(args: &[&str]) -> Result<(), String> {
    let (bytes, output, digest) = match args {
        ["encode", kind @ ("f16" | "bf16"), input, output, flags @ ..] => {
            let dtype = if *kind == "f16" {
                crate::TensorDType::F16
            } else {
                crate::TensorDType::BF16
            };
            let raw = read_bounded(Path::new(input), MAX_BLOCK)?;
            match flags {
                [] => (encode_block(&raw, dtype)?, output, None),
                ["--sub-blocks"] => {
                    let (bytes, root) = encode_subblocks(&raw, dtype)?;
                    (bytes, output, Some(root))
                }
                ["--indexed-sub-blocks"] => {
                    let (bytes, root) = encode_indexed_subblocks(&raw, dtype)?;
                    (bytes, output, Some(root))
                }
                ["--dense-indexed-sub-blocks"] => {
                    let (bytes, root) = encode_dense_indexed_subblocks(&raw, dtype)?;
                    (bytes, output, Some(root))
                }
                _ => {
                    return Err(
                        "expected optional --sub-blocks, --indexed-sub-blocks or --dense-indexed-sub-blocks flag".into(),
                    );
                }
            }
        }
        ["decode", input, output, flags @ ..] => {
            let jobs = match flags {
                [] => 1,
                ["--jobs", jobs] => jobs
                    .parse()
                    .map_err(|_| "checkpoint --jobs must be between 1 and 16")?,
                _ => return Err("expected optional --jobs <1-16>".into()),
            };
            (
                decode_block_with_jobs(
                    &read_bounded(Path::new(input), subblock::MAX_ENCODED)?,
                    jobs,
                )?
                .1,
                output,
                None,
            )
        }
        [
            command @ ("range" | "export"),
            input,
            root,
            first,
            end,
            output,
        ] => {
            let first = first.parse().map_err(|_| "invalid first value")?;
            let end = end.parse().map_err(|_| "invalid end value")?;
            let file = open_regular(Path::new(input)).map_err(|err| err.to_string())?;
            let len = file.metadata().map_err(|err| err.to_string())?.len();
            let mut reader = SubblockReader::open(file, len, root)?;
            if *command == "export" {
                let (bytes, root) = reader.export_values(first..end)?;
                (bytes, output, Some(root))
            } else {
                (reader.read_values(first..end)?, output, None)
            }
        }
        _ => return Err("expected native encode, decode, range or export".into()),
    };
    write_staged(Path::new(output), false, |file| {
        file.write_all(&bytes).map_err(|err| err.to_string())
    })?;
    if let Some(digest) = digest {
        println!("{digest}");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_frame_requires_one_frame_with_the_exact_declared_length() {
        let frame = zstd_compress(&[37; 256], 1).unwrap();
        let mut out = [0; 256];
        decode_frame(&frame, &mut out).unwrap();
        assert_eq!(out, [37; 256]);
        assert!(decode_frame(&frame, &mut out[..255]).is_err());
        assert!(decode_frame(&frame[..frame.len() - 1], &mut out).is_err());
        let mut concatenated = frame.clone();
        concatenated.extend_from_slice(&zstd_compress(&[], 1).unwrap());
        assert!(decode_frame(&concatenated, &mut out).is_err());
    }
}
