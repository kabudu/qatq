//! Opt-in, independently verifiable native 16-bit tensor blocks.

use std::{io::Write, path::Path};

use super::{Dtype, MAX_BLOCK, block_sha256, read_bounded, write_staged};
use crate::fast_paths::{
    transpose_u16_le_rot1_planes, transpose_u16_le_to_be_plane_slices,
    untranspose_be_planes_to_u16_le, zstd_compress, zstd_decompress,
};

const MAGIC: &[u8; 8] = b"QATQNT16";
const HEADER: usize = 8 + 1 + 1 + 4 + 32;

/// Encode a nonempty little-endian f16 or bf16 block of at most 1 MiB.
///
/// # Errors
/// Returns an error for an unsupported dtype, invalid size or compression failure.
pub fn encode_block(raw: &[u8], dtype: crate::TensorDType) -> Result<Vec<u8>, String> {
    let dtype = match dtype {
        crate::TensorDType::F16 => Dtype::F16,
        crate::TensorDType::BF16 => Dtype::Bf16,
        _ => return Err("native codec requires f16 or bf16".into()),
    };
    if raw.is_empty() || raw.len() > MAX_BLOCK || !raw.len().is_multiple_of(2) {
        return Err("invalid native tensor byte length".into());
    }
    let compressed = if raw.len() < 128 {
        None
    } else {
        compress_lanes(raw, dtype)?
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

fn compress_lanes(raw: &[u8], dtype: Dtype) -> Result<Option<(u8, Vec<u8>)>, String> {
    let count = raw.len() / 2;
    let mut lanes = vec![0; raw.len()];
    let (high, low) = lanes.split_at_mut(count);
    if dtype == Dtype::Bf16 {
        transpose_u16_le_rot1_planes(raw, high, low);
    } else {
        transpose_u16_le_to_be_plane_slices(raw, high, low);
    }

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
            >= 148;
    if raw_residual {
        let high = zstd_compress(high, 1).map_err(|err| err.to_string())?;
        if high.len() >= count {
            return Ok(None);
        }
        let mut body = Vec::with_capacity(count + high.len());
        body.extend_from_slice(low);
        body.extend_from_slice(&high);
        return Ok(Some((2, body)));
    }

    let encoded = zstd_compress(&lanes, 1).map_err(|err| err.to_string())?;
    Ok((encoded.len() < raw.len()).then_some((1, encoded)))
}

/// Decode and verify a native 16-bit block, returning its dtype and exact bytes.
///
/// # Errors
/// Returns an error for an invalid or corrupted block. Decode allocates at most
/// 1 MiB of temporary decoded lanes and 1 MiB for the result.
pub fn decode_block(packed: &[u8]) -> Result<(crate::TensorDType, Vec<u8>), String> {
    if packed.len() < HEADER || &packed[..8] != MAGIC {
        return Err("invalid native tensor header".into());
    }
    let dtype = match packed[8] {
        1 => Dtype::F16,
        2 => Dtype::Bf16,
        _ => return Err("invalid native tensor dtype".into()),
    };
    let len = u32::from_le_bytes(packed[10..14].try_into().expect("fixed header")) as usize;
    if len == 0 || len > MAX_BLOCK || !len.is_multiple_of(2) {
        return Err("invalid native tensor decoded length".into());
    }
    let body = &packed[HEADER..];
    let raw = match packed[9] {
        0 if body.len() == len => body.to_vec(),
        1 if !body.is_empty() && body.len() < len => {
            let lanes = zstd_decompress(body, len).map_err(|err| err.to_string())?;
            if lanes.len() != len {
                return Err("invalid native tensor lane length".into());
            }
            let (high, low) = lanes.split_at(len / 2);
            untranspose_be_planes_to_u16_le(high, low, dtype == Dtype::Bf16)
        }
        2 if body.len() > len / 2 && body.len() < len => {
            let (low, compressed) = body.split_at(len / 2);
            let high = zstd_decompress(compressed, len / 2).map_err(|err| err.to_string())?;
            if high.len() != low.len() {
                return Err("invalid native tensor exponent lane length".into());
            }
            untranspose_be_planes_to_u16_le(&high, low, dtype == Dtype::Bf16)
        }
        _ => return Err("invalid native tensor representation".into()),
    };
    if block_sha256(dtype, &raw) != packed[14..HEADER] {
        return Err("native tensor digest mismatch".into());
    }
    Ok((dtype.tensor().expect("native dtype was validated"), raw))
}

pub(super) fn run(args: &[&str]) -> Result<(), String> {
    let (bytes, output) = match args {
        ["encode", kind @ ("f16" | "bf16"), input, output] => {
            let dtype = if *kind == "f16" {
                crate::TensorDType::F16
            } else {
                crate::TensorDType::BF16
            };
            (
                encode_block(&read_bounded(Path::new(input), MAX_BLOCK)?, dtype)?,
                output,
            )
        }
        ["decode", input, output] => (
            decode_block(&read_bounded(Path::new(input), MAX_BLOCK + HEADER)?)?.1,
            output,
        ),
        _ => return Err(
            "expected native encode <f16|bf16> <input> <output> or native decode <input> <output>"
                .into(),
        ),
    };
    write_staged(Path::new(output), false, |file| {
        file.write_all(&bytes).map_err(|err| err.to_string())
    })
}
