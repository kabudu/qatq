use super::*;
// All predictors operate on integer bit patterns, including NaNs and signed zeros.
fn lag(tag: u8, g: &Geometry) -> usize {
    match tag {
        2 => 2,
        3 => g.width * 2,
        4 => g.width * 2 * g.heads.len(),
        _ => 0,
    }
}
pub(super) fn shuffle(x: &[u8], tag: u8, g: &Geometry, reverse: bool) -> Vec<u8> {
    let n = x.len() / 2;
    let cols = g.heads.len() * g.width;
    let mut y = vec![0; x.len()];
    if tag < 6 {
        if reverse {
            let (lo, hi) = x.split_at(n);
            crate::fast_paths::untranspose_u16_le_into(hi, lo, false, &mut y);
        } else {
            let (lo, hi) = y.split_at_mut(n);
            for ((pair, a), b) in x.chunks_exact(2).zip(lo).zip(hi) {
                *a = pair[0];
                *b = pair[1]
            }
        }
        return y;
    }
    let exp = match g.dtype {
        Precision::F16 => 5,
        Precision::Bf16 => 8,
    };
    let mant = 15 - exp;
    for i in 0..n {
        if tag == 6 {
            // Separate sign, exponent and mantissa bit planes.
            for j in 0..16 {
                let src = i * 16 + j;
                let dst = match j {
                    j if j < mant => n * (1 + exp) + i * mant + j,
                    15 => i,
                    _ => n + i * exp + j - mant,
                };
                let (a, b) = if reverse { (dst, src) } else { (src, dst) };
                y[b / 8] |= ((x[a / 8] >> (a % 8)) & 1) << (b % 8);
            }
        } else {
            let tokens = n / cols;
            let k = match tag {
                7 => i % cols * tokens + i / cols,
                8 => (i % cols / g.width * tokens + i / cols) * g.width + i % g.width,
                9 => (i % g.width * tokens + i / cols) * g.heads.len() + i % cols / g.width,
                _ => unreachable!("simple shuffles handled above"),
            };
            if reverse {
                y[2 * i] = x[k];
                y[2 * i + 1] = x[k + n]
            } else {
                y[k] = x[2 * i];
                y[k + n] = x[2 * i + 1]
            }
        }
    }
    y
}
pub(super) fn trial(raw: &[u8], tag: u8, g: &Geometry, anchor: Option<&[u8]>) -> Fallible<Vec<u8>> {
    if tag > 9 || raw.is_empty() || raw.len() > TILE || !raw.len().is_multiple_of(g.check()?) {
        return Err("unknown codec".into());
    }
    let mut data = vec![tag];
    if tag == 0 {
        data.extend(raw);
        return Ok(data);
    }
    let mut x = raw.to_vec();
    let step = lag(tag, g);
    if step != 0 {
        for i in step..raw.len() {
            x[i] ^= raw[i - step]
        }
    }
    if tag == 5 {
        let prev = anchor
            .filter(|p| p.len() == raw.len())
            .ok_or("invalid layer predictor")?;
        for (a, b) in x.iter_mut().zip(prev) {
            *a ^= *b
        }
    }
    let split = shuffle(&x, tag, g, false);
    let level = if tag == 8 && g.dtype == Precision::F16 {
        6
    } else {
        1
    };
    data.extend(zstd_compress(&split, level).map_err(err)?);
    Ok(data)
}
pub(super) fn decode(
    data: &[u8],
    len: usize,
    g: &Geometry,
    anchor: Option<&[u8]>,
) -> Fallible<Vec<u8>> {
    if len == 0 || len > TILE || !len.is_multiple_of(g.check()?) {
        return Err("invalid codec geometry".into());
    }
    match data {
        [0, body @ ..] if body.len() == len => Ok(body.to_vec()),
        [tag @ 1..=9, body @ ..] => {
            let split = zstd_decompress_exact(body, len).map_err(err)?;
            let mut x = shuffle(&split, *tag, g, true);
            let step = lag(*tag, g);
            if step != 0 {
                for i in step..len {
                    x[i] ^= x[i - step]
                }
            }
            if *tag == 5 {
                let prev = anchor
                    .filter(|p| p.len() == len)
                    .ok_or("invalid layer predictor")?;
                for (a, b) in x.iter_mut().zip(prev) {
                    *a ^= *b
                }
            }
            Ok(x)
        }
        _ => Err("invalid tile codec".into()),
    }
}

/// Keep one tag-1 frame for old readers. A block boundary stops the
/// high-entropy low bytes from diluting the high plane's literal model.
pub(super) fn plane_frame(
    split: &[u8],
    context: &mut zstd::zstd_safe::CCtx<'static>,
) -> Fallible<Vec<u8>> {
    use zstd::zstd_safe::{CParameter, Strategy};
    let mut frame = zstd::stream::write::Encoder::with_context(vec![1], context);
    frame
        .set_parameter(CParameter::CompressionLevel(1))
        .map_err(err)?;
    frame
        .set_pledged_src_size(Some(split.len() as u64))
        .map_err(err)?;
    frame
        .set_parameter(CParameter::Strategy(Strategy::ZSTD_fast))
        .map_err(err)?;
    frame.set_parameter(CParameter::MinMatch(7)).map_err(err)?;
    let (lo, hi) = split.split_at(split.len() / 2);
    frame.write_all(lo).map_err(err)?;
    frame.flush().map_err(err)?;
    frame.write_all(hi).map_err(err)?;
    frame.finish().map_err(err)
}

pub(super) fn dense(raw: &[u8], g: &Geometry) -> Fallible<Vec<u8>> {
    let mut data = vec![1];
    data.extend(zstd_compress(&shuffle(raw, 1, g, false), 6).map_err(err)?);
    Ok(data)
}
