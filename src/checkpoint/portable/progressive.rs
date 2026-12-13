//! Prefix-readable, lossless bit planes. Only a complete restore emits values.
use super::*;
use crate::fast_paths::{zstd_compress, zstd_decompress_exact};
use sha2::{Digest, Sha256};
use std::io::Read;

pub const HEADER: usize = 8 + 1 + 4 + 32 + 3 * 36;
fn widths(id: u8) -> Result<[usize; 3], String> {
    match id {
        1 => Ok([6, 4, 6]),
        2 => Ok([9, 3, 4]),
        _ => Err("unsupported progressive dtype".into()),
    }
}
fn bits(raw: &[u8], width: usize, shift: usize) -> Vec<u8> {
    let mut packed = Vec::with_capacity((raw.len() / 2 * width).div_ceil(8));
    let mut pending = 0u32;
    let mut used = 0;
    for word in raw.chunks_exact(2) {
        let value = u16::from_le_bytes([word[0], word[1]]) >> shift;
        pending |= (u32::from(value) & ((1 << width) - 1)) << used;
        used += width;
        while used >= 8 {
            packed.push(pending as u8);
            pending >>= 8;
            used -= 8
        }
    }
    if used != 0 {
        packed.push(pending as u8)
    }
    packed
}

/// Returns the file and its header pin. Each stream is independently authenticated.
pub fn encode(raw: &[u8], ty: TensorDType) -> Result<(Vec<u8>, String), String> {
    if raw.is_empty() || raw.len() > MAX_RAW || !raw.len().is_multiple_of(2) {
        return Err("invalid progressive length".into());
    }
    let id = match ty {
        TensorDType::F16 => 1,
        TensorDType::BF16 => 2,
        _ => return Err("expected f16 or bf16".into()),
    };
    let mut header = b"QATQPG01".to_vec();
    header.push(id);
    header.extend((raw.len() as u32).to_le_bytes());
    header.extend(Sha256::digest(raw));
    let mut file = vec![0; HEADER];
    let mut shift = 16;
    for width in widths(id)? {
        shift -= width;
        let plane = bits(raw, width, shift);
        let zipped = zstd_compress(&plane, 1).map_err(|e| e.to_string())?;
        let body = if zipped.len() < plane.len() {
            zipped
        } else {
            plane
        };
        header.extend((body.len() as u32).to_le_bytes());
        header.extend(Sha256::digest(&body));
        file.extend(body);
    }
    file[..HEADER].copy_from_slice(&header);
    Ok((file, digest(&header)))
}

#[derive(serde::Serialize, Debug)]
pub struct Inspection {
    pub planes: usize,
    pub complete: bool,
    pub significant_bits: usize,
    pub values: usize,
    pub negative_signs: usize,
    pub exponent_histogram: Vec<usize>,
    pub mantissa_prefix_histogram: Vec<usize>,
    pub bytes_read: usize,
}

#[derive(serde::Serialize, Debug)]
pub struct StreamInfo {
    pub dtype: &'static str,
    pub plane_bytes: [usize; 3],
    pub total_bytes: usize,
    pub raw_bytes: usize,
    pub complete: bool,
}
const _: () = assert!(MAX_RAW <= u32::MAX as usize && MAX_RAW / 2 <= usize::MAX / 9);

fn at_end(input: &mut impl Read) -> Result<bool, String> {
    loop {
        match input.read(&mut [0]) {
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e.to_string()),
            Ok(n) => return Ok(n == 0),
        }
    }
}

/// Sequential reader. No partially reconstructed bytes are exposed.
pub struct Reader<R> {
    info: StreamInfo,
    input: R,
    header: [u8; HEADER],
    raw: Vec<u8>,
    level: usize,
    shift: usize,
    read: usize,
    failed: bool,
}
impl<R: Read> Reader<R> {
    pub fn open(mut input: R, pin: &str) -> Result<Self, String> {
        let mut header = [0; HEADER];
        input.read_exact(&mut header).map_err(|e| e.to_string())?;
        if digest(&header) != pin || &header[..8] != b"QATQPG01" {
            return Err("bad progressive header or pin".into());
        }
        let mut source = &header[9..];
        let len = word(&mut source)?;
        if len == 0 || len > MAX_RAW || len % 2 != 0 {
            return Err("invalid progressive extent".into());
        }
        let mut plane_bytes = [0; 3];
        for (i, width) in widths(header[8])?.into_iter().enumerate() {
            let n = word(&mut &header[45 + 36 * i..])?;
            plane_bytes[i] = n;
            if n == 0 || n > (len / 2 * width).div_ceil(8) {
                return Err("invalid plane extent".into());
            }
        }
        Ok(Self {
            input,
            header,
            info: StreamInfo {
                dtype: if header[8] == 1 { "f16" } else { "bf16" },
                plane_bytes,
                total_bytes: HEADER + plane_bytes.iter().sum::<usize>(),
                raw_bytes: len,
                complete: false,
            },
            raw: Vec::new(),
            level: 0,
            shift: 16,
            read: HEADER,
            failed: false,
        })
    }
    pub fn info(&self) -> &StreamInfo {
        &self.info
    }
    fn next_plane(&mut self) -> Result<(), String> {
        if self.failed || self.level >= 3 {
            return Err("reader failed or exhausted".into());
        }
        self.failed = true;
        self.raw.resize(self.info.raw_bytes, 0);
        let width = widths(self.header[8])?[self.level];
        let expected = (self.raw.len() / 2 * width).div_ceil(8);
        let mut descriptor = &self.header[45 + 36 * self.level..];
        let len = word(&mut descriptor)?;
        let mut bytes = vec![0; len];
        self.input
            .read_exact(&mut bytes)
            .map_err(|e| e.to_string())?;
        if Sha256::digest(&bytes)[..] != descriptor[..32] {
            return Err("plane digest mismatch".into());
        }
        if len < expected {
            bytes = zstd_decompress_exact(&bytes, expected).map_err(|e| e.to_string())?
        }
        self.shift -= width;
        let (mut pending, mut used, mut index) = (0u32, 0, 0);
        for value in self.raw.chunks_exact_mut(2) {
            while used < width {
                pending |= u32::from(bytes[index]) << used;
                index += 1;
                used += 8
            }
            let field = (pending as u16) & ((1 << width) - 1);
            let prior = u16::from_le_bytes([value[0], value[1]]);
            value.copy_from_slice(&(prior | (field << self.shift)).to_le_bytes());
            pending >>= width;
            used -= width;
        }
        if pending != 0 {
            return Err("nonzero padding".into());
        }
        if self.level == 2
            && (!at_end(&mut self.input)? || Sha256::digest(&self.raw)[..] != self.header[13..45])
        {
            return Err("invalid final extent or hash".into());
        }
        self.read += len;
        self.level += 1;
        self.info.complete = self.level == 3;
        self.failed = false;
        Ok(())
    }
    /// Read exactly the next plane and return statistics, never approximate KV.
    pub fn advance(&mut self) -> Result<Inspection, String> {
        self.next_plane()?;
        let high = widths(self.header[8])?[0];
        let mut exponent_histogram = vec![0; 1 << (high - 1)];
        let mut mantissa_prefix_histogram = vec![0; 1 << (16 - high - self.shift)];
        let mut negative_signs = 0;
        for pair in self.raw.chunks_exact(2) {
            let v = u16::from_le_bytes([pair[0], pair[1]]) as usize;
            negative_signs += v >> 15;
            exponent_histogram[(v & 32767) >> (16 - high)] += 1;
            mantissa_prefix_histogram[(v & ((1 << (16 - high)) - 1)) >> self.shift] += 1;
        }
        Ok(Inspection {
            planes: self.level,
            complete: self.level == 3,
            significant_bits: 16 - self.shift,
            values: self.raw.len() / 2,
            negative_signs,
            exponent_histogram,
            mantissa_prefix_histogram,
            bytes_read: self.read,
        })
    }
    pub fn restore(mut self) -> Result<Vec<u8>, String> {
        if self.failed {
            return Err("reader failed".into());
        }
        while self.level < 3 {
            self.next_plane()?
        }
        Ok(self.raw)
    }
}
pub(super) fn run(args: &[&str]) -> Result<(), String> {
    match args {
        ["encode", kind, path, out] => {
            let (file, pin) = encode(&read_bounded(Path::new(path), MAX_RAW)?, kind16(kind)?)?;
            publish(out, &file)?;
            println!("{pin}");
        }
        [op @ ("restore" | "inspect"), path, pin, last] => {
            if !is_digest(pin) {
                return Err("expected progressive header SHA-256".into());
            }
            let n = if *op == "inspect" {
                last.parse::<usize>().ok().filter(|&n| n <= 3).ok_or(HELP)?
            } else {
                3
            };
            let mut reader = Reader::open(
                super::super::open_regular(Path::new(path)).map_err(|e| e.to_string())?,
                pin,
            )?;
            if *op == "restore" {
                publish(last, &reader.restore()?)?
            } else if n == 0 {
                println!("{}", serde_json::json!(reader.info()))
            } else {
                for _ in 1..n {
                    reader.next_plane()?
                }
                println!(
                    "{}",
                    serde_json::to_string(&reader.advance()?).map_err(|e| e.to_string())?
                );
            }
        }
        _ => return Err(HELP.into()),
    }
    Ok(())
}
