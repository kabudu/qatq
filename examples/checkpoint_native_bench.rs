//! Compare both checkpoint codecs on the same typed blocks, with exact verification.

use std::{error::Error, fs, hint::black_box, time::Instant};

use qatq::{
    TensorDType, checkpoint::native, decode_qatq_exact_tensor_le, try_encode_qatq_exact_tensor_le,
};
use serde_json::{Value, json};

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [layout, state] = args.as_slice() else {
        return Err("usage: checkpoint_native_bench <checkpoint-layout.json> <raw-state>".into());
    };
    let doc: Value = serde_json::from_slice(&fs::read(layout)?)?;
    let bytes = fs::read(state)?;
    let records = doc["spans"].as_array().ok_or("missing spans")?;
    let mut offset = 0_usize;
    let mut blocks = Vec::new();
    for record in records {
        let len = usize::try_from(record["len"].as_u64().ok_or("invalid span length")?)?;
        let end = offset.checked_add(len).ok_or("invalid cumulative length")?;
        let raw = bytes.get(offset..end).ok_or("truncated state")?;
        offset = end;
        let dtype = match record["dtype"].as_str() {
            Some("f16") => TensorDType::F16,
            Some("bf16") => TensorDType::BF16,
            _ => continue,
        };
        blocks.push((dtype, raw));
    }
    if blocks.is_empty() || offset != bytes.len() {
        return Err("missing native blocks or mismatched state length".into());
    }
    let mut runs = Vec::new();
    for iteration in 0..8 {
        for native in [iteration % 2 == 0, iteration % 2 != 0] {
            let mut encode_ns = 0;
            let mut decode_ns = 0;
            let mut encoded_bytes = 0;
            for &(dtype, block) in &blocks {
                let start = Instant::now();
                let encoded = if native {
                    native::encode_block(black_box(block), dtype)?
                } else {
                    try_encode_qatq_exact_tensor_le(black_box(block), dtype)?
                };
                encode_ns += start.elapsed().as_nanos();
                let start = Instant::now();
                let (decoded_type, decoded) = if native {
                    native::decode_block(black_box(&encoded))?
                } else {
                    let decoded = decode_qatq_exact_tensor_le(black_box(&encoded))?;
                    (decoded.dtype, decoded.bytes_le)
                };
                decode_ns += start.elapsed().as_nanos();
                if (decoded_type, decoded.as_slice()) != (dtype, block) {
                    return Err("codec did not restore original tensor bits".into());
                }
                encoded_bytes += encoded.len();
            }
            if iteration != 0 {
                runs.push(json!({"codec": if native {"native"} else {"qatq-exact"},
                    "encode_ns": encode_ns, "decode_ns": decode_ns, "encoded_bytes": encoded_bytes}));
            }
        }
    }
    let raw_bytes = blocks.iter().map(|(_, block)| block.len()).sum::<usize>();
    println!(
        "{}",
        json!({"raw_bytes": raw_bytes, "blocks": blocks.len(), "runs": runs})
    );
    Ok(())
}
