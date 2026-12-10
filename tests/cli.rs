use std::{
    fs,
    process::{Command, Stdio},
};

use qatq::{
    DEFAULT_MAX_QATC_CHUNK_BYTES, MAX_VALUES_PER_PAYLOAD, QatqExactStrategy, qatq_exact_strategy,
};

#[test]
fn cli_encodes_and_decodes_turboquant_q4_with_seed() {
    let dir = std::env::temp_dir();
    let stem = format!("qatq-cli-turboquant-{}", std::process::id());
    let input = dir.join(format!("{stem}.f32le"));
    let encoded = dir.join(format!("{stem}.qatq"));
    let decoded = dir.join(format!("{stem}.decoded.f32le"));
    let values = [0.25_f32, -0.5, 1.0, 2.0, -3.5, 0.125];
    let mut input_bytes = Vec::new();
    for value in values {
        input_bytes.extend_from_slice(&value.to_le_bytes());
    }
    fs::write(&input, input_bytes).expect("write input");

    let bin = env!("CARGO_BIN_EXE_qatq");
    let encode_status = Command::new(bin)
        .arg("encode")
        .arg("--mode")
        .arg("turboquant-q4")
        .arg("--seed")
        .arg("0x51415451")
        .arg(&input)
        .arg(&encoded)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .expect("run encode");
    assert!(encode_status.success());

    let decode_status = Command::new(bin)
        .arg("decode")
        .arg(&encoded)
        .arg(&decoded)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .expect("run decode");
    assert!(decode_status.success());

    let decoded_bytes = fs::read(&decoded).expect("read decoded");
    assert_eq!(decoded_bytes.len(), values.len() * 4);

    let _ = fs::remove_file(input);
    let _ = fs::remove_file(encoded);
    let _ = fs::remove_file(decoded);
}

#[test]
fn cli_encodes_and_decodes_phase1_q4_with_seed() {
    let dir = std::env::temp_dir();
    let stem = format!("qatq-cli-{}", std::process::id());
    let input = dir.join(format!("{stem}.f32le"));
    let encoded = dir.join(format!("{stem}.qatq"));
    let decoded = dir.join(format!("{stem}.decoded.f32le"));
    let values = [0.25_f32, -0.5, 1.0, 2.0, -3.5, 0.125];
    let mut input_bytes = Vec::new();
    for value in values {
        input_bytes.extend_from_slice(&value.to_le_bytes());
    }
    fs::write(&input, input_bytes).expect("write input");

    let bin = env!("CARGO_BIN_EXE_qatq");
    let encode_status = Command::new(bin)
        .arg("encode")
        .arg("--mode")
        .arg("phase1-q4")
        .arg("--seed")
        .arg("0x51415451")
        .arg(&input)
        .arg(&encoded)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .expect("run encode");
    assert!(encode_status.success());

    let decode_status = Command::new(bin)
        .arg("decode")
        .arg(&encoded)
        .arg(&decoded)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .expect("run decode");
    assert!(decode_status.success());

    let decoded_bytes = fs::read(&decoded).expect("read decoded");
    assert_eq!(decoded_bytes.len(), values.len() * 4);

    let _ = fs::remove_file(input);
    let _ = fs::remove_file(encoded);
    let _ = fs::remove_file(decoded);
}

#[test]
fn cli_encodes_and_decodes_qatq_exact_with_seed_exactly() {
    let dir = std::env::temp_dir();
    let stem = format!("qatq-cli-exact-{}", std::process::id());
    let input = dir.join(format!("{stem}.f32le"));
    let encoded = dir.join(format!("{stem}.qatq"));
    let decoded = dir.join(format!("{stem}.decoded.f32le"));
    let values = [
        0.25_f32,
        -0.0,
        f32::INFINITY,
        f32::from_bits(0x7fc0_1234),
        -3.5,
        0.125,
    ];
    let mut input_bytes = Vec::new();
    for value in values {
        input_bytes.extend_from_slice(&value.to_le_bytes());
    }
    fs::write(&input, &input_bytes).expect("write input");

    let bin = env!("CARGO_BIN_EXE_qatq");
    let encode_status = Command::new(bin)
        .arg("encode")
        .arg("--mode")
        .arg("qatq-exact")
        .arg("--seed")
        .arg("0x51415451")
        .arg(&input)
        .arg(&encoded)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .expect("run encode");
    assert!(encode_status.success());

    let decode_status = Command::new(bin)
        .arg("decode")
        .arg(&encoded)
        .arg(&decoded)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .expect("run decode");
    assert!(decode_status.success());

    let decoded_bytes = fs::read(&decoded).expect("read decoded");
    assert_eq!(decoded_bytes, input_bytes);

    let _ = fs::remove_file(input);
    let _ = fs::remove_file(encoded);
    let _ = fs::remove_file(decoded);
}

#[test]
fn cli_encode_defaults_to_qatq_exact() {
    let dir = std::env::temp_dir();
    let stem = format!("qatq-cli-default-exact-{}", std::process::id());
    let input = dir.join(format!("{stem}.f32le"));
    let default_encoded = dir.join(format!("{stem}.default.qatq"));
    let explicit_encoded = dir.join(format!("{stem}.explicit.qatq"));
    let input_bytes: Vec<u8> = [
        0.25_f32,
        -0.0,
        f32::INFINITY,
        f32::from_bits(0x7fc0_1234),
        -3.5,
    ]
    .into_iter()
    .flat_map(f32::to_le_bytes)
    .collect();
    fs::write(&input, input_bytes).expect("write input");

    let bin = env!("CARGO_BIN_EXE_qatq");
    let default_status = Command::new(bin)
        .arg("encode")
        .arg(&input)
        .arg(&default_encoded)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .expect("run default encode");
    assert!(default_status.success());

    let explicit_status = Command::new(bin)
        .arg("encode")
        .arg("--mode")
        .arg("qatq-exact")
        .arg(&input)
        .arg(&explicit_encoded)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .expect("run explicit encode");
    assert!(explicit_status.success());

    assert_eq!(
        fs::read(&default_encoded).expect("read default payload"),
        fs::read(&explicit_encoded).expect("read explicit payload")
    );

    let _ = fs::remove_file(input);
    let _ = fs::remove_file(default_encoded);
    let _ = fs::remove_file(explicit_encoded);
}

#[test]
fn cli_encodes_and_decodes_qatq_exact_bf16_native_bytes() {
    let dir = std::env::temp_dir();
    let stem = format!("qatq-cli-exact-bf16-{}", std::process::id());
    let input = dir.join(format!("{stem}.bf16le"));
    let encoded = dir.join(format!("{stem}.qatq"));
    let decoded = dir.join(format!("{stem}.decoded.bf16le"));
    let mut input_bytes = Vec::new();
    for bits in [
        0x0000_u16, 0x8000, 0x3f80, 0xbf80, 0x7f80, 0xff80, 0x7fc1, 0x3eab, 0x3eab, 0x3eab,
    ] {
        input_bytes.extend_from_slice(&bits.to_le_bytes());
    }
    fs::write(&input, &input_bytes).expect("write input");

    let bin = env!("CARGO_BIN_EXE_qatq");
    let encode_status = Command::new(bin)
        .arg("encode")
        .arg("--dtype")
        .arg("bf16")
        .arg(&input)
        .arg(&encoded)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .expect("run encode");
    assert!(encode_status.success());

    let decode_status = Command::new(bin)
        .arg("decode")
        .arg(&encoded)
        .arg(&decoded)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .expect("run decode");
    assert!(decode_status.success());

    assert_eq!(fs::read(&decoded).expect("read decoded"), input_bytes);

    let _ = fs::remove_file(input);
    let _ = fs::remove_file(encoded);
    let _ = fs::remove_file(decoded);
}

#[test]
fn cli_encodes_strided_bf16_exactly() {
    const STRIDE: usize = 128;
    let dir = std::env::temp_dir();
    let stem = format!("qatq-cli-strided-bf16-{}", std::process::id());
    let input = dir.join(format!("{stem}.bf16le"));
    let encoded = dir.join(format!("{stem}.qatq"));
    let decoded = dir.join(format!("{stem}.decoded.bf16le"));
    let mut input_bytes = Vec::new();
    for token in 0..512_u16 {
        for channel in 0..STRIDE as u16 {
            let bits = 0x3e00_u16
                .wrapping_add(channel.wrapping_mul(101))
                .wrapping_add(token / 32);
            input_bytes.extend_from_slice(&bits.to_le_bytes());
        }
    }
    fs::write(&input, &input_bytes).expect("write input");

    let bin = env!("CARGO_BIN_EXE_qatq");
    let encode_status = Command::new(bin)
        .arg("encode")
        .arg("--dtype")
        .arg("bf16")
        .arg("--stride-elements")
        .arg(STRIDE.to_string())
        .arg(&input)
        .arg(&encoded)
        .status()
        .expect("run strided encode");
    assert!(encode_status.success());
    let payload = fs::read(&encoded).expect("read encoded payload");
    assert_eq!(
        qatq_exact_strategy(&payload),
        Ok(QatqExactStrategy::StridedXorBytePlaneZstd)
    );

    let decode_status = Command::new(bin)
        .arg("decode")
        .arg(&encoded)
        .arg(&decoded)
        .status()
        .expect("run strided decode");
    assert!(decode_status.success());
    assert_eq!(fs::read(&decoded).expect("read decoded"), input_bytes);

    let _ = fs::remove_file(input);
    let _ = fs::remove_file(encoded);
    let _ = fs::remove_file(decoded);
}

#[test]
fn cli_encodes_chunked_qatq_exact_f16_native_bytes() {
    let dir = std::env::temp_dir();
    let stem = format!("qatq-cli-chunked-f16-{}", std::process::id());
    let input = dir.join(format!("{stem}.f16le"));
    let encoded = dir.join(format!("{stem}.qatc"));
    let decoded = dir.join(format!("{stem}.decoded.f16le"));
    let mut input_bytes = Vec::new();
    for index in 0..130_u16 {
        let bits = match index % 9 {
            0 => 0x0000,
            1 => 0x8000,
            2 => 0x3c00,
            3 => 0xbc00,
            4 => 0x7c00,
            5 => 0xfc00,
            6 => 0x7e01,
            _ => 0x3000 + index,
        };
        input_bytes.extend_from_slice(&bits.to_le_bytes());
    }
    fs::write(&input, &input_bytes).expect("write input");

    let bin = env!("CARGO_BIN_EXE_qatq");
    let encode_status = Command::new(bin)
        .arg("encode-chunked")
        .arg("--max-values-per-chunk")
        .arg("31")
        .arg("--dtype")
        .arg("f16")
        .arg(&input)
        .arg(&encoded)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .expect("run encode-chunked");
    assert!(encode_status.success());

    let decode_status = Command::new(bin)
        .arg("decode")
        .arg(&encoded)
        .arg(&decoded)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .expect("run decode");
    assert!(decode_status.success());

    assert_eq!(fs::read(&decoded).expect("read decoded"), input_bytes);

    let _ = fs::remove_file(input);
    let _ = fs::remove_file(encoded);
    let _ = fs::remove_file(decoded);
}

#[test]
fn cli_corrupt_qatq_decode_does_not_overwrite_existing_output() {
    let dir = std::env::temp_dir();
    let stem = format!("qatq-cli-corrupt-exact-{}", std::process::id());
    let input = dir.join(format!("{stem}.f32le"));
    let encoded = dir.join(format!("{stem}.qatq"));
    let decoded = dir.join(format!("{stem}.decoded.f32le"));
    let values = [0.25_f32, -0.0, f32::from_bits(0x7fc0_1234), -3.5];
    let mut input_bytes = Vec::new();
    for value in values {
        input_bytes.extend_from_slice(&value.to_le_bytes());
    }
    fs::write(&input, &input_bytes).expect("write input");

    let bin = env!("CARGO_BIN_EXE_qatq");
    let encode_status = Command::new(bin)
        .arg("encode")
        .arg("--mode")
        .arg("qatq-exact")
        .arg(&input)
        .arg(&encoded)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .expect("run encode");
    assert!(encode_status.success());

    let mut encoded_bytes = fs::read(&encoded).expect("read encoded");
    let last = encoded_bytes.last_mut().expect("encoded bytes");
    *last ^= 0x01;
    fs::write(&encoded, encoded_bytes).expect("write corrupt encoded");

    let sentinel = b"keep-existing-single-output";
    fs::write(&decoded, sentinel).expect("write sentinel output");

    let decode_status = Command::new(bin)
        .arg("decode")
        .arg(&encoded)
        .arg(&decoded)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .expect("run decode");
    assert!(!decode_status.success());

    let decoded_bytes = fs::read(&decoded).expect("read decoded");
    assert_eq!(decoded_bytes, sentinel);

    let _ = fs::remove_file(input);
    let _ = fs::remove_file(encoded);
    let _ = fs::remove_file(decoded);
}

#[test]
fn cli_failed_encode_does_not_overwrite_existing_output() {
    let dir = std::env::temp_dir();
    let stem = format!("qatq-cli-failed-encode-{}", std::process::id());
    let input = dir.join(format!("{stem}.bad"));
    let encoded = dir.join(format!("{stem}.qatq"));
    fs::write(&input, [1_u8, 2, 3]).expect("write invalid input");

    let sentinel = b"keep-existing-encoded-output";
    fs::write(&encoded, sentinel).expect("write sentinel output");

    let bin = env!("CARGO_BIN_EXE_qatq");
    let encode_status = Command::new(bin)
        .arg("encode")
        .arg("--mode")
        .arg("qatq-exact")
        .arg(&input)
        .arg(&encoded)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .expect("run encode");
    assert!(!encode_status.success());

    let encoded_bytes = fs::read(&encoded).expect("read encoded");
    assert_eq!(encoded_bytes, sentinel);

    let _ = fs::remove_file(input);
    let _ = fs::remove_file(encoded);
}

#[test]
fn cli_oversized_single_payload_encode_fails_before_overwriting_output() {
    let dir = std::env::temp_dir();
    let stem = format!("qatq-cli-oversized-encode-{}", std::process::id());
    let input = dir.join(format!("{stem}.f32le"));
    let encoded = dir.join(format!("{stem}.qatq"));
    let file = fs::File::create(&input).expect("create sparse input");
    file.set_len(((MAX_VALUES_PER_PAYLOAD as u64) + 1) * 4)
        .expect("size sparse input");

    let sentinel = b"keep-existing-oversized-output";
    fs::write(&encoded, sentinel).expect("write sentinel output");

    let bin = env!("CARGO_BIN_EXE_qatq");
    let encode_status = Command::new(bin)
        .arg("encode")
        .arg("--mode")
        .arg("qatq-exact")
        .arg(&input)
        .arg(&encoded)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .expect("run encode");
    assert!(!encode_status.success());

    let encoded_bytes = fs::read(&encoded).expect("read encoded");
    assert_eq!(encoded_bytes, sentinel);

    let _ = fs::remove_file(input);
    let _ = fs::remove_file(encoded);
}

#[test]
fn cli_oversized_single_payload_decode_preserves_output() {
    let dir = std::env::temp_dir();
    let stem = format!("qatq-cli-oversized-decode-{}", std::process::id());
    let input = dir.join(format!("{stem}.qatq"));
    let output = dir.join(format!("{stem}.f32le"));
    fs::File::create(&input)
        .expect("create sparse input")
        .set_len(2 * DEFAULT_MAX_QATC_CHUNK_BYTES as u64 + 1)
        .expect("size sparse input");
    fs::write(&output, b"existing output").expect("write sentinel");

    let result = Command::new(env!("CARGO_BIN_EXE_qatq"))
        .arg("decode")
        .arg(&input)
        .arg(&output)
        .output()
        .expect("run decode");

    assert!(!result.status.success());
    assert!(String::from_utf8_lossy(&result.stderr).contains("exceeds input byte limit"));
    assert_eq!(fs::read(&output).unwrap(), b"existing output");
    fs::remove_file(input).unwrap();
    fs::remove_file(output).unwrap();
}

#[test]
fn cli_encodes_chunked_exact_container_and_decodes_exactly() {
    let dir = std::env::temp_dir();
    let stem = format!("qatq-cli-chunked-{}", std::process::id());
    let input = dir.join(format!("{stem}.f32le"));
    let encoded = dir.join(format!("{stem}.qatc"));
    let decoded = dir.join(format!("{stem}.decoded.f32le"));
    let values: Vec<f32> = (0..130)
        .map(|index| {
            if index % 17 == 0 {
                f32::from_bits(0x7fc0_0000 | index as u32)
            } else {
                ((index as f32) * 0.041).sin()
            }
        })
        .collect();
    let mut input_bytes = Vec::new();
    for value in values {
        input_bytes.extend_from_slice(&value.to_le_bytes());
    }
    fs::write(&input, &input_bytes).expect("write input");

    let bin = env!("CARGO_BIN_EXE_qatq");
    let encode_status = Command::new(bin)
        .arg("encode-chunked")
        .arg("--max-values-per-chunk")
        .arg("32")
        .arg("--seed")
        .arg("0x51415451")
        .arg(&input)
        .arg(&encoded)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .expect("run encode-chunked");
    assert!(encode_status.success());

    let encoded_bytes = fs::read(&encoded).expect("read encoded");
    assert_eq!(&encoded_bytes[0..4], b"QATC");
    assert_eq!(encoded_bytes[4], 2);
    assert_ne!(&encoded_bytes[24..32], &[0_u8; 8]);

    let decode_status = Command::new(bin)
        .arg("decode")
        .arg(&encoded)
        .arg(&decoded)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .expect("run decode");
    assert!(decode_status.success());

    let decoded_bytes = fs::read(&decoded).expect("read decoded");
    assert_eq!(decoded_bytes, input_bytes);

    let _ = fs::remove_file(input);
    let _ = fs::remove_file(encoded);
    let _ = fs::remove_file(decoded);
}

#[test]
fn cli_failed_encode_chunked_does_not_overwrite_existing_output() {
    let dir = std::env::temp_dir();
    let stem = format!("qatq-cli-failed-chunked-{}", std::process::id());
    let input = dir.join(format!("{stem}.f32le"));
    let encoded = dir.join(format!("{stem}.qatc"));
    let values = [0.25_f32, -0.5, 1.0, 2.0];
    let mut input_bytes = Vec::new();
    for value in values {
        input_bytes.extend_from_slice(&value.to_le_bytes());
    }
    fs::write(&input, input_bytes).expect("write input");

    let sentinel = b"keep-existing-chunked-output";
    fs::write(&encoded, sentinel).expect("write sentinel output");

    let bin = env!("CARGO_BIN_EXE_qatq");
    let encode_status = Command::new(bin)
        .arg("encode-chunked")
        .arg("--max-values-per-chunk")
        .arg("0")
        .arg(&input)
        .arg(&encoded)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .expect("run encode-chunked");
    assert!(!encode_status.success());

    let encoded_bytes = fs::read(&encoded).expect("read encoded");
    assert_eq!(encoded_bytes, sentinel);

    let _ = fs::remove_file(input);
    let _ = fs::remove_file(encoded);
}

#[test]
fn cli_corrupt_qatc_decode_does_not_overwrite_existing_output() {
    let dir = std::env::temp_dir();
    let stem = format!("qatq-cli-corrupt-chunked-{}", std::process::id());
    let input = dir.join(format!("{stem}.f32le"));
    let encoded = dir.join(format!("{stem}.qatc"));
    let decoded = dir.join(format!("{stem}.decoded.f32le"));
    let values: Vec<f32> = (0..130).map(|index| (index as f32).sin()).collect();
    let mut input_bytes = Vec::new();
    for value in values {
        input_bytes.extend_from_slice(&value.to_le_bytes());
    }
    fs::write(&input, &input_bytes).expect("write input");

    let bin = env!("CARGO_BIN_EXE_qatq");
    let encode_status = Command::new(bin)
        .arg("encode-chunked")
        .arg("--max-values-per-chunk")
        .arg("32")
        .arg(&input)
        .arg(&encoded)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .expect("run encode-chunked");
    assert!(encode_status.success());

    let mut encoded_bytes = fs::read(&encoded).expect("read encoded");
    let last = encoded_bytes.last_mut().expect("encoded bytes");
    *last ^= 0x01;
    fs::write(&encoded, encoded_bytes).expect("write corrupt encoded");

    let sentinel = b"keep-existing-output";
    fs::write(&decoded, sentinel).expect("write sentinel output");

    let decode_status = Command::new(bin)
        .arg("decode")
        .arg(&encoded)
        .arg(&decoded)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .expect("run decode");
    assert!(!decode_status.success());

    let decoded_bytes = fs::read(&decoded).expect("read decoded");
    assert_eq!(decoded_bytes, sentinel);

    let _ = fs::remove_file(input);
    let _ = fs::remove_file(encoded);
    let _ = fs::remove_file(decoded);
}

#[test]
fn cli_qatc_checksum_mismatch_does_not_overwrite_existing_output() {
    let dir = std::env::temp_dir();
    let stem = format!("qatq-cli-corrupt-qatchash-{}", std::process::id());
    let input = dir.join(format!("{stem}.f32le"));
    let encoded = dir.join(format!("{stem}.qatc"));
    let decoded = dir.join(format!("{stem}.decoded.f32le"));
    let values: Vec<f32> = (0..130).map(|index| (index as f32).cos()).collect();
    let mut input_bytes = Vec::new();
    for value in values {
        input_bytes.extend_from_slice(&value.to_le_bytes());
    }
    fs::write(&input, &input_bytes).expect("write input");

    let bin = env!("CARGO_BIN_EXE_qatq");
    let encode_status = Command::new(bin)
        .arg("encode-chunked")
        .arg("--max-values-per-chunk")
        .arg("32")
        .arg(&input)
        .arg(&encoded)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .expect("run encode-chunked");
    assert!(encode_status.success());

    let mut encoded_bytes = fs::read(&encoded).expect("read encoded");
    encoded_bytes[31] ^= 0x01;
    fs::write(&encoded, encoded_bytes).expect("write corrupt encoded");

    let sentinel = b"keep-existing-output";
    fs::write(&decoded, sentinel).expect("write sentinel output");

    let decode_status = Command::new(bin)
        .arg("decode")
        .arg(&encoded)
        .arg(&decoded)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .expect("run decode");
    assert!(!decode_status.success());

    let decoded_bytes = fs::read(&decoded).expect("read decoded");
    assert_eq!(decoded_bytes, sentinel);

    let _ = fs::remove_file(input);
    let _ = fs::remove_file(encoded);
    let _ = fs::remove_file(decoded);
}

#[test]
fn cli_qatc_rejects_huge_chunk_count_without_overwriting_output() {
    let dir = std::env::temp_dir();
    let stem = format!("qatq-cli-hostile-qatchunks-{}", std::process::id());
    let encoded = dir.join(format!("{stem}.qatc"));
    let decoded = dir.join(format!("{stem}.decoded.f32le"));

    let mut payload = Vec::new();
    payload.extend_from_slice(b"QATC");
    payload.push(2);
    payload.push(4);
    payload.extend_from_slice(&[0, 0]);
    payload.extend_from_slice(&1_u64.to_be_bytes());
    payload.extend_from_slice(&u32::MAX.to_be_bytes());
    payload.extend_from_slice(&[0; 4]);
    payload.extend_from_slice(&0_u64.to_be_bytes());
    fs::write(&encoded, payload).expect("write hostile container");

    let sentinel = b"keep-existing-output";
    fs::write(&decoded, sentinel).expect("write sentinel output");

    let bin = env!("CARGO_BIN_EXE_qatq");
    let decode_status = Command::new(bin)
        .arg("decode")
        .arg(&encoded)
        .arg(&decoded)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .expect("run decode");
    assert!(!decode_status.success());

    let decoded_bytes = fs::read(&decoded).expect("read decoded");
    assert_eq!(decoded_bytes, sentinel);

    let _ = fs::remove_file(encoded);
    let _ = fs::remove_file(decoded);
}

#[test]
fn cli_qatc_rejects_huge_chunk_len_without_overwriting_output() {
    let dir = std::env::temp_dir();
    let stem = format!("qatq-cli-hostile-qatclen-{}", std::process::id());
    let encoded = dir.join(format!("{stem}.qatc"));
    let decoded = dir.join(format!("{stem}.decoded.f32le"));

    let mut payload = Vec::new();
    payload.extend_from_slice(b"QATC");
    payload.push(2);
    payload.push(4);
    payload.extend_from_slice(&[0, 0]);
    payload.extend_from_slice(&1_u64.to_be_bytes());
    payload.extend_from_slice(&1_u32.to_be_bytes());
    payload.extend_from_slice(&[0; 4]);
    payload.extend_from_slice(&0_u64.to_be_bytes());
    payload.extend_from_slice(&u32::MAX.to_be_bytes());
    fs::write(&encoded, payload).expect("write hostile container");

    let sentinel = b"keep-existing-output";
    fs::write(&decoded, sentinel).expect("write sentinel output");

    let bin = env!("CARGO_BIN_EXE_qatq");
    let decode_status = Command::new(bin)
        .arg("decode")
        .arg(&encoded)
        .arg(&decoded)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .expect("run decode");
    assert!(!decode_status.success());

    let decoded_bytes = fs::read(&decoded).expect("read decoded");
    assert_eq!(decoded_bytes, sentinel);

    let _ = fs::remove_file(encoded);
    let _ = fs::remove_file(decoded);
}

#[test]
fn cli_fixture_add_validates_and_appends_manifest_entry() {
    let dir = std::env::temp_dir();
    let stem = format!("qatq-cli-fixture-{}", std::process::id());
    let input = dir.join(format!("{stem}.f32le"));
    let manifest = dir.join(format!("{stem}.manifest"));
    let values = [0.25_f32, -0.5, 1.0, 2.0];
    let mut input_bytes = Vec::new();
    for value in values {
        input_bytes.extend_from_slice(&value.to_le_bytes());
    }
    fs::write(&input, &input_bytes).expect("write fixture");

    let bin = env!("CARGO_BIN_EXE_qatq");
    let status = Command::new(bin)
        .arg("fixture")
        .arg("add")
        .arg("--manifest")
        .arg(&manifest)
        .arg("--name")
        .arg("layer0-k")
        .arg("--path")
        .arg(&input)
        .arg("--group")
        .arg("runtime-kv")
        .arg("--shape")
        .arg("[heads=1, tokens=2, dim=2]")
        .arg("--notes")
        .arg("unit capture")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .expect("run fixture add");
    assert!(status.success());

    let manifest_text = fs::read_to_string(&manifest).expect("read manifest");
    assert!(manifest_text.contains("[fixture]"));
    assert!(manifest_text.contains("group = \"runtime-kv\""));
    assert!(manifest_text.contains("name = \"layer0-k\""));
    assert!(manifest_text.contains("shape = \"[heads=1, tokens=2, dim=2]\""));
    assert!(manifest_text.contains("notes = \"unit capture; values=4\""));

    let _ = fs::remove_file(input);
    let _ = fs::remove_file(manifest);
}

#[test]
fn cli_fixture_generate_writes_public_manifest_and_fixtures() {
    let dir = std::env::temp_dir();
    let stem = format!("qatq-cli-generate-fixtures-{}", std::process::id());
    let fixture_dir = dir.join(format!("{stem}-fixtures"));
    let manifest = dir.join(format!("{stem}.manifest"));
    let audit = dir.join(format!("{stem}.audit.md"));

    let bin = env!("CARGO_BIN_EXE_qatq");
    let generate_status = Command::new(bin)
        .arg("fixture")
        .arg("generate")
        .arg("--manifest")
        .arg(&manifest)
        .arg("--dir")
        .arg(&fixture_dir)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .expect("run fixture generate");
    assert!(generate_status.success());

    let manifest_text = fs::read_to_string(&manifest).expect("read manifest");
    assert!(manifest_text.contains("group = \"qatq-public\""));
    assert!(manifest_text.contains("bf16-kv-ramp-64x8x16"));
    assert!(manifest_text.contains("f32-noisy-pass-through-64x12x16"));
    assert!(manifest_text.contains("stress-signed-zero-nan-inf"));
    assert!(fixture_dir.join("bf16-kv-ramp-64x8x16.f32le").is_file());

    let verify_status = Command::new(bin)
        .arg("fixture")
        .arg("verify")
        .arg("--manifest")
        .arg(&manifest)
        .arg("--output")
        .arg(&audit)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .expect("run fixture verify");
    assert!(verify_status.success());

    let audit_text = fs::read_to_string(&audit).expect("read audit");
    assert!(audit_text.contains("fixtures: `4`"));
    assert!(audit_text.contains("qatq-public"));

    let _ = fs::remove_file(manifest);
    let _ = fs::remove_file(audit);
    let _ = fs::remove_dir_all(fixture_dir);
}

#[test]
fn cli_fixture_add_rejects_non_f32le_input() {
    let dir = std::env::temp_dir();
    let stem = format!("qatq-cli-bad-fixture-{}", std::process::id());
    let input = dir.join(format!("{stem}.bin"));
    let manifest = dir.join(format!("{stem}.manifest"));
    fs::write(&input, [1_u8, 2, 3]).expect("write invalid fixture");

    let bin = env!("CARGO_BIN_EXE_qatq");
    let status = Command::new(bin)
        .arg("fixture")
        .arg("add")
        .arg("--manifest")
        .arg(&manifest)
        .arg("--name")
        .arg("bad")
        .arg("--path")
        .arg(&input)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .expect("run fixture add");
    assert!(!status.success());
    assert!(!manifest.exists());

    let _ = fs::remove_file(input);
}

#[test]
fn cli_failed_fixture_add_does_not_overwrite_existing_manifest() {
    let dir = std::env::temp_dir();
    let stem = format!("qatq-cli-failed-fixture-add-{}", std::process::id());
    let input = dir.join(format!("{stem}.bin"));
    let manifest = dir.join(format!("{stem}.manifest"));
    fs::write(&input, [1_u8, 2, 3]).expect("write invalid fixture");
    let sentinel = b"keep-existing-manifest";
    fs::write(&manifest, sentinel).expect("write sentinel manifest");

    let bin = env!("CARGO_BIN_EXE_qatq");
    let status = Command::new(bin)
        .arg("fixture")
        .arg("add")
        .arg("--manifest")
        .arg(&manifest)
        .arg("--name")
        .arg("bad")
        .arg("--path")
        .arg(&input)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .expect("run fixture add");
    assert!(!status.success());
    assert_eq!(fs::read(&manifest).expect("read manifest"), sentinel);

    let _ = fs::remove_file(input);
    let _ = fs::remove_file(manifest);
}

#[test]
fn cli_fixture_verify_writes_audit_report() {
    let dir = std::env::temp_dir();
    let stem = format!("qatq-cli-verify-{}", std::process::id());
    let input = dir.join(format!("{stem}.f32le"));
    let manifest = dir.join(format!("{stem}.manifest"));
    let audit = dir.join(format!("{stem}.audit.md"));
    let values = [1.0_f32, -0.0, f32::from_bits(0x7fc0_1234)];
    let mut input_bytes = Vec::new();
    for value in values {
        input_bytes.extend_from_slice(&value.to_le_bytes());
    }
    fs::write(&input, &input_bytes).expect("write fixture");
    fs::write(
        &manifest,
        format!(
            "[fixture]\ngroup = \"runtime-kv\"\nname = \"layer0-v\"\npath = \"{}\"\nshape = \"[3]\"\nnotes = \"unit verify\"\n",
            input.display()
        ),
    )
    .expect("write manifest");

    let bin = env!("CARGO_BIN_EXE_qatq");
    let status = Command::new(bin)
        .arg("fixture")
        .arg("verify")
        .arg("--manifest")
        .arg(&manifest)
        .arg("--output")
        .arg(&audit)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .expect("run fixture verify");
    assert!(status.success());

    let audit_text = fs::read_to_string(&audit).expect("read audit");
    assert!(audit_text.contains("# Fixture Audit"));
    assert!(audit_text.contains("fixtures: `1`"));
    assert!(audit_text.contains("total values: `3`"));
    assert!(audit_text.contains(&format!("{:016x}", fnv1a64(&input_bytes))));
    assert!(audit_text.contains("runtime-kv"));
    assert!(audit_text.contains("layer0-v"));
    assert!(audit_text.contains("unit verify"));

    let _ = fs::remove_file(input);
    let _ = fs::remove_file(manifest);
    let _ = fs::remove_file(audit);
}

fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for byte in bytes {
        hash ^= *byte as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

#[test]
fn cli_fixture_verify_rejects_missing_fixture_file() {
    let dir = std::env::temp_dir();
    let stem = format!("qatq-cli-missing-fixture-{}", std::process::id());
    let manifest = dir.join(format!("{stem}.manifest"));
    let missing = dir.join(format!("{stem}.f32le"));
    fs::write(
        &manifest,
        format!(
            "[fixture]\nname = \"missing\"\npath = \"{}\"\n",
            missing.display()
        ),
    )
    .expect("write manifest");

    let bin = env!("CARGO_BIN_EXE_qatq");
    let status = Command::new(bin)
        .arg("fixture")
        .arg("verify")
        .arg("--manifest")
        .arg(&manifest)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .expect("run fixture verify");
    assert!(!status.success());

    let _ = fs::remove_file(manifest);
}

#[test]
fn cli_failed_fixture_verify_does_not_overwrite_existing_audit() {
    let dir = std::env::temp_dir();
    let stem = format!("qatq-cli-failed-verify-{}", std::process::id());
    let manifest = dir.join(format!("{stem}.manifest"));
    let audit = dir.join(format!("{stem}.audit.md"));
    let missing = dir.join(format!("{stem}.f32le"));
    fs::write(
        &manifest,
        format!(
            "[fixture]\nname = \"missing\"\npath = \"{}\"\n",
            missing.display()
        ),
    )
    .expect("write manifest");
    let sentinel = b"keep-existing-audit";
    fs::write(&audit, sentinel).expect("write sentinel audit");

    let bin = env!("CARGO_BIN_EXE_qatq");
    let status = Command::new(bin)
        .arg("fixture")
        .arg("verify")
        .arg("--manifest")
        .arg(&manifest)
        .arg("--output")
        .arg(&audit)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .expect("run fixture verify");
    assert!(!status.success());
    assert_eq!(fs::read(&audit).expect("read audit"), sentinel);

    let _ = fs::remove_file(manifest);
    let _ = fs::remove_file(audit);
}
