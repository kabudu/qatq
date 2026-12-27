use std::{
    env, fs,
    io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
};

use qatq::{
    CodecMode, DEFAULT_MAX_QATC_CHUNK_BYTES, DEFAULT_MAX_QATC_CHUNKS, DEFAULT_MAX_QATC_VALUES,
    MAX_VALUES_PER_PAYLOAD, Phase1Config, TensorDType, decode, decode_qatq_exact,
    decode_qatq_exact_tensor_le, parse_mode, try_encode, try_encode_phase1_q4_with_config,
    try_encode_qatq_exact_tensor_le, try_encode_qatq_exact_tensor_le_with_stride_hint,
    try_encode_qatq_exact_with_config, try_encode_turboquant_q4_with_config,
};

const QATC_MAGIC: &[u8; 4] = b"QATC";
const QATC_VERSION: u8 = 2;
const QATC_HEADER_LEN: usize = 32;
const QATC_CHUNK_LEN: usize = 4;
const QATQ_EXACT_MODE_ID: u8 = 4;
const MAX_SINGLE_ENCODED_BYTES: u64 = 2 * DEFAULT_MAX_QATC_CHUNK_BYTES as u64;
const STREAM_IO_BUF_BYTES: usize = 256 * 1024;
const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

mod help;
mod simple;
fn main() {
    let mut recovery = None;
    if let Err(error) = run(&mut recovery) {
        #[cfg(feature = "checkpoint")]
        if matches!(
            env::args().nth(1).as_deref(),
            Some(
                "compress"
                    | "decompress"
                    | "save"
                    | "restore"
                    | "verify"
                    | "inspect"
                    | "recommend"
                    | "analyze"
                    | "optimize"
                    | "equivalent"
                    | "dictionary"
            )
        ) && env::args()
            .skip(2)
            .take_while(|a| a != "--")
            .any(|a| a == "--json")
        {
            let mut result = serde_json::json!({"error":error});
            if let Some((file, pin)) = recovery {
                result["backup"] = serde_json::json!(file);
                result["pin"] = serde_json::json!(pin);
            }
            eprintln!("{result}");
            std::process::exit(1);
        }
        eprintln!("qatq: {error}");
        std::process::exit(1);
    }
}

fn run(_recovery: &mut Option<(String, String)>) -> Result<(), String> {
    let args: Vec<String> = env::args().collect();
    if help::handle(&args[1..])? {
        return Ok(());
    }
    match args.get(1).map(String::as_str) {
        Some(cmd @ ("compress" | "decompress")) => simple::run(cmd, &args[2..]),
        #[cfg(feature = "checkpoint")]
        Some("window" | "identity" | "analyze" | "optimize" | "equivalent" | "dictionary") => {
            qatq::checkpoint::portable::living::planner::run(&args[1..])
        }
        #[cfg(feature = "checkpoint")]
        Some("save")
            if args[2..]
                .iter()
                .take_while(|s| s.as_str() != "--")
                .any(|s| s == "--optimize" || s == "--geometry" || s == "--dictionary") =>
        {
            qatq::checkpoint::portable::living::planner::run(&args[1..])
        }
        #[cfg(feature = "checkpoint")]
        Some("save" | "restore" | "verify" | "inspect" | "recommend") => {
            qatq::checkpoint::portable::guided::run(&args[1..], _recovery)
        }
        Some("encode") => encode_command(&args[2..]),
        Some("encode-chunked") => encode_chunked_command(&args[2..]),
        Some("decode") => decode_command(&args[2..]),
        #[cfg(feature = "checkpoint")]
        Some("paged") => qatq::checkpoint::portable::living::paged::run(&args[2..]),
        #[cfg(feature = "checkpoint")]
        Some("checkpoint") => qatq::checkpoint::run_cli(&args[2..]),
        Some("fixture") => fixture_command(&args[2..]),
        _ => {
            print_usage();
            Err(
                "expected encode, encode-chunked, decode, fixture, or checkpoint command"
                    .to_string(),
            )
        }
    }
}

fn encode_command(args: &[String]) -> Result<(), String> {
    if args.len() < 2 {
        print_usage();
        return Err(
            "usage: qatq encode [--mode <mode>] [--dtype <f32|f16|bf16>] [--stride-elements <usize>] [--seed <u64>] <input> <output.qatq>"
                .to_string(),
        );
    }

    let (mode, mut index) = if args.first().map(String::as_str) == Some("--mode") {
        let value = args
            .get(1)
            .ok_or_else(|| "--mode requires a value".to_string())?;
        (parse_mode(value).map_err(|error| error.to_string())?, 2)
    } else {
        (CodecMode::QatqExact, 0)
    };
    let mut dtype = TensorDType::F32;
    let mut seed = None;
    let mut stride_elements = None;
    while index < args.len() && args[index].starts_with("--") {
        let value = args
            .get(index + 1)
            .ok_or_else(|| format!("{} requires a value", args[index]))?;
        match args[index].as_str() {
            "--dtype" => dtype = parse_dtype(value)?,
            "--stride-elements" => {
                stride_elements = Some(
                    value
                        .parse::<usize>()
                        .map_err(|error| format!("invalid --stride-elements {value}: {error}"))?,
                )
            }
            "--seed" => seed = Some(parse_seed(value)?),
            other => return Err(format!("unknown encode option {other}")),
        }
        index += 2;
    }
    if args.len() - index != 2 {
        print_usage();
        return Err("usage: qatq encode [--mode <mode>] [--dtype <f32|f16|bf16>] [--stride-elements <usize>] [--seed <u64>] <input> <output.qatq>".to_string());
    }
    if dtype != TensorDType::F32 && mode != CodecMode::QatqExact {
        return Err("--dtype f16/bf16 is only supported with qatq-exact".to_string());
    }
    if dtype != TensorDType::F32 && seed.is_some() {
        return Err(
            "--seed is only supported for f32 qatq-exact, turboquant-q4, and phase1-q4".to_string(),
        );
    }
    if stride_elements.is_some() && (dtype == TensorDType::F32 || mode != CodecMode::QatqExact) {
        return Err(
            "--stride-elements is only supported for f16/bf16 qatq-exact encoding".to_string(),
        );
    }
    if seed.is_some()
        && mode != CodecMode::TurboQuantQ4
        && mode != CodecMode::Phase1Q4
        && mode != CodecMode::QatqExact
    {
        return Err(
            "--seed is only supported with turboquant-q4, phase1-q4, and qatq-exact".to_string(),
        );
    }
    let input_path = &args[index];
    let output_path = &args[index + 1];
    if dtype != TensorDType::F32 {
        let bytes = read_typed_tensor_bytes(input_path, dtype, Some(MAX_VALUES_PER_PAYLOAD))?;
        let payload = if let Some(stride) = stride_elements {
            try_encode_qatq_exact_tensor_le_with_stride_hint(&bytes, dtype, stride)
        } else {
            try_encode_qatq_exact_tensor_le(&bytes, dtype)
        }
        .map_err(|error| error.to_string())?;
        return write_bytes_atomic(output_path, &payload);
    }
    let values = read_f32le(input_path, Some(MAX_VALUES_PER_PAYLOAD))?;
    let payload = match (mode, seed) {
        (CodecMode::Phase1Q4, Some(seed)) => {
            try_encode_phase1_q4_with_config(&values, Phase1Config { seed })
                .map_err(|error| error.to_string())?
        }
        (CodecMode::TurboQuantQ4, Some(seed)) => {
            try_encode_turboquant_q4_with_config(&values, Phase1Config { seed })
                .map_err(|error| error.to_string())?
        }
        (CodecMode::QatqExact, Some(seed)) => {
            try_encode_qatq_exact_with_config(&values, Phase1Config { seed })
                .map_err(|error| error.to_string())?
        }
        _ => try_encode(&values, mode).map_err(|error| error.to_string())?,
    };
    write_bytes_atomic(output_path, &payload)
}

fn encode_chunked_command(args: &[String]) -> Result<(), String> {
    if args.len() < 4 {
        print_usage();
        return Err(
            "usage: qatq encode-chunked --max-values-per-chunk <usize> [--dtype <f32|f16|bf16>] [--seed <u64>] <input> <output.qatc>"
                .to_string(),
        );
    }
    if args[0] != "--max-values-per-chunk" {
        print_usage();
        return Err("encode-chunked requires --max-values-per-chunk <usize>".to_string());
    }

    let max_values_per_chunk = args[1]
        .parse::<usize>()
        .map_err(|error| format!("invalid --max-values-per-chunk {}: {error}", args[1]))?;
    let mut dtype = TensorDType::F32;
    let mut seed = None;
    let mut index = 2;
    while index < args.len() && args[index].starts_with("--") {
        let value = args
            .get(index + 1)
            .ok_or_else(|| format!("{} requires a value", args[index]))?;
        match args[index].as_str() {
            "--dtype" => dtype = parse_dtype(value)?,
            "--seed" => seed = Some(parse_seed(value)?),
            other => return Err(format!("unknown encode-chunked option {other}")),
        }
        index += 2;
    }
    if args.len() - index != 2 {
        print_usage();
        return Err("usage: qatq encode-chunked --max-values-per-chunk <usize> [--dtype <f32|f16|bf16>] [--seed <u64>] <input> <output.qatc>".to_string());
    }
    if dtype != TensorDType::F32 && seed.is_some() {
        return Err("--seed is only supported for f32 chunked exact encoding".to_string());
    }

    let input_path = &args[index];
    let output_path = &args[index + 1];
    if dtype == TensorDType::F32 {
        encode_f32le_file_to_qatc_atomic(
            input_path,
            output_path,
            max_values_per_chunk,
            Phase1Config {
                seed: seed.unwrap_or_else(|| Phase1Config::default().seed),
            },
        )
    } else {
        encode_typed_file_to_qatc_atomic(input_path, output_path, max_values_per_chunk, dtype)
    }
}

fn is_native_typed_exact_payload(payload: &[u8]) -> bool {
    payload.len() >= 36
        && &payload[0..4] == b"QATQ"
        && payload[5] == QATQ_EXACT_MODE_ID
        && &payload[28..32] == b"QEX1"
        && matches!(payload[33], 1 | 2)
}

fn decode_command(args: &[String]) -> Result<(), String> {
    if args.len() != 2 {
        print_usage();
        return Err("usage: qatq decode <input.qatq> <output.f32le>".to_string());
    }
    let input_path = Path::new(&args[0]);
    let output_path = Path::new(&args[1]);
    let read_error = |error| format!("failed to read {}: {error}", input_path.display());
    let mut file = fs::File::open(input_path).map_err(read_error)?;
    let mut magic = [0; 4];
    let qatc = match file.read_exact(&mut magic) {
        Ok(()) => &magic == QATC_MAGIC,
        Err(error) if error.kind() == std::io::ErrorKind::UnexpectedEof => false,
        Err(error) => return Err(read_error(error)),
    };
    file.rewind().map_err(read_error)?;
    if qatc {
        let mut reader = BufReader::with_capacity(STREAM_IO_BUF_BYTES, file);
        return write_atomic_with_capacity(output_path, STREAM_IO_BUF_BYTES, |writer| {
            decode_qatc_reader_to_f32le(&mut reader, writer, input_path, output_path)
        });
    }
    let size_error =
        || format!("encoded tensor exceeds input byte limit of {MAX_SINGLE_ENCODED_BYTES}");
    if file.metadata().map_err(read_error)?.len() > MAX_SINGLE_ENCODED_BYTES {
        return Err(size_error());
    }
    let mut payload = Vec::new();
    file.take(MAX_SINGLE_ENCODED_BYTES + 1)
        .read_to_end(&mut payload)
        .map_err(read_error)?;
    if payload.len() as u64 > MAX_SINGLE_ENCODED_BYTES {
        return Err(size_error());
    }
    if is_native_typed_exact_payload(&payload) {
        let tensor = decode_qatq_exact_tensor_le(&payload).map_err(|error| error.to_string())?;
        return write_bytes_atomic(&args[1], &tensor.bytes_le);
    }
    let values = decode(&payload).map_err(|error| error.to_string())?;
    write_f32le_atomic(&args[1], &values)
}

fn decode_qatc_reader_to_f32le(
    reader: &mut impl Read,
    writer: &mut impl Write,
    input_path: &Path,
    output_path: &Path,
) -> Result<(), String> {
    let mut header = [0_u8; QATC_HEADER_LEN];
    reader
        .read_exact(&mut header)
        .map_err(|error| format!("failed to read {}: {error}", input_path.display()))?;
    if &header[0..4] != QATC_MAGIC {
        return Err("payload magic is not QATQ or QATC".to_string());
    }
    if header[4] != QATC_VERSION {
        return Err(format!("unsupported QATQ version {}", header[4]));
    }
    if header[5] != QATQ_EXACT_MODE_ID || header[6..8] != [0, 0] || header[20..24] != [0; 4] {
        return Err("chunked container is invalid".to_string());
    }
    let total_values = usize::try_from(u64::from_be_bytes(
        header[8..16].try_into().expect("fixed container header"),
    ))
    .map_err(|_| format!("value count is too large: {}", usize::MAX))?;
    let chunk_count =
        u32::from_be_bytes(header[16..20].try_into().expect("fixed container header")) as usize;
    let expected_checksum =
        u64::from_be_bytes(header[24..32].try_into().expect("fixed container checksum"));
    if total_values > DEFAULT_MAX_QATC_VALUES {
        return Err("chunked container exceeds decode limit: total values".to_string());
    }
    if chunk_count == 0 {
        return Err("chunked container is invalid".to_string());
    }
    if chunk_count > DEFAULT_MAX_QATC_CHUNKS {
        return Err("chunked container exceeds decode limit: chunks".to_string());
    }

    let mut decoded_values = 0_usize;
    let mut output_dtype = None;
    let mut container_checksum = FNV_OFFSET;
    let mut len_buf = [0_u8; QATC_CHUNK_LEN];
    let mut chunk = Vec::new();
    let mut f32_write_buf = Vec::new();
    for _ in 0..chunk_count {
        reader
            .read_exact(&mut len_buf)
            .map_err(|error| format!("failed to read {}: {error}", input_path.display()))?;
        let chunk_len = u32::from_be_bytes(len_buf) as usize;
        if chunk_len < 36 {
            return Err("chunked container is invalid".to_string());
        }
        if chunk_len > DEFAULT_MAX_QATC_CHUNK_BYTES {
            return Err("chunked container exceeds decode limit: chunk bytes".to_string());
        }
        if chunk.capacity() < chunk_len {
            chunk
                .try_reserve_exact(chunk_len - chunk.len())
                .map_err(|_| "chunked container exceeds decode limit: allocation".to_string())?;
        }
        chunk.resize(chunk_len, 0);
        reader
            .read_exact(&mut chunk)
            .map_err(|error| format!("failed to read {}: {error}", input_path.display()))?;
        container_checksum = qatc_checksum_chunk(container_checksum, &chunk);
        if is_native_typed_exact_payload(&chunk) {
            let tensor = decode_qatq_exact_tensor_le(&chunk).map_err(|error| error.to_string())?;
            if let Some(existing) = output_dtype {
                if existing != tensor.dtype {
                    return Err("chunked container has mixed tensor dtypes".to_string());
                }
            } else {
                output_dtype = Some(tensor.dtype);
            }
            let values = tensor.bytes_le.len() / tensor.dtype.element_width();
            decoded_values = decoded_values
                .checked_add(values)
                .ok_or_else(|| "chunked container is invalid".to_string())?;
            if decoded_values > total_values {
                return Err("chunked container is invalid".to_string());
            }
            writer
                .write_all(&tensor.bytes_le)
                .map_err(|error| format!("failed to write {}: {error}", output_path.display()))?;
        } else {
            if let Some(existing) = output_dtype {
                if existing != TensorDType::F32 {
                    return Err("chunked container has mixed tensor dtypes".to_string());
                }
            } else {
                output_dtype = Some(TensorDType::F32);
            }
            let values = decode_qatq_exact(&chunk).map_err(|error| error.to_string())?;
            decoded_values = decoded_values
                .checked_add(values.len())
                .ok_or_else(|| "chunked container is invalid".to_string())?;
            if decoded_values > total_values {
                return Err("chunked container is invalid".to_string());
            }
            write_f32le_values_buffered(writer, &values, &mut f32_write_buf)
                .map_err(|error| format!("failed to write {}: {error}", output_path.display()))?;
        }
    }

    let mut trailing = [0_u8; 1];
    if reader
        .read(&mut trailing)
        .map_err(|error| format!("failed to read {}: {error}", input_path.display()))?
        != 0
    {
        return Err("chunked container is invalid".to_string());
    }
    if decoded_values != total_values {
        return Err("chunked container is invalid".to_string());
    }
    if container_checksum != expected_checksum {
        return Err(format!(
            "checksum mismatch: expected {expected_checksum:016x}, got {container_checksum:016x}"
        ));
    }
    Ok(())
}

fn fixture_command(args: &[String]) -> Result<(), String> {
    match args.first().map(String::as_str) {
        Some("add") => fixture_add_command(&args[1..]),
        Some("generate") => fixture_generate_command(&args[1..]),
        Some("verify") => fixture_verify_command(&args[1..]),
        _ => {
            print_usage();
            Err("usage: qatq fixture <add|generate|verify> ...".to_string())
        }
    }
}

fn fixture_generate_command(args: &[String]) -> Result<(), String> {
    let mut manifest = None;
    let mut dir = None;
    let mut index = 0;
    while index < args.len() {
        let value = args
            .get(index + 1)
            .ok_or_else(|| format!("{} requires a value", args[index]))?;
        match args[index].as_str() {
            "--manifest" => manifest = Some(PathBuf::from(value)),
            "--dir" => dir = Some(PathBuf::from(value)),
            other => return Err(format!("unknown fixture generate option {other}")),
        }
        index += 2;
    }

    let manifest = manifest.ok_or_else(|| "--manifest is required".to_string())?;
    let dir = dir.ok_or_else(|| "--dir is required".to_string())?;
    fs::create_dir_all(&dir)
        .map_err(|error| format!("failed to create {}: {error}", dir.display()))?;
    if let Some(parent) = manifest
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
    {
        fs::create_dir_all(parent)
            .map_err(|error| format!("failed to create {}: {error}", parent.display()))?;
    }

    let fixtures = generated_fixture_specs();
    let mut manifest_text = String::new();
    manifest_text.push_str("# QATQ generated public fixture manifest\n");
    manifest_text.push_str("# Regenerate with: cargo run --bin qatq -- fixture generate --manifest fixtures/public.manifest --dir fixtures/generated\n");
    for fixture in fixtures {
        let path = dir.join(format!("{}.f32le", fixture.name));
        write_f32le_atomic(&path, &fixture.values)?;
        let manifest_path = manifest_relative_path(&manifest, &path);
        manifest_text.push_str(&render_fixture_manifest_block(FixtureManifestEntry {
            group: "qatq-public",
            name: fixture.name,
            path: &manifest_path,
            shape: Some(fixture.shape),
            notes: Some(fixture.notes),
            value_count: fixture.values.len(),
        }));
    }
    write_bytes_atomic(&manifest, manifest_text.as_bytes())
}

struct GeneratedFixture {
    name: &'static str,
    shape: &'static str,
    notes: &'static str,
    values: Vec<f32>,
}

fn generated_fixture_specs() -> Vec<GeneratedFixture> {
    vec![
        GeneratedFixture {
            name: "bf16-kv-ramp-64x8x16",
            shape: "[tokens=64, heads=8, dim=16]",
            notes: "generated public bfloat16-like KV ramp; low f32 mantissa bytes zeroed",
            values: generated_bf16_like_values(64 * 8 * 16, 0x5141_5451),
        },
        GeneratedFixture {
            name: "bf16-kv-wave-128x8x16",
            shape: "[tokens=128, heads=8, dim=16]",
            notes: "generated public bfloat16-like KV wave; compression-positive exact fixture",
            values: generated_bf16_wave_values(128 * 8 * 16),
        },
        GeneratedFixture {
            name: "f32-noisy-pass-through-64x12x16",
            shape: "[tokens=64, heads=12, dim=16]",
            notes: "generated public float32 noisy fixture; exact compression stress candidate",
            values: generated_noisy_f32_values(64 * 12 * 16, 0x9e37_79b9),
        },
        GeneratedFixture {
            name: "stress-signed-zero-nan-inf",
            shape: "[values=4096]",
            notes: "generated public exactness stress fixture with signed zero, infinities, and NaN payload bits",
            values: generated_special_f32_values(4096),
        },
    ]
}

fn generated_bf16_like_values(count: usize, mut state: u32) -> Vec<f32> {
    (0..count)
        .map(|index| {
            state = lcg_next(state);
            let base = ((state >> 16) as f32 / u16::MAX as f32) * 2.0 - 1.0;
            let trend = ((index % 257) as f32 - 128.0) / 512.0;
            quantize_to_bf16_like(base * 0.75 + trend)
        })
        .collect()
}

fn generated_bf16_wave_values(count: usize) -> Vec<f32> {
    (0..count)
        .map(|index| {
            let x = index as f32;
            quantize_to_bf16_like((x / 37.0).sin() * 0.5 + (x / 211.0).cos() * 0.125)
        })
        .collect()
}

fn generated_noisy_f32_values(count: usize, mut state: u32) -> Vec<f32> {
    (0..count)
        .map(|index| {
            state = lcg_next(state ^ index as u32);
            let mantissa = state & 0x007f_ffff;
            let exponent = 124 + (state % 6);
            let sign = (state >> 31) << 31;
            f32::from_bits(sign | (exponent << 23) | mantissa)
        })
        .collect()
}

fn generated_special_f32_values(count: usize) -> Vec<f32> {
    const SPECIALS: [u32; 8] = [
        0x0000_0000,
        0x8000_0000,
        0x7f80_0000,
        0xff80_0000,
        0x7fc0_0001,
        0x7fa1_2345,
        0x3f80_0000,
        0xbf80_0000,
    ];
    (0..count)
        .map(|index| f32::from_bits(SPECIALS[index % SPECIALS.len()] ^ ((index as u32) & 0xff)))
        .collect()
}

fn quantize_to_bf16_like(value: f32) -> f32 {
    f32::from_bits(value.to_bits() & 0xffff_0000)
}

fn lcg_next(state: u32) -> u32 {
    state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223)
}

fn manifest_relative_path(manifest: &Path, path: &Path) -> PathBuf {
    manifest
        .parent()
        .and_then(|parent| path.strip_prefix(parent).ok())
        .map(Path::to_path_buf)
        .unwrap_or_else(|| path.to_path_buf())
}

fn fixture_add_command(args: &[String]) -> Result<(), String> {
    let mut manifest = None;
    let mut name = None;
    let mut path = None;
    let mut group = None;
    let mut shape = None;
    let mut notes = None;
    let mut index = 0;
    while index < args.len() {
        let value = args
            .get(index + 1)
            .ok_or_else(|| format!("{} requires a value", args[index]))?;
        match args[index].as_str() {
            "--manifest" => manifest = Some(PathBuf::from(value)),
            "--name" => name = Some(value.clone()),
            "--path" => path = Some(PathBuf::from(value)),
            "--group" => group = Some(value.clone()),
            "--shape" => shape = Some(value.clone()),
            "--notes" => notes = Some(value.clone()),
            other => return Err(format!("unknown fixture add option {other}")),
        }
        index += 2;
    }

    let manifest = manifest.ok_or_else(|| "--manifest is required".to_string())?;
    let name = required_manifest_value(name, "--name")?;
    let fixture_path = path.ok_or_else(|| "--path is required".to_string())?;
    let byte_len = validate_f32le_file(&fixture_path)?;
    let value_count = byte_len / 4;

    if let Some(parent) = manifest
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
    {
        fs::create_dir_all(parent)
            .map_err(|error| format!("failed to create {}: {error}", parent.display()))?;
    }
    let block = render_fixture_manifest_block(FixtureManifestEntry {
        group: group.as_deref().unwrap_or("fixture"),
        name: &name,
        path: &fixture_path,
        shape: shape.as_deref(),
        notes: notes.as_deref(),
        value_count,
    });
    let mut text = match fs::read_to_string(&manifest) {
        Ok(text) => text,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => String::new(),
        Err(error) => return Err(format!("failed to read {}: {error}", manifest.display())),
    };
    text.push_str(&block);
    write_bytes_atomic(&manifest, text.as_bytes())
}

fn fixture_verify_command(args: &[String]) -> Result<(), String> {
    let mut manifest = None;
    let mut output = None;
    let mut index = 0;
    while index < args.len() {
        let value = args
            .get(index + 1)
            .ok_or_else(|| format!("{} requires a value", args[index]))?;
        match args[index].as_str() {
            "--manifest" => manifest = Some(PathBuf::from(value)),
            "--output" => output = Some(PathBuf::from(value)),
            other => return Err(format!("unknown fixture verify option {other}")),
        }
        index += 2;
    }

    let manifest = manifest.ok_or_else(|| "--manifest is required".to_string())?;
    let fixtures = read_fixture_manifest(&manifest)?;
    if fixtures.is_empty() {
        return Err(format!("{} has no fixture entries", manifest.display()));
    }
    let mut rows = Vec::with_capacity(fixtures.len());
    for fixture in fixtures {
        let (bytes, fingerprint) = fingerprint_f32le_file(&fixture.path)?;
        rows.push(FixtureAuditRow {
            group: fixture.group,
            name: fixture.name,
            path: fixture.path,
            shape: fixture.shape,
            notes: fixture.notes,
            bytes,
            values: bytes / 4,
            fingerprint,
        });
    }
    let report = render_fixture_audit_report(&manifest, &rows);
    if let Some(path) = output {
        write_bytes_atomic(&path, report.as_bytes())
    } else {
        print!("{report}");
        Ok(())
    }
}

fn validate_f32le_file(path: &Path) -> Result<usize, String> {
    let metadata = fs::metadata(path)
        .map_err(|error| format!("failed to stat {}: {error}", path.display()))?;
    if !metadata.is_file() {
        return Err(format!("{} is not a file", path.display()));
    }
    let byte_len = usize::try_from(metadata.len())
        .map_err(|_| format!("{} is too large for this platform", path.display()))?;
    if byte_len % 4 != 0 {
        return Err(format!(
            "{} is not a raw f32le file: byte length {} is not divisible by 4",
            path.display(),
            byte_len
        ));
    }
    Ok(byte_len)
}

fn fingerprint_f32le_file(path: &Path) -> Result<(usize, u64), String> {
    let byte_len = validate_f32le_file(path)?;
    let file = fs::File::open(path)
        .map_err(|error| format!("failed to read {}: {error}", path.display()))?;
    let mut reader = BufReader::new(file);
    let mut buffer = [0_u8; 64 * 1024];
    let mut fingerprint = Fnv1a64::new();
    loop {
        let read = reader
            .read(&mut buffer)
            .map_err(|error| format!("failed to read {}: {error}", path.display()))?;
        if read == 0 {
            break;
        }
        fingerprint.update(&buffer[..read]);
    }
    Ok((byte_len, fingerprint.finish()))
}

struct ManifestFixture {
    group: String,
    name: String,
    path: PathBuf,
    shape: Option<String>,
    notes: Option<String>,
}

#[derive(Default)]
struct PartialManifestFixture {
    group: Option<String>,
    name: Option<String>,
    path: Option<PathBuf>,
    shape: Option<String>,
    notes: Option<String>,
}

impl PartialManifestFixture {
    fn set(
        &mut self,
        key: &str,
        value: String,
        manifest: &Path,
        line: usize,
    ) -> Result<(), String> {
        match key {
            "group" => self.group = Some(value),
            "name" => self.name = Some(value),
            "path" => self.path = Some(PathBuf::from(value)),
            "shape" => self.shape = Some(value),
            "notes" => self.notes = Some(value),
            other => {
                return Err(format!(
                    "{}:{line}: unsupported fixture key {other}",
                    manifest.display()
                ));
            }
        }
        Ok(())
    }

    fn finish(
        self,
        base_dir: &Path,
        manifest: &Path,
        line: usize,
    ) -> Result<ManifestFixture, String> {
        let name = self.name.ok_or_else(|| {
            format!(
                "{}:{line}: fixture is missing required name",
                manifest.display()
            )
        })?;
        let path = self.path.ok_or_else(|| {
            format!(
                "{}:{line}: fixture is missing required path",
                manifest.display()
            )
        })?;
        let path = if path.is_absolute() {
            path
        } else {
            base_dir.join(path)
        };
        Ok(ManifestFixture {
            group: self.group.unwrap_or_else(|| "fixture".to_string()),
            name,
            path,
            shape: self.shape,
            notes: self.notes,
        })
    }
}

struct FixtureAuditRow {
    group: String,
    name: String,
    path: PathBuf,
    shape: Option<String>,
    notes: Option<String>,
    bytes: usize,
    values: usize,
    fingerprint: u64,
}

fn read_fixture_manifest(path: &Path) -> Result<Vec<ManifestFixture>, String> {
    let text = fs::read_to_string(path)
        .map_err(|error| format!("failed to read manifest {}: {error}", path.display()))?;
    let base_dir = path.parent().unwrap_or_else(|| Path::new("."));
    let mut fixtures = Vec::new();
    let mut current = PartialManifestFixture::default();
    let mut in_fixture = false;

    for (line_index, raw_line) in text.lines().enumerate() {
        let line_number = line_index + 1;
        let line = raw_line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        if line == "[fixture]" {
            if in_fixture {
                fixtures.push(current.finish(base_dir, path, line_number)?);
                current = PartialManifestFixture::default();
            }
            in_fixture = true;
            continue;
        }
        if !in_fixture {
            return Err(format!(
                "{}:{line_number}: expected [fixture] before key/value entries",
                path.display()
            ));
        }
        let (key, value) = line.split_once('=').ok_or_else(|| {
            format!(
                "{}:{line_number}: expected key = value entry",
                path.display()
            )
        })?;
        current.set(
            key.trim(),
            parse_manifest_value(value.trim()),
            path,
            line_number,
        )?;
    }
    if in_fixture {
        fixtures.push(current.finish(base_dir, path, text.lines().count())?);
    }
    Ok(fixtures)
}

fn render_fixture_audit_report(manifest: &Path, rows: &[FixtureAuditRow]) -> String {
    let total_bytes: usize = rows.iter().map(|row| row.bytes).sum();
    let total_values: usize = rows.iter().map(|row| row.values).sum();
    let mut out = String::new();
    out.push_str("# Fixture Audit\n\n");
    out.push_str(&format!("- manifest: `{}`\n", manifest.display()));
    out.push_str(&format!("- fixtures: `{}`\n", rows.len()));
    out.push_str(&format!("- total values: `{total_values}`\n"));
    out.push_str(&format!("- total bytes: `{total_bytes}`\n\n"));
    out.push_str(
        "| group | name | values | bytes | fingerprint fnv1a64 | shape | notes | path |\n",
    );
    out.push_str("| --- | --- | ---: | ---: | --- | --- | --- | --- |\n");
    for row in rows {
        out.push_str(&format!(
            "| {} | {} | {} | {} | {:016x} | {} | {} | {} |\n",
            row.group,
            row.name,
            row.values,
            row.bytes,
            row.fingerprint,
            row.shape.as_deref().unwrap_or(""),
            row.notes.as_deref().unwrap_or(""),
            row.path.display()
        ));
    }
    out
}

struct Fnv1a64 {
    hash: u64,
}

impl Fnv1a64 {
    fn new() -> Self {
        Self {
            hash: 0xcbf2_9ce4_8422_2325_u64,
        }
    }

    fn update(&mut self, bytes: &[u8]) {
        for byte in bytes {
            self.hash ^= *byte as u64;
            self.hash = self.hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }

    fn finish(self) -> u64 {
        self.hash
    }
}

fn parse_manifest_value(value: &str) -> String {
    value
        .strip_prefix('"')
        .and_then(|stripped| stripped.strip_suffix('"'))
        .unwrap_or(value)
        .trim()
        .to_string()
}

struct FixtureManifestEntry<'a> {
    group: &'a str,
    name: &'a str,
    path: &'a Path,
    shape: Option<&'a str>,
    notes: Option<&'a str>,
    value_count: usize,
}

fn render_fixture_manifest_block(entry: FixtureManifestEntry<'_>) -> String {
    let mut block = String::new();
    block.push_str("\n[fixture]\n");
    block.push_str(&format!(
        "group = \"{}\"\n",
        escape_manifest_value(entry.group)
    ));
    block.push_str(&format!(
        "name = \"{}\"\n",
        escape_manifest_value(entry.name)
    ));
    block.push_str(&format!(
        "path = \"{}\"\n",
        escape_manifest_value(&entry.path.display().to_string())
    ));
    if let Some(shape) = entry.shape {
        block.push_str(&format!("shape = \"{}\"\n", escape_manifest_value(shape)));
    }
    let notes = match entry.notes {
        Some(notes) if !notes.trim().is_empty() => {
            format!("{notes}; values={}", entry.value_count)
        }
        _ => format!("values={}", entry.value_count),
    };
    block.push_str(&format!("notes = \"{}\"\n", escape_manifest_value(&notes)));
    block
}

fn escape_manifest_value(value: &str) -> String {
    value.replace('\\', "\\\\").replace('"', "\\\"")
}

fn required_manifest_value(value: Option<String>, name: &str) -> Result<String, String> {
    match value {
        Some(value) if !value.trim().is_empty() => Ok(value),
        _ => Err(format!("{name} is required")),
    }
}

fn read_f32le(path: impl AsRef<Path>, max_values: Option<usize>) -> Result<Vec<f32>, String> {
    let path = path.as_ref();
    let (byte_len, value_count) = validate_f32le_file_metadata(path)?;
    if let Some(max_values) = max_values {
        if value_count > max_values {
            return Err(format!(
                "{} contains {value_count} f32 values, exceeding the single-payload limit of {max_values}; use encode-chunked for large tensors",
                path.display()
            ));
        }
    }

    let file = fs::File::open(path)
        .map_err(|error| format!("failed to read {}: {error}", path.display()))?;
    let mut reader = BufReader::new(file);
    let mut buffer = [0_u8; 64 * 1024];
    let mut pending = [0_u8; 4];
    let mut pending_len = 0_usize;
    let mut values = Vec::with_capacity(value_count);

    loop {
        let read = reader
            .read(&mut buffer)
            .map_err(|error| format!("failed to read {}: {error}", path.display()))?;
        if read == 0 {
            break;
        }
        let mut bytes = &buffer[..read];
        if pending_len > 0 {
            let needed = 4 - pending_len;
            if bytes.len() < needed {
                pending[pending_len..pending_len + bytes.len()].copy_from_slice(bytes);
                pending_len += bytes.len();
                continue;
            }
            pending[pending_len..4].copy_from_slice(&bytes[..needed]);
            values.push(f32::from_le_bytes(pending));
            bytes = &bytes[needed..];
        }
        let mut chunks = bytes.chunks_exact(4);
        for chunk in &mut chunks {
            values.push(f32::from_le_bytes(
                chunk.try_into().expect("chunk size checked"),
            ));
        }
        let remainder = chunks.remainder();
        pending[..remainder.len()].copy_from_slice(remainder);
        pending_len = remainder.len();
    }

    if pending_len != 0 {
        return Err(format!(
            "{} is not a raw f32le file: trailing partial f32",
            path.display()
        ));
    }
    debug_assert_eq!(values.len() * 4, byte_len);
    Ok(values)
}

fn read_typed_tensor_bytes(
    path: impl AsRef<Path>,
    dtype: TensorDType,
    max_values: Option<usize>,
) -> Result<Vec<u8>, String> {
    let path = path.as_ref();
    let (byte_len, value_count) = validate_typed_tensor_file_metadata(path, dtype)?;
    if let Some(max_values) = max_values {
        if value_count > max_values {
            return Err(format!(
                "{} contains {value_count} {} values, exceeding the single-payload limit of {max_values}; use encode-chunked for large tensors",
                path.display(),
                dtype.as_str()
            ));
        }
    }
    fs::read(path)
        .map_err(|error| format!("failed to read {}: {error}", path.display()))
        .and_then(|bytes| {
            if bytes.len() == byte_len {
                Ok(bytes)
            } else {
                Err(format!("failed to read complete {}", path.display()))
            }
        })
}

fn validate_f32le_file_metadata(path: &Path) -> Result<(usize, usize), String> {
    let metadata = fs::metadata(path)
        .map_err(|error| format!("failed to stat {}: {error}", path.display()))?;
    if !metadata.is_file() {
        return Err(format!("{} is not a file", path.display()));
    }
    let byte_len = usize::try_from(metadata.len())
        .map_err(|_| format!("{} is too large for this platform", path.display()))?;
    if byte_len % 4 != 0 {
        return Err(format!(
            "{} is not a raw f32le file: byte length {} is not divisible by 4",
            path.display(),
            byte_len
        ));
    }
    let value_count = byte_len / 4;
    Ok((byte_len, value_count))
}

fn validate_typed_tensor_file_metadata(
    path: &Path,
    dtype: TensorDType,
) -> Result<(usize, usize), String> {
    let metadata = fs::metadata(path)
        .map_err(|error| format!("failed to stat {}: {error}", path.display()))?;
    if !metadata.is_file() {
        return Err(format!("{} is not a file", path.display()));
    }
    let byte_len = usize::try_from(metadata.len())
        .map_err(|_| format!("{} is too large for this platform", path.display()))?;
    let width = dtype.element_width();
    if byte_len % width != 0 {
        return Err(format!(
            "{} is not a raw {}le file: byte length {} is not divisible by {}",
            path.display(),
            dtype.as_str(),
            byte_len,
            width
        ));
    }
    Ok((byte_len, byte_len / width))
}

fn encode_f32le_file_to_qatc_atomic(
    input_path: impl AsRef<Path>,
    output_path: impl AsRef<Path>,
    max_values_per_chunk: usize,
    config: Phase1Config,
) -> Result<(), String> {
    let input_path = input_path.as_ref();
    let output_path = output_path.as_ref();
    if max_values_per_chunk == 0 || max_values_per_chunk > MAX_VALUES_PER_PAYLOAD {
        return Err(format!("chunk size is invalid: {max_values_per_chunk}"));
    }
    let (_, value_count) = validate_f32le_file_metadata(input_path)?;
    let chunk_count = if value_count == 0 {
        1
    } else {
        value_count.div_ceil(max_values_per_chunk)
    };
    if chunk_count > u32::MAX as usize {
        return Err("chunked container is invalid".to_string());
    }

    let file = fs::File::open(input_path)
        .map_err(|error| format!("failed to read {}: {error}", input_path.display()))?;
    let mut reader = BufReader::with_capacity(STREAM_IO_BUF_BYTES, file);
    let chunk_byte_len = max_values_per_chunk
        .checked_mul(4)
        .ok_or_else(|| format!("chunk size is invalid: {max_values_per_chunk}"))?;
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(chunk_byte_len).map_err(|_| {
        format!(
            "failed to allocate chunk buffer for {}",
            input_path.display()
        )
    })?;
    bytes.resize(chunk_byte_len, 0);
    let mut values = Vec::with_capacity(max_values_per_chunk);
    write_atomic_with_capacity(output_path, STREAM_IO_BUF_BYTES, |writer| {
        write_qatc_header(writer, value_count, chunk_count, 0)
            .map_err(|error| format!("failed to write {}: {error}", output_path.display()))?;
        let mut container_checksum = FNV_OFFSET;
        if value_count == 0 {
            let payload = try_encode_qatq_exact_with_config(&[], config)
                .map_err(|error| error.to_string())?;
            container_checksum = qatc_checksum_chunk(container_checksum, &payload);
            write_qatc_chunk(writer, &payload, output_path)?;
        } else {
            let mut remaining_values = value_count;
            while remaining_values > 0 {
                let chunk_values = remaining_values.min(max_values_per_chunk);
                let chunk_bytes = chunk_values * 4;
                reader
                    .read_exact(&mut bytes[..chunk_bytes])
                    .map_err(|error| format!("failed to read {}: {error}", input_path.display()))?;
                decode_f32le_chunk_into(&bytes[..chunk_bytes], &mut values);
                let payload = try_encode_qatq_exact_with_config(&values, config)
                    .map_err(|error| error.to_string())?;
                container_checksum = qatc_checksum_chunk(container_checksum, &payload);
                write_qatc_chunk(writer, &payload, output_path)?;
                remaining_values -= chunk_values;
            }
        }
        patch_qatc_checksum(writer, container_checksum, output_path)?;
        Ok(())
    })
}

fn encode_typed_file_to_qatc_atomic(
    input_path: impl AsRef<Path>,
    output_path: impl AsRef<Path>,
    max_values_per_chunk: usize,
    dtype: TensorDType,
) -> Result<(), String> {
    let input_path = input_path.as_ref();
    let output_path = output_path.as_ref();
    if max_values_per_chunk == 0 || max_values_per_chunk > MAX_VALUES_PER_PAYLOAD {
        return Err(format!("chunk size is invalid: {max_values_per_chunk}"));
    }
    let (_, value_count) = validate_typed_tensor_file_metadata(input_path, dtype)?;
    let chunk_count = if value_count == 0 {
        1
    } else {
        value_count.div_ceil(max_values_per_chunk)
    };
    if chunk_count > u32::MAX as usize {
        return Err("chunked container is invalid".to_string());
    }

    let file = fs::File::open(input_path)
        .map_err(|error| format!("failed to read {}: {error}", input_path.display()))?;
    let mut reader = BufReader::with_capacity(STREAM_IO_BUF_BYTES, file);
    let chunk_byte_len = max_values_per_chunk
        .checked_mul(dtype.element_width())
        .ok_or_else(|| format!("chunk size is invalid: {max_values_per_chunk}"))?;
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(chunk_byte_len).map_err(|_| {
        format!(
            "failed to allocate chunk buffer for {}",
            input_path.display()
        )
    })?;
    bytes.resize(chunk_byte_len, 0);
    write_atomic_with_capacity(output_path, STREAM_IO_BUF_BYTES, |writer| {
        write_qatc_header(writer, value_count, chunk_count, 0)
            .map_err(|error| format!("failed to write {}: {error}", output_path.display()))?;
        let mut container_checksum = FNV_OFFSET;
        if value_count == 0 {
            let payload =
                try_encode_qatq_exact_tensor_le(&[], dtype).map_err(|error| error.to_string())?;
            container_checksum = qatc_checksum_chunk(container_checksum, &payload);
            write_qatc_chunk(writer, &payload, output_path)?;
        } else {
            let mut remaining_values = value_count;
            while remaining_values > 0 {
                let chunk_values = remaining_values.min(max_values_per_chunk);
                let chunk_bytes = chunk_values * dtype.element_width();
                reader
                    .read_exact(&mut bytes[..chunk_bytes])
                    .map_err(|error| format!("failed to read {}: {error}", input_path.display()))?;
                let payload = try_encode_qatq_exact_tensor_le(&bytes[..chunk_bytes], dtype)
                    .map_err(|error| error.to_string())?;
                container_checksum = qatc_checksum_chunk(container_checksum, &payload);
                write_qatc_chunk(writer, &payload, output_path)?;
                remaining_values -= chunk_values;
            }
        }
        patch_qatc_checksum(writer, container_checksum, output_path)?;
        Ok(())
    })
}

fn decode_f32le_chunk_into(bytes: &[u8], values: &mut Vec<f32>) {
    debug_assert_eq!(bytes.len() % 4, 0);
    values.clear();
    values.extend(
        bytes
            .chunks_exact(4)
            .map(|chunk| f32::from_le_bytes(chunk.try_into().expect("chunk size checked"))),
    );
}

fn write_qatc_header(
    writer: &mut impl Write,
    total_values: usize,
    chunk_count: usize,
    container_checksum: u64,
) -> std::io::Result<()> {
    writer.write_all(QATC_MAGIC)?;
    writer.write_all(&[QATC_VERSION, QATQ_EXACT_MODE_ID, 0, 0])?;
    writer.write_all(&(total_values as u64).to_be_bytes())?;
    writer.write_all(&(chunk_count as u32).to_be_bytes())?;
    writer.write_all(&[0, 0, 0, 0])?;
    writer.write_all(&container_checksum.to_be_bytes())?;
    Ok(())
}

fn patch_qatc_checksum(
    writer: &mut BufWriter<fs::File>,
    container_checksum: u64,
    output_path: &Path,
) -> Result<(), String> {
    writer
        .flush()
        .and_then(|_| writer.seek(SeekFrom::Start(24)).map(|_| ()))
        .and_then(|_| writer.write_all(&container_checksum.to_be_bytes()))
        .and_then(|_| writer.seek(SeekFrom::End(0)).map(|_| ()))
        .map_err(|error| format!("failed to finalize {}: {error}", output_path.display()))
}

fn qatc_checksum_chunk(mut hash: u64, payload: &[u8]) -> u64 {
    for byte in (payload.len() as u32).to_be_bytes() {
        hash = (hash ^ (byte as u64)).wrapping_mul(FNV_PRIME);
    }
    let mut chunks = payload.chunks_exact(8);
    for chunk in &mut chunks {
        for &byte in chunk {
            hash = (hash ^ (byte as u64)).wrapping_mul(FNV_PRIME);
        }
    }
    for &byte in chunks.remainder() {
        hash = (hash ^ (byte as u64)).wrapping_mul(FNV_PRIME);
    }
    hash
}

fn write_qatc_chunk(
    writer: &mut impl Write,
    payload: &[u8],
    output_path: &Path,
) -> Result<(), String> {
    if payload.len() > u32::MAX as usize {
        return Err("chunked container is invalid".to_string());
    }
    writer
        .write_all(&(payload.len() as u32).to_be_bytes())
        .and_then(|_| writer.write_all(payload))
        .map_err(|error| format!("failed to write {}: {error}", output_path.display()))
}

fn write_f32le_atomic(path: impl AsRef<Path>, values: &[f32]) -> Result<(), String> {
    let path = path.as_ref();
    write_atomic_with(path, |writer| {
        write_f32le_values(writer, values)
            .map_err(|error| format!("failed to write {}: {error}", path.display()))
    })
}

fn write_bytes_atomic(path: impl AsRef<Path>, bytes: &[u8]) -> Result<(), String> {
    let path = path.as_ref();
    write_atomic_with(path, |writer| {
        writer
            .write_all(bytes)
            .map_err(|error| format!("failed to write {}: {error}", path.display()))
    })
}

fn write_atomic_with(
    path: &Path,
    write: impl FnOnce(&mut BufWriter<fs::File>) -> Result<(), String>,
) -> Result<(), String> {
    write_atomic_with_capacity(path, 8 * 1024, write)
}

fn write_atomic_with_capacity(
    path: &Path,
    buf_capacity: usize,
    write: impl FnOnce(&mut BufWriter<fs::File>) -> Result<(), String>,
) -> Result<(), String> {
    let temp_path = temp_output_path(path);
    let mut options = fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let file = options
        .open(&temp_path)
        .map_err(|error| format!("failed to create {}: {error}", temp_path.display()))?;
    let result = (|| {
        let mut writer = BufWriter::with_capacity(buf_capacity, file);
        write(&mut writer)?;
        writer
            .flush()
            .map_err(|error| format!("failed to flush {}: {error}", temp_path.display()))?;
        drop(writer);
        fs::rename(&temp_path, path).map_err(|error| {
            format!(
                "failed to move {} to {}: {error}",
                temp_path.display(),
                path.display()
            )
        })
    })();
    if result.is_err() {
        let _ = fs::remove_file(&temp_path);
    }
    result
}

fn write_f32le_values(writer: &mut impl Write, values: &[f32]) -> std::io::Result<()> {
    let mut buf = Vec::new();
    write_f32le_values_buffered(writer, values, &mut buf)
}

fn write_f32le_values_buffered(
    writer: &mut impl Write,
    values: &[f32],
    bytes: &mut Vec<u8>,
) -> std::io::Result<()> {
    const BUFFER_VALUES: usize = 16_384;
    let max_bytes = BUFFER_VALUES * 4;
    if bytes.capacity() < max_bytes {
        bytes.reserve(max_bytes - bytes.capacity());
    }
    bytes.clear();
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
        if bytes.len() == max_bytes {
            writer.write_all(bytes)?;
            bytes.clear();
        }
    }
    if !bytes.is_empty() {
        writer.write_all(bytes)?;
        bytes.clear();
    }
    Ok(())
}

fn temp_output_path(path: &Path) -> PathBuf {
    let mut temp = path.as_os_str().to_owned();
    temp.push(format!(".tmp.{}", std::process::id()));
    PathBuf::from(temp)
}

fn parse_seed(value: &str) -> Result<u64, String> {
    if let Some(hex) = value
        .strip_prefix("0x")
        .or_else(|| value.strip_prefix("0X"))
    {
        u64::from_str_radix(hex, 16).map_err(|error| format!("invalid hex seed {value}: {error}"))
    } else {
        value
            .parse::<u64>()
            .map_err(|error| format!("invalid seed {value}: {error}"))
    }
}

fn parse_dtype(value: &str) -> Result<TensorDType, String> {
    match value {
        "f32" => Ok(TensorDType::F32),
        "f16" => Ok(TensorDType::F16),
        "bf16" => Ok(TensorDType::BF16),
        other => Err(format!(
            "unsupported dtype {other}; expected f32, f16, or bf16"
        )),
    }
}

fn print_usage() {
    eprintln!("usage:");
    #[cfg(feature = "checkpoint")]
    eprintln!("  qatq checkpoint --help");
    eprintln!(
        "  qatq encode [--mode <lossy-i4|lossless-f32|turboquant-q4|phase1-q4|qatq-exact>] [--dtype <f32|f16|bf16>] [--stride-elements <usize>] [--seed <u64>] <input> <output.qatq>"
    );
    eprintln!("    default mode: qatq-exact");
    eprintln!(
        "  qatq encode-chunked --max-values-per-chunk <usize> [--dtype <f32|f16|bf16>] [--seed <u64>] <input> <output.qatc>"
    );
    eprintln!("  qatq decode <input.qatq|input.qatc> <output.rawle>");
    eprintln!(
        "  qatq fixture add --manifest <path> --name <name> --path <tensor.f32le> [--group <group>] [--shape <shape>] [--notes <notes>]"
    );
    eprintln!("  qatq fixture verify --manifest <path> [--output <audit.md>]");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn atomic_output_preserves_a_staging_file_it_did_not_create() {
        let directory =
            std::env::temp_dir().join(format!("qatq-stage-owner-{}", std::process::id()));
        fs::create_dir(&directory).unwrap();
        let output = directory.join("result");
        let staged = temp_output_path(&output);
        fs::write(&staged, b"existing staged contents").unwrap();
        let result = write_bytes_atomic(&output, b"new output");
        assert!(result.is_err());
        assert_eq!(fs::read(staged).unwrap(), b"existing staged contents");
        assert!(!output.exists());
        fs::remove_dir_all(directory).unwrap();
    }
}
