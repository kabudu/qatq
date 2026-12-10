use std::{
    env, fs,
    hint::black_box,
    io::{BufReader, BufWriter, Read, Write},
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

use qatq::{
    compression_ratio, decode, decode_lossy_i4, decode_phase1_q4, decode_turboquant_q4,
    encode_lossless_f32, encode_lossy_i4, encode_phase1_q4, encode_qatq_exact,
    encode_qatq_exact_container, encode_qatq_exact_exhaustive, encode_turboquant_q4,
    estimate_turboquant_q4_inner_product, qatq_exact_strategy,
};

const ITERATIONS: usize = 200;
const TIMING_SAMPLES: usize = 3;
const DEBUG_ITERATIONS: usize = 5;
const DEBUG_TIMING_SAMPLES: usize = 1;
const CONTAINER_CHUNK_VALUES: usize = 65_536;

fn main() {
    if let Err(error) = run() {
        eprintln!("qatq-bench: {error}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let options = parse_options()?;
    let mut dataset_specs = Vec::new();
    if options.include_synthetic {
        dataset_specs.extend([
            dataset_smooth_sine(16_384),
            dataset_kv_like(16_384),
            dataset_spiky(16_384),
            dataset_bit_delta(16_384),
        ]);
    }
    dataset_specs.extend(options.inputs.iter().cloned().map(DatasetSpec::External));
    for manifest_path in &options.manifests {
        dataset_specs.extend(
            read_manifest_fixtures(manifest_path)?
                .into_iter()
                .map(DatasetSpec::External),
        );
    }
    if dataset_specs.is_empty() {
        return Err("no benchmark datasets selected".to_string());
    }
    preflight_external_datasets(&dataset_specs)?;

    let should_benchmark = options.output.is_some()
        || options.paper_output.is_some()
        || options.gate_output.is_some()
        || (options.quality_output.is_none() && options.task_quality_output.is_none());
    let mut benchmarked = Vec::with_capacity(if should_benchmark {
        dataset_specs.len()
    } else {
        0
    });
    let mut quality = Vec::new();
    let mut task_quality = Vec::new();
    for dataset_spec in dataset_specs {
        let dataset = load_dataset(dataset_spec)?;
        if options.quality_output.is_some() {
            quality.push(quality_dataset(&dataset)?);
        }
        if options.task_quality_output.is_some() {
            task_quality.push(task_quality_dataset(&dataset)?);
        }
        if should_benchmark {
            let summary = dataset.summary();
            let results = benchmark_dataset(&dataset, options.exact_only)?;
            benchmarked.push(BenchmarkedDataset { summary, results });
        }
    }

    let mut report = String::new();
    if should_benchmark {
        report = render_benchmark_report(&benchmarked, &options);
    }

    if let Some(path) = options.paper_output.as_ref() {
        write_text_atomic(path, &render_paper_summary(&benchmarked))?;
    }
    if let Some(path) = options.quality_output.as_ref() {
        write_text_atomic(path, &render_quality_summary(&quality))?;
    }
    if let Some(path) = options.task_quality_output.as_ref() {
        write_text_atomic(path, &render_task_quality_summary(&task_quality))?;
    }
    if let Some(path) = options.gate_output.as_ref() {
        let gate = evaluate_gate(&benchmarked, &options);
        write_text_atomic(path, &gate.report)?;
        if !gate.passed {
            return Err(format!("benchmark gate failed; see {}", path.display()));
        }
    }

    if let Some(path) = options.output {
        write_text_atomic(&path, &report)?;
    } else if should_benchmark {
        print!("{report}");
    }
    Ok(())
}

fn parse_options() -> Result<BenchOptions, String> {
    let args: Vec<String> = env::args().collect();
    let mut output = None;
    let mut paper_output = None;
    let mut quality_output = None;
    let mut task_quality_output = None;
    let mut gate_output = None;
    let mut gate_require_external = false;
    let mut gate_policy = GatePolicy::Custom;
    let mut include_synthetic = true;
    let mut exact_only = false;
    let mut max_exact_ratio = None;
    let mut max_exact_encode_us = None;
    let mut max_exact_decode_us = None;
    let mut max_exact_decode_ns_per_value = None;
    let mut max_exact_container_ratio = None;
    let mut max_exact_container_decode_us = None;
    let mut max_exact_container_decode_ns_per_value = None;
    let mut inputs = Vec::new();
    let mut manifests = Vec::new();
    let mut index = 1;
    while index < args.len() {
        match args[index].as_str() {
            "--output" => {
                index += 1;
                let path = args
                    .get(index)
                    .ok_or_else(|| "--output requires a path".to_string())?;
                output = Some(PathBuf::from(path));
            }
            "--paper-output" => {
                index += 1;
                let path = args
                    .get(index)
                    .ok_or_else(|| "--paper-output requires a path".to_string())?;
                paper_output = Some(PathBuf::from(path));
            }
            "--quality-output" => {
                index += 1;
                let path = args
                    .get(index)
                    .ok_or_else(|| "--quality-output requires a path".to_string())?;
                quality_output = Some(PathBuf::from(path));
            }
            "--task-quality-output" => {
                index += 1;
                let path = args
                    .get(index)
                    .ok_or_else(|| "--task-quality-output requires a path".to_string())?;
                task_quality_output = Some(PathBuf::from(path));
            }
            "--gate-output" => {
                index += 1;
                let path = args
                    .get(index)
                    .ok_or_else(|| "--gate-output requires a path".to_string())?;
                gate_output = Some(PathBuf::from(path));
            }
            "--gate-require-external" => {
                gate_require_external = true;
            }
            "--gate-policy" => {
                index += 1;
                gate_policy = parse_gate_policy(args.get(index))?;
            }
            "--no-synthetic" => {
                include_synthetic = false;
            }
            "--exact-only" => {
                exact_only = true;
            }
            "--max-exact-ratio" => {
                index += 1;
                max_exact_ratio = Some(parse_f64_arg(args.get(index), "--max-exact-ratio")?);
            }
            "--max-exact-encode-us" => {
                index += 1;
                max_exact_encode_us =
                    Some(parse_f64_arg(args.get(index), "--max-exact-encode-us")?);
            }
            "--max-exact-decode-us" => {
                index += 1;
                max_exact_decode_us =
                    Some(parse_f64_arg(args.get(index), "--max-exact-decode-us")?);
            }
            "--max-exact-decode-ns-per-value" => {
                index += 1;
                max_exact_decode_ns_per_value = Some(parse_f64_arg(
                    args.get(index),
                    "--max-exact-decode-ns-per-value",
                )?);
            }
            "--max-exact-container-ratio" => {
                index += 1;
                max_exact_container_ratio = Some(parse_f64_arg(
                    args.get(index),
                    "--max-exact-container-ratio",
                )?);
            }
            "--max-exact-container-decode-us" => {
                index += 1;
                max_exact_container_decode_us = Some(parse_f64_arg(
                    args.get(index),
                    "--max-exact-container-decode-us",
                )?);
            }
            "--max-exact-container-decode-ns-per-value" => {
                index += 1;
                max_exact_container_decode_ns_per_value = Some(parse_f64_arg(
                    args.get(index),
                    "--max-exact-container-decode-ns-per-value",
                )?);
            }
            "--input" => {
                index += 1;
                let spec = args
                    .get(index)
                    .ok_or_else(|| "--input requires name:path.f32le".to_string())?;
                inputs.push(parse_fixture_input(spec)?);
            }
            "--manifest" => {
                index += 1;
                let path = args
                    .get(index)
                    .ok_or_else(|| "--manifest requires a path".to_string())?;
                manifests.push(PathBuf::from(path));
            }
            "--help" | "-h" => return Err(usage()),
            other => return Err(format!("unknown argument {other}\n{}", usage())),
        }
        index += 1;
    }
    Ok(BenchOptions {
        output,
        paper_output,
        quality_output,
        task_quality_output,
        gate_output,
        gate_require_external,
        gate_policy,
        include_synthetic,
        exact_only,
        max_exact_ratio,
        max_exact_encode_us,
        max_exact_decode_us,
        max_exact_decode_ns_per_value,
        max_exact_container_ratio,
        max_exact_container_decode_us,
        max_exact_container_decode_ns_per_value,
        inputs,
        manifests,
    })
}

fn parse_f64_arg(value: Option<&String>, name: &str) -> Result<f64, String> {
    let value = value.ok_or_else(|| format!("{name} requires a numeric value"))?;
    let parsed = value
        .parse::<f64>()
        .map_err(|error| format!("invalid {name} value {value}: {error}"))?;
    if !parsed.is_finite() || parsed < 0.0 {
        return Err(format!("{name} must be finite and non-negative"));
    }
    Ok(parsed)
}

fn parse_fixture_input(spec: &str) -> Result<FixtureInput, String> {
    let (name, path) = spec
        .split_once(':')
        .ok_or_else(|| format!("invalid fixture {spec}: expected name:path.f32le"))?;
    if name.trim().is_empty() {
        return Err(format!("invalid fixture {spec}: fixture name is empty"));
    }
    if path.trim().is_empty() {
        return Err(format!("invalid fixture {spec}: fixture path is empty"));
    }
    Ok(FixtureInput {
        group: "fixture".to_string(),
        name: name.to_string(),
        path: PathBuf::from(path),
        shape: None,
        notes: None,
    })
}

fn usage() -> String {
    "usage: qatq-bench [--output <path>] [--paper-output <path>] [--quality-output <path>] [--task-quality-output <path>] [--gate-output <path>] [--gate-require-external] [--gate-policy custom|production-kv|latency-budget|competitive-compression] [--no-synthetic] [--exact-only] [--max-exact-ratio <f64>] [--max-exact-encode-us <f64>] [--max-exact-decode-us <f64>] [--max-exact-decode-ns-per-value <f64>] [--max-exact-container-ratio <f64>] [--max-exact-container-decode-us <f64>] [--max-exact-container-decode-ns-per-value <f64>] [--input <name>:<path.f32le>]... [--manifest <path>]...".to_string()
}

struct BenchOptions {
    output: Option<PathBuf>,
    paper_output: Option<PathBuf>,
    quality_output: Option<PathBuf>,
    task_quality_output: Option<PathBuf>,
    gate_output: Option<PathBuf>,
    gate_require_external: bool,
    gate_policy: GatePolicy,
    include_synthetic: bool,
    exact_only: bool,
    max_exact_ratio: Option<f64>,
    max_exact_encode_us: Option<f64>,
    max_exact_decode_us: Option<f64>,
    max_exact_decode_ns_per_value: Option<f64>,
    max_exact_container_ratio: Option<f64>,
    max_exact_container_decode_us: Option<f64>,
    max_exact_container_decode_ns_per_value: Option<f64>,
    inputs: Vec<FixtureInput>,
    manifests: Vec<PathBuf>,
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum GatePolicy {
    Custom,
    ProductionKv,
    LatencyBudget,
    CompetitiveCompression,
}

impl GatePolicy {
    fn label(self) -> &'static str {
        match self {
            GatePolicy::Custom => "custom",
            GatePolicy::ProductionKv => "production-kv",
            GatePolicy::LatencyBudget => "latency-budget",
            GatePolicy::CompetitiveCompression => "competitive-compression",
        }
    }

    fn readiness_role(self) -> &'static str {
        match self {
            GatePolicy::Custom => "caller-defined gate",
            GatePolicy::ProductionKv => {
                "production readiness for mixed-size external KV tensors; use throughput-normalized decode ns/value ceilings"
            }
            GatePolicy::LatencyBudget => {
                "service-budget analysis; fixed absolute microsecond ceilings are not the large-tensor production readiness gate"
            }
            GatePolicy::CompetitiveCompression => {
                "competitive compression regression gate; compression-positive QATQ exact rows must beat zstd/lz4 raw-f32le baselines"
            }
        }
    }
}

fn parse_gate_policy(value: Option<&String>) -> Result<GatePolicy, String> {
    let value = value.ok_or_else(|| "--gate-policy requires a value".to_string())?;
    match value.as_str() {
        "custom" => Ok(GatePolicy::Custom),
        "production-kv" => Ok(GatePolicy::ProductionKv),
        "latency-budget" => Ok(GatePolicy::LatencyBudget),
        "competitive-compression" => Ok(GatePolicy::CompetitiveCompression),
        other => Err(format!(
            "invalid --gate-policy value {other}; expected custom, production-kv, latency-budget, or competitive-compression"
        )),
    }
}

#[derive(Clone)]
struct FixtureInput {
    group: String,
    name: String,
    path: PathBuf,
    shape: Option<String>,
    notes: Option<String>,
}

#[derive(Clone)]
enum DatasetSpec {
    Synthetic {
        group: &'static str,
        name: &'static str,
        values: Vec<f32>,
        shape: Option<String>,
        notes: Option<String>,
    },
    External(FixtureInput),
}

fn load_dataset(spec: DatasetSpec) -> Result<Dataset, String> {
    match spec {
        DatasetSpec::Synthetic {
            group,
            name,
            values,
            shape,
            notes,
        } => Ok(Dataset {
            group: group.to_string(),
            name: name.to_string(),
            source: DatasetSource::Synthetic,
            values,
            shape,
            notes,
        }),
        DatasetSpec::External(fixture) => read_fixture_dataset(&fixture),
    }
}

fn preflight_external_datasets(specs: &[DatasetSpec]) -> Result<(), String> {
    for spec in specs {
        let DatasetSpec::External(fixture) = spec else {
            continue;
        };
        validate_f32le_file_metadata(&fixture.path)?;
    }
    Ok(())
}

fn benchmark_dataset(dataset: &Dataset, exact_only: bool) -> Result<Vec<BenchResult>, String> {
    if exact_only {
        return benchmark_exact_dataset(dataset);
    }

    let raw_encoded = encode_raw_f32le(&dataset.values);
    let raw_decoded = decode_raw_f32le(&raw_encoded)?;
    let zstd_encoded = encode_zstd_raw_f32le(&dataset.values)?;
    let zstd_decoded = decode_zstd_raw_f32le(&zstd_encoded)?;
    let lz4_encoded = encode_lz4_raw_f32le(&dataset.values);
    let lz4_decoded = decode_lz4_raw_f32le(&lz4_encoded)?;
    let fp8_encoded = encode_fp8_e4m3(&dataset.values);
    let fp8_decoded = decode_fp8_e4m3(&fp8_encoded);
    let lossy_encoded = encode_lossy_i4(&dataset.values);
    let lossy_decoded = decode_lossy_i4(&lossy_encoded).map_err(|error| error.to_string())?;
    let turboquant_encoded = encode_turboquant_q4(&dataset.values);
    let turboquant_decoded =
        decode_turboquant_q4(&turboquant_encoded).map_err(|error| error.to_string())?;
    let lossless_encoded = encode_lossless_f32(&dataset.values);
    let lossless_decoded = decode(&lossless_encoded).map_err(|error| error.to_string())?;
    let phase1_encoded = encode_phase1_q4(&dataset.values);
    let phase1_decoded = decode_phase1_q4(&phase1_encoded).map_err(|error| error.to_string())?;
    let exact_encoded = encode_qatq_exact(&dataset.values);
    let exact_decoded = decode(&exact_encoded).map_err(|error| error.to_string())?;
    let exact_exhaustive_encoded = encode_qatq_exact_exhaustive(&dataset.values);
    let exact_exhaustive_decoded =
        decode(&exact_exhaustive_encoded).map_err(|error| error.to_string())?;
    let exact_container_encoded =
        encode_qatq_exact_container(&dataset.values, CONTAINER_CHUNK_VALUES)
            .map_err(|error| error.to_string())?;
    let exact_container_decoded =
        decode(&exact_container_encoded).map_err(|error| error.to_string())?;

    let mut results = Vec::new();
    results.push(BenchResult::new(
        "raw-f32le",
        raw_encoded.len(),
        dataset.values.len(),
        None,
        time_encode(|| encode_raw_f32le(&dataset.values)),
        time_decode(|| decode_raw_f32le(&raw_encoded).expect("raw decode")),
        &dataset.values,
        &raw_decoded,
    ));
    results.push(BenchResult::new(
        "lossless-f32",
        lossless_encoded.len(),
        dataset.values.len(),
        None,
        time_encode(|| encode_lossless_f32(&dataset.values)),
        time_decode(|| decode(&lossless_encoded).expect("lossless decode")),
        &dataset.values,
        &lossless_decoded,
    ));
    results.push(BenchResult::new(
        "zstd-raw-f32le",
        zstd_encoded.len(),
        dataset.values.len(),
        None,
        time_encode(|| encode_zstd_raw_f32le(&dataset.values).expect("zstd encode")),
        time_decode(|| decode_zstd_raw_f32le(&zstd_encoded).expect("zstd decode")),
        &dataset.values,
        &zstd_decoded,
    ));
    results.push(BenchResult::new(
        "lz4-raw-f32le",
        lz4_encoded.len(),
        dataset.values.len(),
        None,
        time_encode(|| encode_lz4_raw_f32le(&dataset.values)),
        time_decode(|| decode_lz4_raw_f32le(&lz4_encoded).expect("lz4 decode")),
        &dataset.values,
        &lz4_decoded,
    ));
    results.push(BenchResult::new(
        "fp8-e4m3",
        fp8_encoded.len(),
        dataset.values.len(),
        None,
        time_encode(|| encode_fp8_e4m3(&dataset.values)),
        time_decode(|| decode_fp8_e4m3(&fp8_encoded)),
        &dataset.values,
        &fp8_decoded,
    ));
    results.push(BenchResult::new(
        "lossy-i4",
        lossy_encoded.len(),
        dataset.values.len(),
        None,
        time_encode(|| encode_lossy_i4(&dataset.values)),
        time_decode(|| decode_lossy_i4(&lossy_encoded).expect("lossy decode")),
        &dataset.values,
        &lossy_decoded,
    ));
    results.push(BenchResult::new(
        "turboquant-q4",
        turboquant_encoded.len(),
        dataset.values.len(),
        None,
        time_encode(|| encode_turboquant_q4(&dataset.values)),
        time_decode(|| decode_turboquant_q4(&turboquant_encoded).expect("turboquant decode")),
        &dataset.values,
        &turboquant_decoded,
    ));
    results.push(BenchResult::new(
        "phase1-q4",
        phase1_encoded.len(),
        dataset.values.len(),
        None,
        time_encode(|| encode_phase1_q4(&dataset.values)),
        time_decode(|| decode_phase1_q4(&phase1_encoded).expect("phase1 decode")),
        &dataset.values,
        &phase1_decoded,
    ));
    results.push(BenchResult::new(
        "qatq-exact",
        exact_encoded.len(),
        dataset.values.len(),
        exact_strategy_label(&exact_encoded),
        time_encode(|| encode_qatq_exact(&dataset.values)),
        time_decode(|| decode(&exact_encoded).expect("exact decode")),
        &dataset.values,
        &exact_decoded,
    ));
    results.push(BenchResult::new(
        "qatq-exact-exhaustive",
        exact_exhaustive_encoded.len(),
        dataset.values.len(),
        exact_strategy_label(&exact_exhaustive_encoded),
        time_encode(|| encode_qatq_exact_exhaustive(&dataset.values)),
        time_decode(|| decode(&exact_exhaustive_encoded).expect("exact exhaustive decode")),
        &dataset.values,
        &exact_exhaustive_decoded,
    ));
    results.push(BenchResult::new(
        "qatq-exact-container",
        exact_container_encoded.len(),
        dataset.values.len(),
        Some("qatc-container"),
        time_encode(|| {
            encode_qatq_exact_container(&dataset.values, CONTAINER_CHUNK_VALUES)
                .expect("exact container encode")
        }),
        time_decode(|| decode(&exact_container_encoded).expect("exact container decode")),
        &dataset.values,
        &exact_container_decoded,
    ));
    Ok(results)
}

fn benchmark_exact_dataset(dataset: &Dataset) -> Result<Vec<BenchResult>, String> {
    let zstd_encoded = encode_zstd_raw_f32le(&dataset.values)?;
    let zstd_decoded = decode_zstd_raw_f32le(&zstd_encoded).map_err(|error| error.to_string())?;
    let lz4_encoded = encode_lz4_raw_f32le(&dataset.values);
    let lz4_decoded = decode_lz4_raw_f32le(&lz4_encoded).map_err(|error| error.to_string())?;
    let exact_encoded = encode_qatq_exact(&dataset.values);
    let exact_decoded = decode(&exact_encoded).map_err(|error| error.to_string())?;
    let exact_container_encoded =
        encode_qatq_exact_container(&dataset.values, CONTAINER_CHUNK_VALUES)
            .map_err(|error| error.to_string())?;
    let exact_container_decoded =
        decode(&exact_container_encoded).map_err(|error| error.to_string())?;

    Ok(vec![
        BenchResult::new(
            "zstd-raw-f32le",
            zstd_encoded.len(),
            dataset.values.len(),
            None,
            time_encode(|| encode_zstd_raw_f32le(&dataset.values).expect("zstd encode")),
            time_decode(|| decode_zstd_raw_f32le(&zstd_encoded).expect("zstd decode")),
            &dataset.values,
            &zstd_decoded,
        ),
        BenchResult::new(
            "lz4-raw-f32le",
            lz4_encoded.len(),
            dataset.values.len(),
            None,
            time_encode(|| encode_lz4_raw_f32le(&dataset.values)),
            time_decode(|| decode_lz4_raw_f32le(&lz4_encoded).expect("lz4 decode")),
            &dataset.values,
            &lz4_decoded,
        ),
        BenchResult::new(
            "qatq-exact",
            exact_encoded.len(),
            dataset.values.len(),
            exact_strategy_label(&exact_encoded),
            time_encode(|| encode_qatq_exact(&dataset.values)),
            time_decode(|| decode(&exact_encoded).expect("exact decode")),
            &dataset.values,
            &exact_decoded,
        ),
        BenchResult::new(
            "qatq-exact-container",
            exact_container_encoded.len(),
            dataset.values.len(),
            Some("qatc-container"),
            time_encode(|| {
                encode_qatq_exact_container(&dataset.values, CONTAINER_CHUNK_VALUES)
                    .expect("exact container encode")
            }),
            time_decode(|| decode(&exact_container_encoded).expect("exact container decode")),
            &dataset.values,
            &exact_container_decoded,
        ),
    ])
}

fn exact_strategy_label(payload: &[u8]) -> Option<&'static str> {
    qatq_exact_strategy(payload)
        .ok()
        .map(|strategy| strategy.as_str())
}

fn time_encode<T>(mut f: impl FnMut() -> T) -> f64 {
    time_loop(timing_iterations(), timing_samples(), || {
        black_box(f());
    })
}

fn time_decode<T>(mut f: impl FnMut() -> T) -> f64 {
    time_loop(timing_iterations(), timing_samples(), || {
        black_box(f());
    })
}

fn timing_iterations() -> usize {
    if cfg!(debug_assertions) {
        DEBUG_ITERATIONS
    } else {
        ITERATIONS
    }
}

fn timing_samples() -> usize {
    if cfg!(debug_assertions) {
        DEBUG_TIMING_SAMPLES
    } else {
        TIMING_SAMPLES
    }
}

fn time_loop(iterations: usize, samples: usize, mut f: impl FnMut()) -> f64 {
    let mut best = f64::INFINITY;
    for _ in 0..samples {
        let started = Instant::now();
        for _ in 0..iterations {
            f();
        }
        best = best.min(duration_to_us(started.elapsed()) / iterations as f64);
    }
    best
}

fn duration_to_us(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1_000_000.0
}

struct Dataset {
    group: String,
    name: String,
    source: DatasetSource,
    values: Vec<f32>,
    shape: Option<String>,
    notes: Option<String>,
}

impl Dataset {
    fn summary(&self) -> DatasetSummary {
        DatasetSummary {
            group: self.group.clone(),
            name: self.name.clone(),
            source: self.source,
            value_count: self.values.len(),
            shape: self.shape.clone(),
            notes: self.notes.clone(),
        }
    }
}

struct DatasetSummary {
    group: String,
    name: String,
    source: DatasetSource,
    value_count: usize,
    shape: Option<String>,
    notes: Option<String>,
}

struct BenchmarkedDataset {
    summary: DatasetSummary,
    results: Vec<BenchResult>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum DatasetSource {
    Synthetic,
    External,
}

#[derive(Clone, Debug)]
struct BenchResult {
    codec: &'static str,
    exact_strategy: Option<&'static str>,
    encoded_len: usize,
    ratio: f64,
    encode_us: f64,
    decode_us: f64,
    exact_bits: bool,
    max_abs_error: f32,
    rmse: f32,
}

impl BenchResult {
    fn new(
        codec: &'static str,
        encoded_len: usize,
        value_count: usize,
        exact_strategy: Option<&'static str>,
        encode_us: f64,
        decode_us: f64,
        before: &[f32],
        after: &[f32],
    ) -> Self {
        let (max_abs_error, rmse) = error_metrics(before, after);
        let exact_bits = exact_f32_bits(before, after);
        Self {
            codec,
            exact_strategy,
            encoded_len,
            ratio: compression_ratio(encoded_len, value_count),
            encode_us,
            decode_us,
            exact_bits,
            max_abs_error,
            rmse,
        }
    }
}

struct QualityDataset {
    group: String,
    name: String,
    value_count: usize,
    non_finite_masked: usize,
    probe_count: usize,
    turboquant_ratio: f64,
    phase1_ratio: f64,
    turboquant_qjl: QualityMetrics,
    phase1_decoded: QualityMetrics,
}

struct TaskQualityDataset {
    group: String,
    name: String,
    value_count: usize,
    non_finite_masked: usize,
    record_dim: usize,
    record_count: usize,
    query_count: usize,
    rows: Vec<TaskQualityRow>,
}

struct TaskQualityRow {
    codec: &'static str,
    ratio: f64,
    top1_matches: usize,
    exact_queries: usize,
    mean_score_delta: f64,
    max_score_delta: f64,
}

#[derive(Clone, Copy)]
struct QualityMetrics {
    mean_abs_error: f64,
    rmse: f64,
    max_abs_error: f64,
}

fn quality_dataset(dataset: &Dataset) -> Result<QualityDataset, String> {
    let mut finite_values = Vec::with_capacity(dataset.values.len());
    let mut non_finite_masked = 0_usize;
    for value in &dataset.values {
        if value.is_finite() {
            finite_values.push(*value);
        } else {
            finite_values.push(0.0);
            non_finite_masked += 1;
        }
    }

    let turboquant_encoded = encode_turboquant_q4(&finite_values);
    let phase1_encoded = encode_phase1_q4(&finite_values);
    let phase1_decoded = decode_phase1_q4(&phase1_encoded).map_err(|error| error.to_string())?;
    let probes = quality_query_probes(&finite_values);

    let mut turboquant_errors = Vec::with_capacity(probes.len());
    let mut phase1_errors = Vec::with_capacity(probes.len());
    for query in &probes {
        let exact = inner_product(&finite_values, query);
        let turboquant_estimated = estimate_turboquant_q4_inner_product(&turboquant_encoded, query)
            .map_err(|error| error.to_string())?;
        let phase1_estimated = inner_product(&phase1_decoded, query);
        turboquant_errors.push((turboquant_estimated - exact).abs() as f64);
        phase1_errors.push((phase1_estimated - exact).abs() as f64);
    }

    Ok(QualityDataset {
        group: dataset.group.clone(),
        name: dataset.name.clone(),
        value_count: dataset.values.len(),
        non_finite_masked,
        probe_count: probes.len(),
        turboquant_ratio: compression_ratio(turboquant_encoded.len(), finite_values.len()),
        phase1_ratio: compression_ratio(phase1_encoded.len(), finite_values.len()),
        turboquant_qjl: quality_metrics(&turboquant_errors),
        phase1_decoded: quality_metrics(&phase1_errors),
    })
}

fn task_quality_dataset(dataset: &Dataset) -> Result<TaskQualityDataset, String> {
    const RECORD_DIM: usize = 16;
    let mut finite_values = Vec::with_capacity(dataset.values.len());
    let mut non_finite_masked = 0_usize;
    for value in &dataset.values {
        if value.is_finite() {
            finite_values.push(*value);
        } else {
            finite_values.push(0.0);
            non_finite_masked += 1;
        }
    }
    let record_count = finite_values.len() / RECORD_DIM;
    let task_values = &finite_values[..record_count * RECORD_DIM];
    let query_indices = task_query_indices(record_count);

    let exact_encoded = encode_qatq_exact(task_values);
    let exact_decoded = decode(&exact_encoded).map_err(|error| error.to_string())?;
    let turboquant_encoded = encode_turboquant_q4(task_values);
    let turboquant_decoded =
        decode_turboquant_q4(&turboquant_encoded).map_err(|error| error.to_string())?;
    let phase1_encoded = encode_phase1_q4(task_values);
    let phase1_decoded = decode_phase1_q4(&phase1_encoded).map_err(|error| error.to_string())?;

    let rows = vec![
        task_quality_row(
            "qatq-exact",
            compression_ratio(exact_encoded.len(), task_values.len()),
            task_values,
            &exact_decoded,
            RECORD_DIM,
            &query_indices,
        ),
        task_quality_row(
            "turboquant-q4",
            compression_ratio(turboquant_encoded.len(), task_values.len()),
            task_values,
            &turboquant_decoded,
            RECORD_DIM,
            &query_indices,
        ),
        task_quality_row(
            "phase1-q4",
            compression_ratio(phase1_encoded.len(), task_values.len()),
            task_values,
            &phase1_decoded,
            RECORD_DIM,
            &query_indices,
        ),
    ];

    Ok(TaskQualityDataset {
        group: dataset.group.clone(),
        name: dataset.name.clone(),
        value_count: dataset.values.len(),
        non_finite_masked,
        record_dim: RECORD_DIM,
        record_count,
        query_count: query_indices.len(),
        rows,
    })
}

fn task_query_indices(record_count: usize) -> Vec<usize> {
    if record_count == 0 {
        return Vec::new();
    }
    let candidates = [
        0,
        1.min(record_count - 1),
        record_count / 4,
        record_count / 2,
        (record_count * 3) / 4,
        record_count.saturating_sub(2),
        record_count - 1,
    ];
    let mut indices = Vec::new();
    for candidate in candidates {
        if !indices.contains(&candidate) {
            indices.push(candidate);
        }
    }
    indices
}

fn task_quality_row(
    codec: &'static str,
    ratio: f64,
    original: &[f32],
    decoded: &[f32],
    record_dim: usize,
    query_indices: &[usize],
) -> TaskQualityRow {
    let mut top1_matches = 0_usize;
    let mut score_delta_sum = 0.0_f64;
    let mut max_score_delta = 0.0_f64;
    for &query_index in query_indices {
        let query = record_slice(original, record_dim, query_index);
        let (exact_index, exact_score) = top1_record(original, record_dim, query);
        let (decoded_index, decoded_score) = top1_record(decoded, record_dim, query);
        if exact_index == decoded_index {
            top1_matches += 1;
        }
        let score_delta = (decoded_score - exact_score).abs();
        score_delta_sum += score_delta;
        max_score_delta = max_score_delta.max(score_delta);
    }

    TaskQualityRow {
        codec,
        ratio,
        top1_matches,
        exact_queries: query_indices.len(),
        mean_score_delta: if query_indices.is_empty() {
            0.0
        } else {
            score_delta_sum / query_indices.len() as f64
        },
        max_score_delta,
    }
}

fn record_slice(values: &[f32], record_dim: usize, index: usize) -> &[f32] {
    let start = index * record_dim;
    &values[start..start + record_dim]
}

fn top1_record(values: &[f32], record_dim: usize, query: &[f32]) -> (usize, f64) {
    let mut best_index = 0_usize;
    let mut best_score = f64::NEG_INFINITY;
    for (index, record) in values.chunks_exact(record_dim).enumerate() {
        let score = cosine_similarity(record, query);
        if score > best_score {
            best_score = score;
            best_index = index;
        }
    }
    (best_index, best_score)
}

fn cosine_similarity(left: &[f32], right: &[f32]) -> f64 {
    let mut dot = 0.0_f64;
    let mut left_norm = 0.0_f64;
    let mut right_norm = 0.0_f64;
    for (left, right) in left.iter().zip(right) {
        let left = *left as f64;
        let right = *right as f64;
        dot += left * right;
        left_norm += left * left;
        right_norm += right * right;
    }
    if left_norm == 0.0 || right_norm == 0.0 {
        0.0
    } else {
        dot / (left_norm.sqrt() * right_norm.sqrt())
    }
}

fn quality_query_probes(values: &[f32]) -> Vec<Vec<f32>> {
    if values.is_empty() {
        return vec![Vec::new()];
    }
    let count = values.len();
    let mut self_probe = values.to_vec();
    normalize_query(&mut self_probe);

    let mut alternating = (0..count)
        .map(|index| if index % 2 == 0 { 1.0 } else { -1.0 })
        .collect::<Vec<_>>();
    normalize_query(&mut alternating);

    let mut sinusoidal = (0..count)
        .map(|index| {
            let x = index as f32;
            (x * 0.071).sin() + (x * 0.017).cos() * 0.5
        })
        .collect::<Vec<_>>();
    normalize_query(&mut sinusoidal);

    let stride = (count / 16).max(1);
    let mut sparse = vec![0.0; count];
    for (slot, value) in sparse.iter_mut().step_by(stride).enumerate() {
        *value = if slot % 2 == 0 { 1.0 } else { -1.0 };
    }
    normalize_query(&mut sparse);

    vec![self_probe, alternating, sinusoidal, sparse]
}

fn normalize_query(values: &mut [f32]) {
    let norm = values
        .iter()
        .map(|value| (*value as f64) * (*value as f64))
        .sum::<f64>()
        .sqrt();
    if norm == 0.0 {
        return;
    }
    for value in values {
        *value = (*value as f64 / norm) as f32;
    }
}

fn inner_product(left: &[f32], right: &[f32]) -> f32 {
    left.iter()
        .zip(right)
        .map(|(left, right)| left * right)
        .sum()
}

fn quality_metrics(errors: &[f64]) -> QualityMetrics {
    if errors.is_empty() {
        return QualityMetrics {
            mean_abs_error: 0.0,
            rmse: 0.0,
            max_abs_error: 0.0,
        };
    }
    let mean_abs_error = errors.iter().sum::<f64>() / errors.len() as f64;
    let rmse = (errors.iter().map(|error| error * error).sum::<f64>() / errors.len() as f64).sqrt();
    let max_abs_error = errors.iter().copied().fold(0.0, f64::max);
    QualityMetrics {
        mean_abs_error,
        rmse,
        max_abs_error,
    }
}

fn dataset_smooth_sine(count: usize) -> DatasetSpec {
    DatasetSpec::Synthetic {
        group: "synthetic",
        name: "smooth-sine",
        values: (0..count)
            .map(|index| {
                let x = index as f32;
                (x * 0.03125).sin() * 2.5 + (x * 0.0078125).cos() * 0.75
            })
            .collect(),
        shape: Some(format!("[{count}]")),
        notes: Some("smooth periodic control tensor".to_string()),
    }
}

fn dataset_kv_like(count: usize) -> DatasetSpec {
    DatasetSpec::Synthetic {
        group: "synthetic",
        name: "kv-like",
        values: (0..count)
            .map(|index| {
                let row = (index / 128) as f32;
                let col = (index % 128) as f32;
                let envelope = 1.0 / (1.0 + row * 0.0009);
                let local = (col * 0.113).sin() * 0.9 + (col * 0.017 + row * 0.003).cos() * 0.4;
                let drift = (row * 0.071).sin() * 0.2;
                (local + drift) * envelope
            })
            .collect(),
        shape: Some(format!("[{}, 128]", count / 128)),
        notes: Some("synthetic KV-like local correlation".to_string()),
    }
}

fn dataset_spiky(count: usize) -> DatasetSpec {
    DatasetSpec::Synthetic {
        group: "synthetic",
        name: "spiky",
        values: (0..count)
            .map(|index| {
                let x = index as f32;
                let base = (x * 0.041).sin() * 0.8;
                let spike = if index % 251 == 0 {
                    7.0
                } else if index % 113 == 0 {
                    -5.5
                } else {
                    0.0
                };
                base + spike
            })
            .collect(),
        shape: Some(format!("[{count}]")),
        notes: Some("synthetic outlier stress tensor".to_string()),
    }
}

fn dataset_bit_delta(count: usize) -> DatasetSpec {
    let mut bits = 0x3f00_0001_u32;
    DatasetSpec::Synthetic {
        group: "synthetic",
        name: "bit-delta",
        values: (0..count)
            .map(|_| {
                bits ^= 0x0102_0304;
                f32::from_bits(bits)
            })
            .collect(),
        shape: Some(format!("[{count}]")),
        notes: Some("synthetic adjacent-bit delta control tensor".to_string()),
    }
}

fn read_fixture_dataset(fixture: &FixtureInput) -> Result<Dataset, String> {
    let values = read_f32le_file(&fixture.path)?;
    Ok(Dataset {
        group: fixture.group.clone(),
        name: fixture.name.clone(),
        source: DatasetSource::External,
        values,
        shape: fixture.shape.clone(),
        notes: fixture.notes.clone(),
    })
}

fn read_f32le_file(path: &Path) -> Result<Vec<f32>, String> {
    let byte_len = validate_f32le_file_metadata(path)?;
    let file = fs::File::open(path)
        .map_err(|error| format!("failed to read {}: {error}", path.display()))?;
    let mut reader = BufReader::new(file);
    let mut buffer = [0_u8; 64 * 1024];
    let mut pending = [0_u8; 4];
    let mut pending_len = 0_usize;
    let mut values = Vec::with_capacity(byte_len / 4);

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
    Ok(values)
}

fn validate_f32le_file_metadata(path: &Path) -> Result<usize, String> {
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

fn read_manifest_fixtures(path: &Path) -> Result<Vec<FixtureInput>, String> {
    let text = fs::read_to_string(path)
        .map_err(|error| format!("failed to read manifest {}: {error}", path.display()))?;
    let base_dir = path.parent().unwrap_or_else(|| Path::new("."));
    let mut fixtures = Vec::new();
    let mut current = ManifestFixture::default();
    let mut in_fixture = false;

    for (line_index, raw_line) in text.lines().enumerate() {
        let line_number = line_index + 1;
        let line = raw_line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        if line == "[fixture]" {
            if in_fixture {
                fixtures.push(current.into_fixture_input(base_dir, path, line_number)?);
                current = ManifestFixture::default();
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
        fixtures.push(current.into_fixture_input(base_dir, path, text.lines().count())?);
    }

    Ok(fixtures)
}

fn count_external_fixtures(benchmarked: &[BenchmarkedDataset]) -> usize {
    benchmarked
        .iter()
        .filter(|dataset| dataset.summary.source == DatasetSource::External)
        .count()
}

fn write_text_atomic(path: &Path, text: &str) -> Result<(), String> {
    let temp_path = temp_output_path(path);
    let mut options = fs::OpenOptions::new();
    options.write(true).create_new(true);
    let file = options
        .open(&temp_path)
        .map_err(|error| format!("failed to create {}: {error}", temp_path.display()))?;
    let result = (|| {
        let mut writer = BufWriter::new(file);
        writer
            .write_all(text.as_bytes())
            .map_err(|error| format!("failed to write {}: {error}", temp_path.display()))?;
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

fn temp_output_path(path: &Path) -> PathBuf {
    let mut temp = path.as_os_str().to_owned();
    temp.push(format!(".tmp.{}", std::process::id()));
    PathBuf::from(temp)
}

struct GateResult {
    passed: bool,
    report: String,
}

fn evaluate_gate(benchmarked: &[BenchmarkedDataset], options: &BenchOptions) -> GateResult {
    let external_count = benchmarked
        .iter()
        .filter(|dataset| dataset.summary.source == DatasetSource::External)
        .count();
    let evaluate_external_only = external_count > 0;
    let mut passed = true;
    let mut rows = Vec::new();

    if options.gate_require_external && external_count == 0 {
        passed = false;
        rows.push(
            "| gate | external fixtures required | fail | no external fixtures were benchmarked |"
                .to_string(),
        );
    }

    if options.gate_policy == GatePolicy::ProductionKv {
        if options.max_exact_decode_us.is_some()
            || options.max_exact_container_decode_us.is_some()
            || options.max_exact_decode_ns_per_value.is_none()
            || options.max_exact_container_decode_ns_per_value.is_none()
        {
            passed = false;
            rows.push("| gate | production-kv policy | fail | production KV readiness requires decode ns/value ceilings and must not use fixed decode-us ceilings |".to_string());
        }
    }

    if options.gate_policy == GatePolicy::LatencyBudget
        && options.max_exact_decode_us.is_none()
        && options.max_exact_container_decode_us.is_none()
    {
        passed = false;
        rows.push("| gate | latency-budget policy | fail | latency-budget analysis requires at least one fixed decode-us ceiling |".to_string());
    }

    for dataset in benchmarked {
        if evaluate_external_only && dataset.summary.source != DatasetSource::External {
            continue;
        }
        let Some(qatq_exact) = find_result(&dataset.results, "qatq-exact") else {
            passed = false;
            rows.push(format!(
                "| {} / {} | qatq-exact row | fail | missing benchmark row |",
                dataset.summary.group, dataset.summary.name
            ));
            continue;
        };
        let mut dataset_passed = true;
        let mut reasons = Vec::new();
        let exact_no_compress = is_exact_no_compress(qatq_exact);
        if !qatq_exact.exact_bits {
            dataset_passed = false;
            reasons.push("exact was not bit-identical".to_string());
        }
        if exact_no_compress {
            reasons.push("no-compress bypass selected".to_string());
        } else {
            if let Some(limit) = options.max_exact_ratio {
                if qatq_exact.ratio > limit {
                    dataset_passed = false;
                    reasons.push(format!("ratio {:.4} > {:.4}", qatq_exact.ratio, limit));
                }
            }
            if let Some(limit) = options.max_exact_encode_us {
                if qatq_exact.encode_us > limit {
                    dataset_passed = false;
                    reasons.push(format!(
                        "encode {:.2}us > {:.2}us",
                        qatq_exact.encode_us, limit
                    ));
                }
            }
            if let Some(limit) = options.max_exact_decode_us {
                if qatq_exact.decode_us > limit {
                    dataset_passed = false;
                    reasons.push(format!(
                        "decode {:.2}us > {:.2}us",
                        qatq_exact.decode_us, limit
                    ));
                }
            }
        }
        let exact_decode_ns_per_value =
            decode_ns_per_value(qatq_exact.decode_us, dataset.summary.value_count);
        if !exact_no_compress {
            if let Some(limit) = options.max_exact_decode_ns_per_value {
                if exact_decode_ns_per_value > limit {
                    dataset_passed = false;
                    reasons.push(format!(
                        "decode {:.4}ns/value > {:.4}ns/value",
                        exact_decode_ns_per_value, limit
                    ));
                }
            }
        }
        if options.gate_policy == GatePolicy::CompetitiveCompression && !exact_no_compress {
            match (
                find_result(&dataset.results, "zstd-raw-f32le"),
                find_result(&dataset.results, "lz4-raw-f32le"),
            ) {
                (Some(zstd), Some(lz4)) => {
                    let best_baseline = zstd.ratio.min(lz4.ratio);
                    if qatq_exact.ratio > best_baseline {
                        dataset_passed = false;
                        reasons.push(format!(
                            "competitive ratio {:.4} > best(zstd {:.4}, lz4 {:.4})",
                            qatq_exact.ratio, zstd.ratio, lz4.ratio
                        ));
                    } else {
                        reasons.push(format!(
                            "competitive ratio {:.4} <= best(zstd {:.4}, lz4 {:.4})",
                            qatq_exact.ratio, zstd.ratio, lz4.ratio
                        ));
                    }
                }
                _ => {
                    dataset_passed = false;
                    reasons.push("missing zstd/lz4 baseline rows for competitive gate".to_string());
                }
            }
        }
        if !dataset_passed {
            passed = false;
        }
        rows.push(format!(
            "| {} / {} | qatq-exact | {} | values {}, strategy {}, ratio {:.4}, encode {:.2}us, decode {:.2}us ({:.4}ns/value), exact_bits={}{} |",
            dataset.summary.group,
            dataset.summary.name,
            if dataset_passed { "pass" } else { "fail" },
            dataset.summary.value_count,
            qatq_exact.exact_strategy.unwrap_or(""),
            qatq_exact.ratio,
            qatq_exact.encode_us,
            qatq_exact.decode_us,
            exact_decode_ns_per_value,
            qatq_exact.exact_bits,
            if reasons.is_empty() {
                String::new()
            } else {
                format!("; {}", reasons.join("; "))
            }
        ));

        let Some(container) = find_result(&dataset.results, "qatq-exact-container") else {
            passed = false;
            rows.push(format!(
                "| {} / {} | qatq-exact-container row | fail | missing benchmark row |",
                dataset.summary.group, dataset.summary.name
            ));
            continue;
        };
        let mut container_passed = true;
        let mut container_reasons = Vec::new();
        if !container.exact_bits {
            container_passed = false;
            container_reasons.push("container was not bit-identical".to_string());
        }
        if exact_no_compress {
            container_reasons.push("no-compress bypass selected".to_string());
        } else {
            if let Some(limit) = options.max_exact_container_ratio {
                if container.ratio > limit {
                    container_passed = false;
                    container_reasons.push(format!("ratio {:.4} > {:.4}", container.ratio, limit));
                }
            }
            if let Some(limit) = options.max_exact_container_decode_us {
                if container.decode_us > limit {
                    container_passed = false;
                    container_reasons.push(format!(
                        "decode {:.2}us > {:.2}us",
                        container.decode_us, limit
                    ));
                }
            }
        }
        let container_decode_ns_per_value =
            decode_ns_per_value(container.decode_us, dataset.summary.value_count);
        if !exact_no_compress {
            if let Some(limit) = options.max_exact_container_decode_ns_per_value {
                if container_decode_ns_per_value > limit {
                    container_passed = false;
                    container_reasons.push(format!(
                        "decode {:.4}ns/value > {:.4}ns/value",
                        container_decode_ns_per_value, limit
                    ));
                }
            }
        }
        if !container_passed {
            passed = false;
        }
        rows.push(format!(
            "| {} / {} | qatq-exact-container | {} | values {}, ratio {:.4}, decode {:.2}us ({:.4}ns/value), exact_bits={}{} |",
            dataset.summary.group,
            dataset.summary.name,
            if container_passed { "pass" } else { "fail" },
            dataset.summary.value_count,
            container.ratio,
            container.decode_us,
            container_decode_ns_per_value,
            container.exact_bits,
            if container_reasons.is_empty() {
                String::new()
            } else {
                format!("; {}", container_reasons.join("; "))
            }
        ));
    }

    let mut report = String::new();
    report.push_str("# Benchmark Gate\n\n");
    report.push_str(&format!(
        "- status: `{}`\n",
        if passed { "pass" } else { "fail" }
    ));
    report.push_str(&format!("- policy: `{}`\n", options.gate_policy.label()));
    report.push_str(&format!(
        "- readiness role: `{}`\n",
        options.gate_policy.readiness_role()
    ));
    report.push_str(&format!("- evaluated fixtures: `{}`\n", rows.len()));
    report.push_str(&format!("- external fixtures: `{external_count}`\n"));
    report.push_str(&format!(
        "- scope: `{}`\n",
        if evaluate_external_only {
            "external"
        } else {
            "synthetic"
        }
    ));
    report.push_str(&format!(
        "- max exact ratio: `{}`\n",
        option_f64_label(options.max_exact_ratio)
    ));
    report.push_str(&format!(
        "- max exact encode us: `{}`\n",
        option_f64_label(options.max_exact_encode_us)
    ));
    report.push_str(&format!(
        "- max exact decode us: `{}`\n\n",
        option_f64_label(options.max_exact_decode_us)
    ));
    report.push_str(&format!(
        "- max exact decode ns/value: `{}`\n\n",
        option_f64_label(options.max_exact_decode_ns_per_value)
    ));
    report.push_str(&format!(
        "- max exact container ratio: `{}`\n",
        option_f64_label(options.max_exact_container_ratio)
    ));
    report.push_str(&format!(
        "- max exact container decode us: `{}`\n\n",
        option_f64_label(options.max_exact_container_decode_us)
    ));
    report.push_str(&format!(
        "- max exact container decode ns/value: `{}`\n\n",
        option_f64_label(options.max_exact_container_decode_ns_per_value)
    ));
    report.push_str("| dataset | check | status | details |\n");
    report.push_str("| --- | --- | --- | --- |\n");
    for row in rows {
        report.push_str(&row);
        report.push('\n');
    }
    GateResult { passed, report }
}

fn option_f64_label(value: Option<f64>) -> String {
    value
        .map(|value| format!("{value:.4}"))
        .unwrap_or_else(|| "unset".to_string())
}

fn is_exact_no_compress(result: &BenchResult) -> bool {
    result.codec == "qatq-exact" && result.exact_strategy == Some("raw-bits")
}

fn decode_ns_per_value(decode_us: f64, value_count: usize) -> f64 {
    if value_count == 0 {
        0.0
    } else {
        decode_us * 1000.0 / value_count as f64
    }
}

fn render_benchmark_report(benchmarked: &[BenchmarkedDataset], options: &BenchOptions) -> String {
    let mut report = String::new();
    report.push_str("# QATQ Codec Benchmarks\n\n");
    report.push_str(
        "Generated by `cargo run --release --bin qatq-bench -- --output docs/BENCHMARKS.md`.\n\n",
    );
    report.push_str("These are deterministic microbenchmarks for codec-level comparison. Synthetic datasets are included by default. External raw `f32le` fixtures can be added with `--input name:path.f32le` or fixture manifests.\n\n");
    report.push_str(&format!("- iterations per timing sample: `{ITERATIONS}`\n"));
    report.push_str(&format!("- timing samples: `{TIMING_SAMPLES}`\n"));
    report.push_str("- timing value: `best sample mean`\n");
    report.push_str(&format!(
        "- external fixtures: `{}`\n",
        count_external_fixtures(benchmarked)
    ));
    report.push_str(&format!(
        "- fixture manifests: `{}`\n",
        options.manifests.len()
    ));
    report.push_str(&format!(
        "- synthetic controls: `{}`\n",
        if options.include_synthetic {
            "enabled"
        } else {
            "disabled"
        }
    ));
    report.push_str(&format!(
        "- benchmark mode: `{}`\n",
        if options.exact_only {
            "exact-only"
        } else {
            "all-codecs"
        }
    ));
    report.push_str(&format!(
        "- target: `{}` / `{}`\n\n",
        env::consts::OS,
        env::consts::ARCH
    ));
    report.push_str("| group | dataset | values | codec | exact strategy | encoded bytes | ratio vs raw f32 | encode us | decode us | exact bits | max abs error | RMSE |\n");
    report.push_str(
        "| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |\n",
    );

    for benchmarked_dataset in benchmarked {
        for result in &benchmarked_dataset.results {
            report.push_str(&format!(
                "| {} | {} | {} | {} | {} | {} | {:.4} | {:.2} | {:.2} | {} | {:.6} | {:.6} |\n",
                benchmarked_dataset.summary.group,
                benchmarked_dataset.summary.name,
                benchmarked_dataset.summary.value_count,
                result.codec,
                result.exact_strategy.unwrap_or(""),
                result.encoded_len,
                result.ratio,
                result.encode_us,
                result.decode_us,
                if result.exact_bits { "yes" } else { "no" },
                result.max_abs_error,
                result.rmse
            ));
        }
    }

    report.push_str("\n## Interpretation\n\n");
    report.push_str(
        "- `raw-f32le` is a transport-size and copy-cost control, not a compression codec.\n",
    );
    report.push_str("- `zstd-raw-f32le` and `lz4-raw-f32le` are general-purpose byte-compression baselines over the raw little-endian f32 payload.\n");
    report.push_str("- `fp8-e4m3` is a local finite-value software baseline used for directional comparison until hardware/runtime FP8 paths are added.\n");
    report.push_str("- `lossy-i4` is the original seed baseline.\n");
    report.push_str("- `turboquant-q4` is QATQ's local reference TurboQuant-style q4 comparator: deterministic data-oblivious orthogonal rotation, scalar q4 quantization, and QJL residual signs for inner-product estimation, without the quaternion overlay. It is not an official Google implementation.\n");
    report.push_str("- `phase1-q4` is a lossy training-free quaternion predictor/comparator path with a compact 1-bit residual-sign side channel.\n");
    report.push_str("- `qatq-exact` is the primary QATQ exact path: it adaptively selects an exact candidate, including raw bits, byte-RLE, byte-plane RLE, compact byte-plane packed RLE, byte-plane zstd entropy coding, reversible quaternion-chain zstd, byte-plane blocks, delta-XOR byte-plane RLE, sparsity-gated native f16/bf16 adjacent-XOR byte-plane zstd, and the Phase 1 predictor residual path. Callers encoding native f16/bf16 tensors may additionally provide a shape-derived stride hint to evaluate exact strided-XOR byte-plane zstd.\n");
    report.push_str("- `qatq-exact-exhaustive` runs the deeper exact strategy search and is included to measure the latency/size tradeoff.\n");
    report.push_str("- `qatq-exact-container` wraps exact QATQ exact payloads in the sequential `QATC` large-tensor file container.\n");
    report.push_str("- Lossless QATQ claims are scoped to `qatq-exact` and `qatq-exact-container`; Phase 1 and TurboQuant-style rows are lossy comparator context.\n");
    report.push_str("- Runtime KV-cache results should be added as external fixtures and kept separate from synthetic rows in paper tables.\n");
    report.push_str("- External fixture values are loaded and benchmarked one dataset at a time; reports keep only metadata and result rows so multiple large captures do not remain resident together.\n");
    report
}

fn render_quality_summary(quality: &[QualityDataset]) -> String {
    let mut out = String::new();
    out.push_str("# QATQ Quality Experiments\n\n");
    out.push_str("Generated by `qatq-bench --quality-output`. These paper-facing codec probes compare the base `turboquant-q4` QJL inner-product estimator with the quaternion-overlay `phase1-q4` decoded inner product on deterministic finite query probes.\n\n");
    out.push_str("This is not a model-quality or perplexity result. It is a deterministic codec-level proxy for query/dot-product preservation over the selected fixture corpus.\n\n");
    out.push_str("## Method\n\n");
    out.push_str("- Each dataset is evaluated with four deterministic query probes: normalized self, alternating signs, sinusoidal, and sparse signs.\n");
    out.push_str("- Non-finite source values are masked to zero for this quality-only probe so NaN/Inf exactness stress fixtures do not poison finite inner-product metrics.\n");
    out.push_str("- `turboquant-q4` is scored through `estimate_turboquant_q4_inner_product`, which uses the stored QJL residual signs.\n");
    out.push_str("- `phase1-q4` is scored by decoding the quaternion-overlay payload and taking the decoded inner product.\n\n");

    out.push_str("## Inner-Product Error Summary\n\n");
    out.push_str("| group | dataset | values | non-finite masked | probes | turboquant ratio | phase1 ratio | ratio delta | turboquant QJL MAE | phase1 decoded MAE | MAE delta | turboquant QJL RMSE | phase1 decoded RMSE | RMSE delta | winner |\n");
    out.push_str("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |\n");
    for row in quality {
        let mae_delta = row.phase1_decoded.mean_abs_error - row.turboquant_qjl.mean_abs_error;
        let rmse_delta = row.phase1_decoded.rmse - row.turboquant_qjl.rmse;
        let winner = if row.phase1_decoded.mean_abs_error < row.turboquant_qjl.mean_abs_error {
            "phase1-q4"
        } else if row.turboquant_qjl.mean_abs_error < row.phase1_decoded.mean_abs_error {
            "turboquant-q4"
        } else {
            "tie"
        };
        out.push_str(&format!(
            "| {} | {} | {} | {} | {} | {:.4} | {:.4} | {:+.4} | {:.6} | {:.6} | {:+.6} | {:.6} | {:.6} | {:+.6} | {} |\n",
            row.group,
            row.name,
            row.value_count,
            row.non_finite_masked,
            row.probe_count,
            row.turboquant_ratio,
            row.phase1_ratio,
            row.phase1_ratio - row.turboquant_ratio,
            row.turboquant_qjl.mean_abs_error,
            row.phase1_decoded.mean_abs_error,
            mae_delta,
            row.turboquant_qjl.rmse,
            row.phase1_decoded.rmse,
            rmse_delta,
            winner
        ));
    }

    out.push_str("\n## Max Error Guardrail\n\n");
    out.push_str("| group | dataset | turboquant QJL max abs error | phase1 decoded max abs error | max-error delta |\n");
    out.push_str("| --- | --- | ---: | ---: | ---: |\n");
    for row in quality {
        out.push_str(&format!(
            "| {} | {} | {:.6} | {:.6} | {:+.6} |\n",
            row.group,
            row.name,
            row.turboquant_qjl.max_abs_error,
            row.phase1_decoded.max_abs_error,
            row.phase1_decoded.max_abs_error - row.turboquant_qjl.max_abs_error
        ));
    }

    out.push_str("\n## Use In Paper Drafts\n\n");
    out.push_str("- Use this table to discuss codec-level inner-product preservation, not downstream task quality.\n");
    out.push_str("- Positive deltas mean `phase1-q4` has larger error than the base `turboquant-q4` QJL estimator for this proxy; negative deltas mean the quaternion overlay is better for this proxy.\n");
    out.push_str(
        "- Pair this with real model/task evaluation before making quality-superiority claims.\n",
    );
    out
}

fn render_task_quality_summary(task_quality: &[TaskQualityDataset]) -> String {
    let mut out = String::new();
    out.push_str("# QATQ Task Quality Experiments\n\n");
    out.push_str("Generated by `qatq-bench --task-quality-output`. This report runs a deterministic offline retrieval task over the selected fixture corpus: raw f32 values are grouped into 16-value records, several records are used as queries, and each codec is evaluated by whether top-1 cosine retrieval matches the original f32 corpus.\n\n");
    out.push_str("This is an end-to-end task proxy, not a language-model perplexity or downstream benchmark. It is included to verify that QATQ exact transport preserves task decisions and to keep lossy reference paths visibly separate from QATQ's exact product surface.\n\n");

    out.push_str("## Method\n\n");
    out.push_str("- Non-finite source values are masked to zero for this task proxy so exactness stress fixtures can be ranked with cosine similarity.\n");
    out.push_str("- Query records are selected deterministically from the start, quartiles, midpoint, and end of each fixture.\n");
    out.push_str("- `qatq-exact` is expected to preserve top-1 decisions exactly because it reconstructs the original f32 bits for finite values.\n");
    out.push_str("- `turboquant-q4` and `phase1-q4` are lossy reference paths and are reported only as quality/task comparators.\n\n");

    out.push_str("## Retrieval Top-1 Agreement\n\n");
    out.push_str("| group | dataset | values | non-finite masked | record dim | records | queries | codec | ratio | top1 agreement | mean score delta | max score delta |\n");
    out.push_str(
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |\n",
    );
    for dataset in task_quality {
        for row in &dataset.rows {
            let agreement = if row.exact_queries == 0 {
                0.0
            } else {
                row.top1_matches as f64 / row.exact_queries as f64
            };
            out.push_str(&format!(
                "| {} | {} | {} | {} | {} | {} | {} | {} | {:.4} | {:.2}% ({}/{}) | {:.6} | {:.6} |\n",
                dataset.group,
                dataset.name,
                dataset.value_count,
                dataset.non_finite_masked,
                dataset.record_dim,
                dataset.record_count,
                dataset.query_count,
                row.codec,
                row.ratio,
                agreement * 100.0,
                row.top1_matches,
                row.exact_queries,
                row.mean_score_delta,
                row.max_score_delta
            ));
        }
    }

    out.push_str("\n## Use In Paper Drafts\n\n");
    out.push_str("- Use QATQ exact rows as evidence that exact QATQ transport preserves this retrieval task on the public fixture corpus.\n");
    out.push_str(
        "- Do not use lossy `phase1-q4` or `turboquant-q4` rows as lossless QATQ claims.\n",
    );
    out.push_str("- Pair this with real model/task evaluation before making model-quality or perplexity claims.\n");
    out
}

fn render_paper_summary(benchmarked: &[BenchmarkedDataset]) -> String {
    let mut out = String::new();
    out.push_str("# Paper Tables\n\n");
    out.push_str("Generated by `qatq-bench --paper-output`. These tables are intended as draft inputs for the refreshed paper and accompanying white paper.\n\n");
    out.push_str("## Dataset Manifest\n\n");
    out.push_str("| group | dataset | source | values | shape | notes |\n");
    out.push_str("| --- | --- | --- | ---: | --- | --- |\n");
    for dataset in benchmarked {
        let source = match dataset.summary.source {
            DatasetSource::Synthetic => "synthetic",
            DatasetSource::External => "external",
        };
        out.push_str(&format!(
            "| {} | {} | {} | {} | {} | {} |\n",
            dataset.summary.group,
            dataset.summary.name,
            source,
            dataset.summary.value_count,
            dataset.summary.shape.as_deref().unwrap_or(""),
            dataset.summary.notes.as_deref().unwrap_or("")
        ));
    }

    out.push_str("\n## Base TurboQuant Reference Versus Quaternion Overlay\n\n");
    out.push_str("| group | dataset | lossy-i4 ratio | turboquant-q4 ratio | phase1-q4 ratio | phase1 vs turbo ratio delta | lossy-i4 RMSE | turboquant-q4 RMSE | phase1-q4 RMSE | phase1 vs turbo RMSE delta | turboquant decode us | phase1 decode us |\n");
    out.push_str(
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n",
    );
    for dataset in benchmarked {
        if let (Some(lossy), Some(turboquant), Some(phase1)) = (
            find_result(&dataset.results, "lossy-i4"),
            find_result(&dataset.results, "turboquant-q4"),
            find_result(&dataset.results, "phase1-q4"),
        ) {
            out.push_str(&format!(
                "| {} | {} | {:.4} | {:.4} | {:.4} | {:+.4} | {:.6} | {:.6} | {:.6} | {:+.6} | {:.2} | {:.2} |\n",
                dataset.summary.group,
                dataset.summary.name,
                lossy.ratio,
                turboquant.ratio,
                phase1.ratio,
                phase1.ratio - turboquant.ratio,
                lossy.rmse,
                turboquant.rmse,
                phase1.rmse,
                phase1.rmse - turboquant.rmse,
                turboquant.decode_us,
                phase1.decode_us
            ));
        }
    }

    out.push_str("\n## Lossless Envelope Comparison\n\n");
    out.push_str("| group | dataset | exact strategy | exact baseline | exact baseline ratio | qatq-exact ratio | container ratio | ratio delta | container overhead bytes | QATQ exact RMSE | exact decode us | container decode us |\n");
    out.push_str(
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n",
    );
    for dataset in benchmarked {
        if let (Some(qatq_exact), Some(container)) = (
            find_result(&dataset.results, "qatq-exact"),
            find_result(&dataset.results, "qatq-exact-container"),
        ) {
            let exact = find_result(&dataset.results, "lossless-f32");
            let (exact_label, exact_ratio) = exact
                .map(|result| ("lossless-f32", result.ratio))
                .unwrap_or(("raw-f32", 1.0));
            out.push_str(&format!(
                "| {} | {} | {} | {} | {:.4} | {:.4} | {:.4} | {:+.4} | {} | {:.6} | {:.2} | {:.2} |\n",
                dataset.summary.group,
                dataset.summary.name,
                qatq_exact.exact_strategy.unwrap_or(""),
                exact_label,
                exact_ratio,
                qatq_exact.ratio,
                container.ratio,
                qatq_exact.ratio - exact_ratio,
                container.encoded_len.saturating_sub(qatq_exact.encoded_len),
                qatq_exact.rmse,
                qatq_exact.decode_us,
                container.decode_us
            ));
        }
    }

    out.push_str("\n## General-Purpose Byte Compression Baselines\n\n");
    out.push_str("| group | dataset | raw f32 ratio | zstd raw ratio | lz4 raw ratio | zstd exact | lz4 exact | zstd encode us | zstd decode us | lz4 encode us | lz4 decode us |\n");
    out.push_str("| --- | --- | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: |\n");
    for dataset in benchmarked {
        if let (Some(raw), Some(zstd), Some(lz4)) = (
            find_result(&dataset.results, "raw-f32le"),
            find_result(&dataset.results, "zstd-raw-f32le"),
            find_result(&dataset.results, "lz4-raw-f32le"),
        ) {
            out.push_str(&format!(
                "| {} | {} | {:.4} | {:.4} | {:.4} | {} | {} | {:.2} | {:.2} | {:.2} | {:.2} |\n",
                dataset.summary.group,
                dataset.summary.name,
                raw.ratio,
                zstd.ratio,
                lz4.ratio,
                if zstd.exact_bits { "yes" } else { "no" },
                if lz4.exact_bits { "yes" } else { "no" },
                zstd.encode_us,
                zstd.decode_us,
                lz4.encode_us,
                lz4.decode_us
            ));
        }
    }

    out.push_str("\n## Codec Leaderboard By Dataset\n\n");
    out.push_str("| group | dataset | smallest lossy codec | best RMSE lossy codec | phase1 RMSE rank note |\n");
    out.push_str("| --- | --- | --- | --- | --- |\n");
    for dataset in benchmarked {
        let lossy_results: Vec<&BenchResult> = dataset
            .results
            .iter()
            .filter(|result| {
                result.codec != "raw-f32le"
                    && result.codec != "lossless-f32"
                    && result.codec != "zstd-raw-f32le"
                    && result.codec != "lz4-raw-f32le"
                    && result.codec != "qatq-exact"
                    && result.codec != "qatq-exact-exhaustive"
                    && result.codec != "qatq-exact-container"
            })
            .collect();
        let smallest = lossy_results
            .iter()
            .min_by(|left, right| left.ratio.total_cmp(&right.ratio));
        let best_rmse = lossy_results
            .iter()
            .min_by(|left, right| left.rmse.total_cmp(&right.rmse));
        let note = match (
            find_result(&dataset.results, "turboquant-q4"),
            find_result(&dataset.results, "phase1-q4"),
        ) {
            (Some(turboquant), Some(phase1)) if phase1.rmse < turboquant.rmse => {
                "phase1 improves RMSE vs turboquant-q4"
            }
            (Some(_), Some(_)) => "phase1 does not improve RMSE vs turboquant-q4",
            _ => "lossy baselines not measured",
        };
        out.push_str(&format!(
            "| {} | {} | {} | {} | {} |\n",
            dataset.summary.group,
            dataset.summary.name,
            smallest
                .map(|result| result.codec)
                .unwrap_or("not measured"),
            best_rmse
                .map(|result| result.codec)
                .unwrap_or("not measured"),
            note
        ));
    }

    out.push_str("\n## Use In Paper Drafts\n\n");
    out.push_str("- Treat synthetic rows as method/debug evidence only.\n");
    out.push_str("- Use external runtime/KV-cache fixture groups for claims about runtime migration or model-state compression.\n");
    out.push_str("- QATQ exact rows are the current evidence base for lossless QATQ claims; Phase 1 lossy rows remain baseline/error-structure context.\n");
    out
}

fn find_result<'a>(results: &'a [BenchResult], codec: &str) -> Option<&'a BenchResult> {
    results.iter().find(|result| result.codec == codec)
}

fn parse_manifest_value(value: &str) -> String {
    value
        .strip_prefix('"')
        .and_then(|stripped| stripped.strip_suffix('"'))
        .unwrap_or(value)
        .trim()
        .to_string()
}

#[derive(Default)]
struct ManifestFixture {
    group: Option<String>,
    name: Option<String>,
    path: Option<PathBuf>,
    shape: Option<String>,
    notes: Option<String>,
}

impl ManifestFixture {
    fn set(
        &mut self,
        key: &str,
        value: String,
        path: &Path,
        line_number: usize,
    ) -> Result<(), String> {
        match key {
            "group" => self.group = Some(value),
            "name" => self.name = Some(value),
            "path" => self.path = Some(PathBuf::from(value)),
            "shape" => self.shape = Some(value),
            "notes" => self.notes = Some(value),
            other => {
                return Err(format!(
                    "{}:{line_number}: unsupported fixture key {other}",
                    path.display()
                ));
            }
        }
        Ok(())
    }

    fn into_fixture_input(
        self,
        base_dir: &Path,
        manifest_path: &Path,
        line_number: usize,
    ) -> Result<FixtureInput, String> {
        let group = self.group.unwrap_or_else(|| "fixture".to_string());
        let name = self.name.ok_or_else(|| {
            format!(
                "{}:{line_number}: fixture is missing required name",
                manifest_path.display()
            )
        })?;
        let path = self.path.ok_or_else(|| {
            format!(
                "{}:{line_number}: fixture is missing required path",
                manifest_path.display()
            )
        })?;
        let path = if path.is_absolute() {
            path
        } else {
            base_dir.join(path)
        };
        Ok(FixtureInput {
            group,
            name,
            path,
            shape: self.shape,
            notes: self.notes,
        })
    }
}

fn encode_raw_f32le(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 4);
    for value in values {
        out.extend_from_slice(&value.to_le_bytes());
    }
    out
}

fn decode_raw_f32le(bytes: &[u8]) -> Result<Vec<f32>, String> {
    if bytes.len() % 4 != 0 {
        return Err("raw f32le byte length is not divisible by 4".to_string());
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes(chunk.try_into().expect("chunk size checked")))
        .collect())
}

fn encode_zstd_raw_f32le(values: &[f32]) -> Result<Vec<u8>, String> {
    zstd::stream::encode_all(encode_raw_f32le(values).as_slice(), 3)
        .map_err(|error| format!("zstd encode failed: {error}"))
}

fn decode_zstd_raw_f32le(bytes: &[u8]) -> Result<Vec<f32>, String> {
    let raw =
        zstd::stream::decode_all(bytes).map_err(|error| format!("zstd decode failed: {error}"))?;
    decode_raw_f32le(&raw)
}

fn encode_lz4_raw_f32le(values: &[f32]) -> Vec<u8> {
    lz4_flex::compress_prepend_size(&encode_raw_f32le(values))
}

fn decode_lz4_raw_f32le(bytes: &[u8]) -> Result<Vec<f32>, String> {
    let raw = lz4_flex::decompress_size_prepended(bytes)
        .map_err(|error| format!("lz4 decode failed: {error}"))?;
    decode_raw_f32le(&raw)
}

fn encode_fp8_e4m3(values: &[f32]) -> Vec<u8> {
    values.iter().copied().map(encode_fp8_e4m3_value).collect()
}

fn decode_fp8_e4m3(bytes: &[u8]) -> Vec<f32> {
    bytes.iter().copied().map(decode_fp8_e4m3_value).collect()
}

fn encode_fp8_e4m3_value(value: f32) -> u8 {
    if value == 0.0 || !value.is_finite() {
        return 0;
    }
    let sign = if value.is_sign_negative() { 0x80 } else { 0x00 };
    let abs = value.abs().clamp(2.0_f32.powi(-6), 240.0);
    let exponent = abs.log2().floor() as i32;
    let exponent = exponent.clamp(-6, 7);
    let base = 2.0_f32.powi(exponent);
    let mantissa = ((abs / base - 1.0) * 8.0).round().clamp(0.0, 7.0) as u8;
    let biased = ((exponent + 7) as u8) & 0x0f;
    sign | (biased << 3) | mantissa
}

fn decode_fp8_e4m3_value(byte: u8) -> f32 {
    if byte == 0 {
        return 0.0;
    }
    let sign = if byte & 0x80 == 0 { 1.0 } else { -1.0 };
    let exponent = (((byte >> 3) & 0x0f) as i32) - 7;
    let mantissa = (byte & 0x07) as f32 / 8.0;
    sign * (1.0 + mantissa) * 2.0_f32.powi(exponent)
}

fn error_metrics(before: &[f32], after: &[f32]) -> (f32, f32) {
    let mut max_abs = 0.0_f32;
    let mut sum_squared = 0.0_f64;
    for (before, after) in before.iter().zip(after.iter()) {
        let error = before - after;
        max_abs = max_abs.max(error.abs());
        sum_squared += (error as f64) * (error as f64);
    }
    let rmse = if before.is_empty() {
        0.0
    } else {
        (sum_squared / before.len() as f64).sqrt() as f32
    };
    (max_abs, rmse)
}

fn exact_f32_bits(before: &[f32], after: &[f32]) -> bool {
    before.len() == after.len()
        && before
            .iter()
            .zip(after.iter())
            .all(|(before, after)| before.to_bits() == after.to_bits())
}
