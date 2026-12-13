//! Profile a bounded block using only existing native lossless wire formats.
use super::*;
use serde::Serialize;
use std::time::Instant;

#[derive(Default, Clone, Copy, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Goal {
    #[default]
    Balanced,
    Size,
    Speed,
}
#[derive(Default, Serialize)]
pub struct Constraints {
    pub goal: Goal,
    pub max_encoded_bytes: Option<usize>,
    pub random_access_granularity: Option<usize>,
    pub max_work_bytes: Option<usize>,
    /// Reject a profile whose observed process high-water mark exceeds this.
    /// This admission check does not impose an OS memory limit.
    pub max_peak_rss_bytes: Option<u64>,
    pub min_encode_mib_s: Option<u32>,
    pub min_decode_mib_s: Option<u32>,
    pub max_verify_us: Option<u32>,
    pub max_decode_overhead_percent: Option<u32>,
}

#[derive(Clone, Copy, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Codec {
    Plain,
    Subblocks,
    Indexed,
    Dense,
    Fine,
}
impl Codec {
    fn encode(self, raw: &[u8], ty: TensorDType) -> Result<(Vec<u8>, Option<String>), String> {
        let (data, root) = match self {
            Self::Plain => return Ok((native::encode_block(raw, ty)?, None)),
            Self::Subblocks => native::encode_subblocks(raw, ty)?,
            Self::Indexed => native::encode_indexed_subblocks(raw, ty)?,
            Self::Dense => native::encode_dense_indexed_subblocks(raw, ty)?,
            Self::Fine => native::fine(raw, ty)?,
        };
        Ok((data, Some(root)))
    }
}
#[derive(Serialize)]
pub struct Measurement {
    pub codec: Codec,
    pub encoded_bytes: usize,
    pub granularity: usize,
    pub work_bytes: usize,
    pub encode_ns: u64,
    pub decode_ns: u64,
    pub verify_ns: u64,
    pub rejected: Vec<&'static str>,
}
#[derive(Serialize)]
pub struct Report {
    pub chosen: Codec,
    pub sha256: String,
    pub directory_root: Option<String>,
    pub candidates: Vec<Measurement>,
    pub peak_rss_bytes: Option<u64>,
}
fn median(mut t: [u64; 5]) -> u64 {
    t.sort_unstable();
    t[2].max(1)
}
fn elapsed(start: Instant) -> u64 {
    start.elapsed().as_nanos() as u64
}
fn exact(data: &[u8], ty: TensorDType, raw: &[u8]) -> Result<(), String> {
    let (kind, decoded) = native::decode_block(data)?;
    if kind == ty && decoded == raw {
        Ok(())
    } else {
        Err("candidate failed round trip".into())
    }
}
type Profile = (Measurement, Vec<u8>, Option<String>);
fn measure(codec: Codec, raw: &[u8], ty: TensorDType) -> Result<Profile, String> {
    let mut enc = [0; 5];
    let mut dec = [0; 5];
    let mut verify = [0; 5];
    let (reference, root) = codec.encode(raw, ty)?;
    exact(&reference, ty, raw)?;
    let pin = digest(&reference);
    for i in 0..5 {
        let start = Instant::now();
        let (data, _) = codec.encode(raw, ty)?;
        enc[i] = elapsed(start);
        let start = Instant::now();
        let (kind, decoded) = native::decode_block(&data)?;
        dec[i] = elapsed(start);
        let start = Instant::now();
        let hash = digest(&data);
        verify[i] = elapsed(start);
        if kind != ty || decoded != raw || hash != pin {
            return Err("candidate failed exactness or determinism".into());
        }
    }
    let (granularity, directory) = if matches!(codec, Codec::Plain) {
        (raw.len(), 0)
    } else {
        native::dimensions(&reference)?
    };
    // Serial decode buffer model. Include resident input, output, parsed
    // directory and two record-sized buffers. Excludes allocator and Zstd state.
    Ok((
        Measurement {
            codec,
            encoded_bytes: reference.len(),
            granularity,
            work_bytes: reference.len() + raw.len() + directory + 2 * granularity,
            encode_ns: median(enc),
            decode_ns: median(dec),
            verify_ns: median(verify),
            rejected: vec![],
        },
        reference,
        root,
    ))
}
fn too_slow(rate: Option<u32>, n: usize, time: u64) -> bool {
    rate.is_some_and(|m| u128::from(m) * 1048576 * u128::from(time) > n as u128 * 1_000_000_000)
}
#[cfg(any(target_os = "macos", target_os = "linux"))]
fn peak_rss() -> Option<u64> {
    // SAFETY: getrusage writes one platform rusage to a unique, aligned
    // output pointer. Read only the initialized field after success.
    let mut usage = std::mem::MaybeUninit::<libc::rusage>::uninit();
    let peak = unsafe {
        if libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr()) != 0 {
            return None;
        }
        (*usage.as_ptr()).ru_maxrss
    };
    let bytes = u64::try_from(peak)
        .ok()?
        .checked_mul(if cfg!(target_os = "linux") { 1024 } else { 1 })?;
    (bytes != 0).then_some(bytes)
}
#[cfg(not(any(target_os = "macos", target_os = "linux")))]
fn peak_rss() -> Option<u64> {
    None
}

fn check_peak(c: &Constraints) -> Result<Option<u64>, String> {
    let observed = peak_rss();
    if let Some(limit) = c.max_peak_rss_bytes {
        let actual = observed.ok_or("peak RSS unavailable on this platform")?;
        if actual > limit {
            return Err(format!("max_peak_rss_bytes exceeded ({actual} > {limit})"));
        }
    }
    Ok(observed)
}
/// Profile on this CPU. A short run cannot guarantee future throughput.
/// Returns diagnostics for every candidate if the request is infeasible.
pub fn choose(raw: &[u8], ty: TensorDType, c: &Constraints) -> Result<(Vec<u8>, Report), String> {
    check_peak(c)?;
    let mut rows = Vec::new();
    let mut artifacts = Vec::new();
    for codec in [
        Codec::Plain,
        Codec::Subblocks,
        Codec::Indexed,
        Codec::Dense,
        Codec::Fine,
    ] {
        if matches!(codec, Codec::Plain)
            && c.random_access_granularity.is_some()
            && c.max_decode_overhead_percent.is_none()
        {
            continue;
        }
        if matches!(codec, Codec::Fine) && raw.len() <= 16384 {
            continue;
        }
        let (mut r, bytes, root) = measure(codec, raw, ty)?;
        check_peak(c)?;

        for (bad, name) in [
            (
                c.max_encoded_bytes.is_some_and(|n| r.encoded_bytes > n),
                "max_encoded_bytes",
            ),
            (
                c.random_access_granularity
                    .is_some_and(|n| matches!(codec, Codec::Plain) || r.granularity > n),
                "random_access_granularity",
            ),
            (
                c.max_work_bytes.is_some_and(|n| r.work_bytes > n),
                "max_work_bytes",
            ),
            (
                too_slow(c.min_encode_mib_s, raw.len(), r.encode_ns),
                "min_encode_mib_s",
            ),
            (
                too_slow(c.min_decode_mib_s, raw.len(), r.decode_ns),
                "min_decode_mib_s",
            ),
            (
                c.max_verify_us
                    .is_some_and(|us| r.verify_ns > u64::from(us) * 1000),
                "max_verify_us",
            ),
        ] {
            if bad {
                r.rejected.push(name)
            }
        }
        artifacts.push(r.rejected.is_empty().then_some((bytes, root)));
        rows.push(r);
    }
    let fastest = rows
        .iter()
        .map(|r| r.decode_ns)
        .min()
        .ok_or("no profiles")?;
    if let Some(p) = c.max_decode_overhead_percent {
        for r in &mut rows {
            if u128::from(r.decode_ns) * 100 > u128::from(fastest) * (100 + u128::from(p)) {
                r.rejected.push("max_decode_overhead_percent")
            }
        }
    }
    let eligible = || rows.iter().filter(|r| r.rejected.is_empty());
    let Some(fastest) = eligible().map(|r| r.decode_ns).min() else {
        return Err(format!("no feasible codec {}", serde_json::json!(rows)));
    };
    let smallest = eligible().map(|r| r.encoded_bytes).min().unwrap_or(1);
    let quickest = eligible().map(|r| r.encode_ns).min().unwrap_or(1);
    let score = |r: &Measurement| match c.goal {
        Goal::Size => r.encoded_bytes as u128,
        Goal::Speed => u128::from(r.decode_ns),
        Goal::Balanced => {
            10000 * r.encoded_bytes as u128 / smallest as u128
                + 10000 * u128::from(r.encode_ns) / u128::from(quickest)
                + 10000 * u128::from(r.decode_ns) / u128::from(fastest)
        }
    };
    let (i, r) = rows
        .iter()
        .enumerate()
        .filter(|(_, r)| r.rejected.is_empty())
        .min_by_key(|(_, r)| score(r))
        .ok_or("no candidate")?;
    let chosen = r.codec;
    let (data, directory_root) = artifacts.swap_remove(i).ok_or("chosen artifact rejected")?;
    let sha256 = digest(&data);
    Ok((
        data,
        Report {
            chosen,
            sha256,
            directory_root,
            candidates: rows,
            peak_rss_bytes: check_peak(c)?,
        },
    ))
}
pub(super) fn run(args: &[&str]) -> Result<(), String> {
    let [kind, input, out, flags @ ..] = args else {
        return Err(HELP.into());
    };
    match Path::new(out).symlink_metadata() {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => (),
        _ => return Err("output already exists or inaccessible".into()),
    }
    let mut c = Constraints::default();
    let mut seen = std::collections::HashSet::new();
    for pair in flags.chunks(2) {
        let [k, v] = pair else {
            return Err(HELP.into());
        };
        if !seen.insert(k) {
            return Err("duplicate constraint".into());
        }
        match *k {
            "--optimise" => {
                c.goal = match *v {
                    "size" => Goal::Size,
                    "speed" => Goal::Speed,
                    "balanced" => Goal::Balanced,
                    _ => return Err(HELP.into()),
                }
            }
            "--max-encoded-bytes" => c.max_encoded_bytes = Some(v.parse().map_err(|_| HELP)?),
            "--random-access-granularity" => {
                c.random_access_granularity = Some(v.parse().map_err(|_| HELP)?)
            }
            "--max-peak-rss-bytes" => c.max_peak_rss_bytes = Some(v.parse().map_err(|_| HELP)?),
            "--max-work-bytes" => c.max_work_bytes = Some(v.parse().map_err(|_| HELP)?),
            "--min-encode-mib-s" => c.min_encode_mib_s = Some(v.parse().map_err(|_| HELP)?),
            "--min-decode-mib-s" => c.min_decode_mib_s = Some(v.parse().map_err(|_| HELP)?),
            "--max-verify-us" => c.max_verify_us = Some(v.parse().map_err(|_| HELP)?),
            "--max-decode-overhead" => {
                c.max_decode_overhead_percent = Some(
                    v.strip_suffix('%')
                        .ok_or("expected percentage such as 5%")?
                        .parse()
                        .map_err(|_| HELP)?,
                )
            }
            _ => return Err(format!("unknown constraint {k}")),
        }
    }
    check_peak(&c)?;
    let (data, report) = choose(
        &read_bounded(Path::new(input), super::super::MAX_BLOCK)?,
        kind16(kind)?,
        &c,
    )?;
    let json = serde_json::to_string(&report).map_err(|e| e.to_string())?;
    check_peak(&c)?;
    publish(out, &data)?;
    println!("{json}");
    Ok(())
}
