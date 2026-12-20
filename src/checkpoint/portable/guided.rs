//! Task-oriented CLI over existing, independently readable checkpoint formats.
use super::*;
use crate::checkpoint::{archive, open_regular};
use serde_json::{Value, json};
use std::{collections::BTreeMap, fs, io::Read};

type Fallible<T> = Result<T, String>;
struct Request<'a> {
    cmd: &'a str,
    input: &'a str,
    output: Option<&'a str>,
    opts: BTreeMap<&'a str, &'a str>,
}
impl<'a> Request<'a> {
    fn parse(args: &'a [String]) -> Fallible<Self> {
        let (cmd, tail) = args.split_first().ok_or("missing command")?;
        let cmd = cmd.as_str();
        let write = matches!(cmd, "save" | "restore");
        let mut opts = BTreeMap::new();
        let mut files = Vec::new();
        let mut iter = tail.iter().map(String::as_str);
        while let Some(arg) = iter.next() {
            let value = match arg {
                "--" => {
                    files.extend(iter);
                    break;
                }
                "--json" | "--explain" | "--progress" => "",
                "--dry-run" if write => "",
                "--layout" | "--profile" | "--compat" if matches!(cmd, "save" | "recommend") => {
                    value_for(&mut iter, arg)?
                }
                "--pin" if matches!(cmd, "inspect" | "verify" | "restore") => {
                    value_for(&mut iter, arg)?
                }
                "--backup" if cmd == "save" => value_for(&mut iter, arg)?,
                "--dictionary" if matches!(cmd, "restore" | "verify" | "inspect") => {
                    value_for(&mut iter, arg)?
                }
                "--member" if cmd == "restore" => value_for(&mut iter, arg)?,
                _ if arg.starts_with('-') => return Err(format!("unknown option {arg} for {cmd}")),
                _ => {
                    files.push(arg);
                    continue;
                }
            };
            if opts.insert(arg, value).is_some() {
                return Err(format!("duplicate option {arg}"));
            }
        }
        if files.len() != 1 + usize::from(write) {
            return Err(if write {
                "expected INPUT OUTPUT"
            } else {
                "expected one input file"
            }
            .into());
        }
        let output = files.get(1).copied();
        if let Some(path) = output {
            new_path(path)?;
        }
        Ok(Self {
            cmd,
            input: files[0],
            output,
            opts,
        })
    }
    fn flag(&self, key: &str) -> bool {
        self.opts.contains_key(key)
    }
    fn note(&self, msg: &str) {
        if self.flag("--progress") {
            eprintln!("{msg}")
        }
    }
    fn execute(&self, recovery: &mut Option<(String, String)>) -> Fallible<Value> {
        if matches!(self.cmd, "save" | "recommend") {
            return self.save(recovery);
        }
        let path = Path::new(self.input);
        let mut f = open_regular(path).map_err(|e| format!("{}: {e}", self.input))?;
        let length = f.metadata().map_err(|e| e.to_string())?.len();
        let mut magic = [0; 8];
        f.read_exact(&mut magic)
            .map_err(|_| "truncated file header")?;
        let (kind, scope) =
            match &magic {
                b"QATQPB01" => ("PB01", "file"),
                b"QATQCL01" => ("CL01", "index"),
                b"QATQQD01" => ("QD01", "index"),
                b"QATQLP01" => ("LP01", "index"),
                b"QATQPG01" => ("PG01", "header"),
                b"QATQARC1" => ("ARC1", "index"),
                b"QATQNT16" | b"QATQNS16" | b"QATQNI16" | b"QATQND16" => ("native", "file"),
                b"QATQXD01" => return Err(
                    "delta requires a base. Use qatq checkpoint portable collective apply --help"
                        .into(),
                ),
                _ if &magic[..4] == b"QATC" || (&magic[..4] == b"QATQ" && magic[4] < 32) => {
                    ("tensor", "none")
                }
                _ => {
                    return Err(
                        "unrecognized file. For a JSON manifest use qatq checkpoint restore --help"
                            .into(),
                    );
                }
            };
        let mut report =
            json!({"format":kind,"file_bytes":length,"pin_scope":scope,"verified":false});
        if self.cmd == "inspect" && !self.flag("--pin") {
            if self.flag("--dictionary") {
                return Err("supply --pin with --dictionary".into());
            }
            report["next"] = json!(if kind == "tensor" {
                "Use qatq decompress INPUT OUTPUT"
            } else {
                "Unverified header. Supply --pin from trusted metadata to check payloads"
            });
            return Ok(report);
        }
        if kind == "tensor" {
            return Err("use qatq decompress INPUT OUTPUT for tensors".into());
        }
        let pin = self
            .opts
            .get("--pin")
            .filter(|p| is_digest(p))
            .ok_or("supply --pin with the trusted 64 lowercase hex SHA-256 from save")?;
        let member = self.opts.get("--member").copied();
        if member.is_some() && !matches!(kind, "ARC1" | "CL01") {
            return Err("--member only applies to archives and collections".into());
        }
        let out = self.output.filter(|_| !self.flag("--dry-run"));
        self.note("Verifying checkpoint bytes");
        if kind != "QD01" && self.flag("--dictionary") {
            return Err("dictionary requires QD01".into());
        }
        match kind {
            "LP01" | "QD01" => {
                let a = if kind == "QD01" {
                    living::Sealed::open_with_dictionary(
                        path,
                        pin,
                        Path::new(
                            self.opts
                                .get("--dictionary")
                                .ok_or("supply --dictionary FILE")?,
                        ),
                    )?
                } else {
                    living::Sealed::open(path, pin)?
                };
                report["geometry"] = json!(a.geometry());
                report["tokens"] = json!(a.tokens());
                if let Some(dst) = out {
                    a.restore_file(Path::new(dst))?
                } else {
                    a.verify_all()?
                }
            }
            "ARC1" => {
                let mut a = archive::Archive::open(path, pin).map_err(|e| e.to_string())?;
                let names = a.snapshots().collect::<Vec<_>>();
                report["snapshots"] = json!(names);
                if self.cmd == "restore" {
                    let id = member
                        .or_else(|| (names.len() == 1).then(|| names[0].0))
                        .ok_or("choose --member NAME from qatq inspect FILE --pin PIN")?;
                    if !names.iter().any(|x| x.0 == id) {
                        return Err("unknown snapshot name".into());
                    }
                    let id = id.to_owned();
                    if let Some(dst) = out {
                        a.restore(&id, Path::new(dst)).map_err(|e| e.to_string())?
                    } else {
                        a.verify().map_err(|e| e.to_string())?
                    }
                } else {
                    a.verify().map_err(|e| e.to_string())?
                }
            }
            "CL01" => {
                let data = read_bounded(path, 259 << 20)?;
                let a = collective::Archive::open(&data, pin)?;
                report["members"] = json!(a.snapshots());
                if self.cmd == "restore" {
                    let index = match member {
                        Some(n) => n
                            .parse()
                            .map_err(|_| "supply a zero-based --member NUMBER")?,
                        None if a.snapshots() == 1 => 0,
                        None => {
                            return Err(
                                "choose a zero-based --member NUMBER from the collection".into()
                            );
                        }
                    };
                    let raw = a.restore(index)?;
                    if let Some(dst) = out {
                        publish(dst, &raw)?
                    }
                    report["member"] = json!(index);
                } else {
                    for i in 0..a.snapshots() {
                        a.restore(i)?;
                    }
                }
            }
            _ => {
                let raw=match kind{
                    "PG01"=>progressive::Reader::open(open_regular(path).map_err(|e|e.to_string())?,pin)?.restore()?,
                    "native"=>{
                        let bytes=read_bounded(path,2<<20)?;
                        if digest(&bytes)!=**pin{return Err("native file pin mismatch".into())}
                        native::decode_block(&bytes)?.1
                    }
                    _=>Bundle::open(&read(self.input)?,pin,None).map_err(|e|format!("{e}. For dependent bundles use qatq checkpoint portable restore --base"))?.restore()?
                };
                report["raw_bytes"] = json!(raw.len());
                if let Some(dst) = out {
                    publish(dst, &raw)?
                }
            }
        }
        report["verified"] = json!(true);
        Ok(report)
    }
    fn save(&self, recovery: &mut Option<(String, String)>) -> Fallible<Value> {
        let map = self
            .opts
            .get("--layout")
            .ok_or("supply --layout LAYOUT.json (see qatq save --help)")?;
        let layout_bytes = read_bounded(Path::new(map), MAX_FORMAT)?;
        let (_, _, n) = layout(&layout_bytes)?;
        let raw = read_bounded(Path::new(self.input), MAX_RAW)?;
        if raw.len() != n {
            return Err(format!("layout expects {n} bytes, input has {}", raw.len()));
        }
        let profile = self.opts.get("--profile").copied().unwrap_or("balanced");
        let reason = match profile {
            "balanced" => "Keep v0.8 compatibility with PB01 when within 5% of the smallest file.",
            "speed" => "Prefer the lowest median verified in-memory decode time.",
            "size" => "Prefer the smallest complete file, including framing.",
            "resilient" => {
                "Keep two independently readable PB01 copies. Use the same trusted pin with either copy."
            }
            _ => return Err("choose --profile balanced, speed, size or resilient".into()),
        };
        if profile != "resilient" && self.flag("--backup") {
            return Err("--backup requires --profile resilient".into());
        }
        let backup = self.output.filter(|_| profile == "resilient").map(|p| {
            self.opts
                .get("--backup")
                .map_or_else(|| format!("{p}.backup"), |path| path.to_string())
        });
        if let Some(path) = &backup {
            if Some(path.as_str()) == self.output {
                return Err("choose a separate backup file".into());
            }
            new_path(path)?
        }
        self.note("Encoding the portable candidate");
        let mut candidates = vec![Candidate::portable(&layout_bytes, &raw)?];
        let compat = match self.opts.get("--compat").copied() {
            Some("0.8") => true,
            None => false,
            _ => return Err("use --compat 0.8 for a standalone PB01 file".into()),
        };
        let available = !compat && layout_bytes.len() <= 1 << 20;
        if available && profile != "resilient" {
            self.note("Encoding the collection candidate");
            candidates.push(Candidate::collection(&layout_bytes, &raw)?);
        }
        self.note("Checking every restored byte");
        let rounds = if self.cmd == "recommend" || profile == "speed" {
            5
        } else {
            0
        };
        measure(&mut candidates, &raw, rounds)?;
        let selected = choose(&candidates, profile);
        let chosen = &candidates[selected];
        let copies = if profile == "resilient" { 2 } else { 1 };
        let mut report = json!({"profile":profile,"format":chosen.kind,"raw_bytes":raw.len(),
            "file_bytes":chosen.bytes.len(),"total_bytes":chosen.bytes.len()*copies,"copies":copies,
            "pin_scope":if chosen.kind=="PB01"{"file"}else{"index"},
            "byte_exact":true});
        if self.cmd == "recommend" || self.flag("--explain") {
            report["reason"] = json!(reason);
            if rounds > 0 {
                report["measurement"] = json!(
                    "One encode and five warm in-memory restores after warmup. Excludes disk and inference. Times vary."
                );
            }
            report["candidates"] = json!(
                candidates
                    .iter()
                    .map(Candidate::metrics)
                    .collect::<Vec<_>>()
            );
            if !available {
                report["excluded"] = json!(if compat {
                    "PB01 required by --compat 0.8"
                } else {
                    "CL01 layout exceeds 1 MiB"
                });
            }
        }
        if chosen.kind == "CL01" {
            report["compatibility"] =
                json!("CL01 needs QATQ 0.9. Use --compat 0.8 for older portable readers.");
        }
        if let Some(path) = &backup {
            report["backup"] = json!(path);
            report["recovery"] = json!(
                "Restore either copy with the same pin. Use --backup on a separate device for disk failure protection."
            );
        }
        if let Some(dst) = self.output.filter(|_| !self.flag("--dry-run")) {
            self.note("Publishing verified checkpoint");
            if let Some(path) = &backup {
                write_checked(path, &chosen.bytes)?;
                *recovery = Some((path.clone(), chosen.pin.clone()));
            }
            write_checked(dst, &chosen.bytes).map_err(|e| match &backup {
                Some(path) => format!(
                    "{e}. Backup already published at {path}, pin {}",
                    chosen.pin
                ),
                None => e,
            })?;
            *recovery = None;
            report["pin"] = json!(chosen.pin);
            report["next"] =
                json!("Keep this pin separately. Restore with qatq restore FILE OUTPUT --pin PIN");
        }
        Ok(report)
    }
}

fn write_checked(path: &str, bytes: &[u8]) -> Fallible<()> {
    use std::io::Seek;
    write_staged(Path::new(path), false, |file| {
        file.write_all(bytes)
            .and_then(|_| file.sync_all())
            .and_then(|_| file.rewind())
            .map_err(|e| format!("{path}: {e}"))?;
        let mut buf = [0; 16384];
        for part in bytes.chunks(buf.len()) {
            file.read_exact(&mut buf[..part.len()])
                .map_err(|e| format!("{path}: {e}"))?;
            if &buf[..part.len()] != part {
                return Err(format!("{path}: staged readback mismatch"));
            }
        }
        Ok(())
    })
}

struct Candidate {
    kind: &'static str,
    bytes: Vec<u8>,
    pin: String,
    samples: Vec<u64>,
    encode_ns: u64,
}
impl Candidate {
    fn portable(map: &[u8], raw: &[u8]) -> Fallible<Self> {
        let start = std::time::Instant::now();
        let bytes = pack(map, raw, None)?;
        let pin = digest(&bytes);
        Ok(Self {
            kind: "PB01",
            bytes,
            pin,
            samples: Vec::new(),
            encode_ns: start.elapsed().as_nanos() as u64,
        })
    }
    fn collection(map: &[u8], raw: &[u8]) -> Fallible<Self> {
        let start = std::time::Instant::now();
        let (bytes, pin) = collective::pack(map, &[raw])?;
        Ok(Self {
            kind: "CL01",
            bytes,
            pin,
            samples: Vec::new(),
            encode_ns: start.elapsed().as_nanos() as u64,
        })
    }
    fn restore(&self) -> Fallible<Vec<u8>> {
        if self.kind == "PB01" {
            Bundle::open(&self.bytes, &self.pin, None)?.restore()
        } else {
            collective::Archive::open(&self.bytes, &self.pin)?.restore(0)
        }
    }
    fn median(&self) -> u64 {
        let mut sorted = self.samples.clone();
        sorted.sort_unstable();
        sorted[sorted.len() / 2]
    }
    fn metrics(&self) -> Value {
        json!({"format":self.kind,"bytes":self.bytes.len(),"encode_ns":self.encode_ns,
        "median_restore_ns":(!self.samples.is_empty()).then(||self.median()),"restore_samples_ns":self.samples})
    }
}
fn measure(candidates: &mut [Candidate], raw: &[u8], rounds: usize) -> Fallible<()> {
    for round in 0..=rounds {
        for offset in 0..candidates.len() {
            let i = (round + offset) % candidates.len();
            let c = &mut candidates[i];
            let start = std::time::Instant::now();
            let restored = c.restore()?;
            let ns = start.elapsed().as_nanos() as u64;
            if restored != raw {
                return Err(format!("{} failed byte-exact validation", c.kind));
            }
            if round != 0 {
                c.samples.push(ns)
            }
        }
    }

    Ok(())
}
fn choose(candidates: &[Candidate], profile: &str) -> usize {
    let min = candidates
        .iter()
        .map(|c| c.bytes.len())
        .min()
        .expect("portable candidate");
    match profile {
        "resilient" => 0,
        "balanced" if candidates[0].bytes.len() <= min + min / 20 => 0,
        "balanced" | "size" => candidates
            .iter()
            .position(|c| c.bytes.len() == min)
            .unwrap(),

        _ => {
            candidates
                .iter()
                .enumerate()
                .min_by_key(|(_, c)| c.median())
                .unwrap()
                .0
        }
    }
}
fn value_for<'a>(it: &mut impl Iterator<Item = &'a str>, flag: &str) -> Fallible<&'a str> {
    it.next()
        .filter(|s| !s.starts_with("--") && !s.is_empty())
        .ok_or_else(|| format!("{flag} requires a value"))
}
fn new_path(path: &str) -> Fallible<()> {
    match fs::symlink_metadata(path) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(format!("{path}: {e}")),
        Ok(_) => Err(format!("{path} already exists. Choose a new output path")),
    }
}
pub fn run(args: &[String], recovery: &mut Option<(String, String)>) -> Fallible<()> {
    let r = Request::parse(args).map_err(|e| {
        format!(
            "{e}. Try qatq {} --help",
            args.first().map_or("", String::as_str)
        )
    })?;
    let mut report = r.execute(recovery).map_err(|e| format!("{}: {e}", r.cmd))?;
    if r.flag("--explain") && !r.flag("--profile") && !matches!(r.cmd, "save" | "recommend") {
        report["reason"] = json!(match report["pin_scope"].as_str() {
            Some("file") => "The trusted pin covers the complete file.",
            Some("index" | "header") =>
                "The pin covers metadata. Verified reads also check the referenced payload hashes.",
            _ => "This is a tensor file. Use decompress for tensor output.",
        });
    }
    report["command"] = json!(r.cmd);
    report["dry_run"] = json!(r.flag("--dry-run"));
    if r.flag("--json") {
        println!("{report}")
    } else {
        if r.flag("--dry-run") {
            println!("Dry run. No output written.")
        }
        let kind = &report["format"].as_str().unwrap_or_default();
        let bytes = &report["file_bytes"];
        if let Some(profile) = report["profile"].as_str() {
            println!(
                "{profile}   {kind}   {bytes} bytes per file   {} bytes total",
                report["total_bytes"]
            );
            println!(
                "Input   {} bytes   byte-exact round trip passed",
                report["raw_bytes"]
            );
        } else {
            let label = if report["verified"] == true {
                "Verified"
            } else {
                "Unverified"
            };
            println!("{label}   {kind}   {bytes} bytes");
        }
        if let Some(list) = report["candidates"].as_array() {
            for candidate in list {
                print!(
                    "  {}   {} bytes",
                    candidate["format"].as_str().unwrap_or_default(),
                    candidate["bytes"]
                );
                if let Some(ns) = candidate["median_restore_ns"].as_u64() {
                    print!("   median restore {:.2} µs", ns as f64 / 1000.)
                }
                println!();
            }
        }
        for key in [
            "member",
            "members",
            "snapshots",
            "tokens",
            "geometry",
            "backup",
            "pin",
        ] {
            if let Some(v) = report.get(key) {
                println!(
                    "{key}  {}",
                    v.as_str()
                        .map(str::to_owned)
                        .unwrap_or_else(|| v.to_string())
                );
            }
        }
        for key in [
            "measurement",
            "reason",
            "excluded",
            "compatibility",
            "recovery",
            "next",
        ] {
            if let Some(msg) = report[key].as_str() {
                println!("{msg}")
            }
        }
    }
    Ok(())
}
