#![cfg(feature = "checkpoint")]

use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
    sync::atomic::{AtomicUsize, Ordering},
};

use serde_json::{Value, json};
use sha2::{Digest, Sha256};

static NEXT: AtomicUsize = AtomicUsize::new(0);

struct Fixture(PathBuf);

impl Fixture {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!(
            "qatq-portable-test-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        fs::write(path.join("secret"), [7u8; 32]).unwrap();
        Self(path)
    }

    fn run(&self, args: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_qatq"))
            .current_dir(&self.0)
            .arg("checkpoint")
            .args(args)
            .output()
            .unwrap()
    }

    fn put(&self, path: impl AsRef<Path>, bytes: impl AsRef<[u8]>) {
        fs::write(self.0.join(path), bytes).unwrap();
    }

    fn get(&self, path: impl AsRef<Path>) -> Vec<u8> {
        fs::read(self.0.join(path)).unwrap()
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn identity() -> Value {
    json!({"model_sha256": "9".repeat(64), "runtime": "pinned-test",
           "position_semantics": "zero-based", "kv_layout": "fixture-mixed"})
}

fn span(name: &str, len: usize, dtype: &str) -> Value {
    json!({"name": name, "len": len, "first_token": 0, "token_count": 1, "dtype": dtype})
}

fn pass(result: Output) -> String {
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    String::from_utf8(result.stdout).unwrap()
}

fn fail(result: Output, expected: &str) {
    assert!(!result.status.success());
    let err = String::from_utf8_lossy(&result.stderr);
    assert!(err.contains(expected), "{err}");
}

fn hash(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

fn map(n: usize, ty: &str) -> Vec<u8> {
    serde_json::to_vec(&json!({"version":1,"identity":identity(),"spans":[span("k",n,ty)]}))
        .unwrap()
}
fn data(n: usize) -> Vec<u8> {
    let mut x = 987654321u32;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            x as u8
        })
        .collect()
}
impl Fixture {
    fn pack(&self, name: &str, raw: &[u8], ty: &str) -> String {
        self.put("layout", map(raw.len(), ty));
        self.put("raw", raw);
        pass(self.run(&["portable", "pack", "layout", "raw", name]))
            .trim()
            .into()
    }
    fn absent(&self, path: &str) {
        assert!(!self.0.join(path).exists())
    }
}
#[test]
fn resynchronise() {
    for ty in ["f16", "bf16"] {
        let f = Fixture::new();
        let mut raw = data(1 << 20);
        let pin = f.pack("base", &raw, ty);
        raw.rotate_left(126);
        f.put("raw", &raw);
        let sha = pass(f.run(&[
            "portable", "pack", "layout", "raw", "delta", "--base", "base", &pin,
        ]));
        assert!(f.get("delta").len() < raw.len() / 4);
        fail(
            f.run(&["portable", "restore", "delta", sha.trim(), "out"]),
            "missing",
        );
        f.absent("out");
        pass(f.run(&[
            "portable",
            "restore",
            "delta",
            sha.trim(),
            "out",
            "--base",
            "base",
            &pin,
        ]));
        assert_eq!(f.get("out"), raw);
        f.put(
            "layout",
            String::from_utf8(map(raw.len(), ty))
                .unwrap()
                .replace("pinned-test", "different"),
        );
        fail(
            f.run(&[
                "portable", "pack", "layout", "raw", "bad", "--base", "base", &pin,
            ]),
            "incompatible",
        );
        f.absent("bad");
    }
}
#[test]
fn malformed() {
    let f = Fixture::new();
    let raw = vec![0; 131072];
    let pin = f.pack("base", &raw, "bf16");
    pass(f.run(&["portable", "restore", "base", &pin, "out"]));
    assert_eq!(f.get("out"), raw);
    let mut b = f.get("base");
    for i in [0, 8, 12, 16, 16 + f.get("layout").len(), b.len() - 1] {
        b[i] ^= 255;
        f.put("broken", &b);
        assert!(
            !f.run(&["portable", "restore", "broken", &hash(&b), "bad"])
                .status
                .success()
        );
        f.absent("bad");
        b[i] ^= 255;
    }
    fail(
        f.run(&["portable", "restore", "base", &"0".repeat(64), "bad"]),
        "SHA",
    );
    f.absent("bad");
}
#[test]
fn edit_ranges() {
    let f = Fixture::new();
    let mut raw = data(1 << 20);
    let a = f.pack("a", &raw, "f16");
    let b = f.pack("b", &[0, 1], "f16");
    f.put("layout", map(raw.len(), "f16"));
    f.put("parts",br#"[{"source":0,"first":0,"end":250000},{"source":1,"first":0,"end":1},{"source":0,"first":250001,"end":524288}]"#);
    let report: Value = serde_json::from_str(&pass(
        f.run(&["portable", "edit", "layout", "parts", "c", "a", &a, "b", &b]),
    ))
    .unwrap();
    assert!(report["work"]["decoded_bytes"].as_u64().unwrap() <= 65536);
    pass(f.run(&[
        "portable",
        "restore",
        "c",
        report["sha256"].as_str().unwrap(),
        "out",
    ]));
    raw[500000..500002].copy_from_slice(&[0, 1]);
    assert_eq!(f.get("out"), raw);
    f.put(
        "parts",
        br#"[{"source":0,"first":0,"end":18446744073709551615}]"#,
    );
    fail(
        f.run(&["portable", "edit", "layout", "parts", "invalid", "a", &a]),
        "range",
    );
    f.absent("invalid");
}
#[test]
fn progressive_all_words() {
    let f = Fixture::new();
    let raw: Vec<u8> = (0..=u16::MAX)
        .chain([1, 2, 3])
        .flat_map(u16::to_le_bytes)
        .collect();
    f.put("raw", &raw);
    for ty in ["f16", "bf16"] {
        let pin = pass(f.run(&["portable", "progressive", "encode", ty, "raw", ty]));
        let pin = pin.trim();
        let bytes = f.get(ty);
        let mut reader =
            qatq::checkpoint::portable::progressive::Reader::open(bytes.as_slice(), pin).unwrap();
        for level in 1..=3 {
            let status = reader.advance().unwrap();
            assert_eq!(status.negative_signs, 32768);
            assert_eq!(status.complete, level == 3);
            f.put("prefix", &bytes[..status.bytes_read]);
            let result: Value = serde_json::from_str(&pass(f.run(&[
                "portable",
                "progressive",
                "inspect",
                "prefix",
                pin,
                &level.to_string(),
            ])))
            .unwrap();
            assert_eq!(result["complete"], level == 3);
            if level != 3 {
                assert!(
                    !f.run(&["portable", "progressive", "restore", "prefix", pin, "bad"])
                        .status
                        .success()
                );
                f.absent("bad")
            }
            let mut damaged = bytes.clone();
            damaged[status.bytes_read - 1] ^= 1;
            f.put("damaged", &damaged);
            fail(
                f.run(&["portable", "progressive", "restore", "damaged", pin, "bad"]),
                "digest",
            );
            f.absent("bad");
        }
        assert_eq!(reader.restore().unwrap(), raw);
        pass(f.run(&["portable", "progressive", "restore", ty, pin, "out"]));
        assert_eq!(f.get("out"), raw);
        fs::remove_file(f.0.join("out")).unwrap();
    }
}
#[test]
fn proof_edges() {
    use qatq::checkpoint::portable::{Bundle, pack, proof};
    let raw = data(34);
    let file = pack(&map(raw.len(), "bf16"), &raw, None).unwrap();
    let b = Bundle::open(&file, &hash(&file), None).unwrap();
    let root = proof::root(&b, &[7; 32]).unwrap();
    for i in 0..17 {
        for j in i + 1..=17 {
            let (mut p, r) = proof::create(&b, i..j, &[7; 32]).unwrap();
            assert_eq!(root, r);
            let values = &raw[i * 2..j * 2];
            proof::verify(&p, &r, i..j, values).unwrap();
            assert!(proof::verify(&p, &r, i + 1..j + 1, values).is_err());
            let mut wrong = values.to_vec();
            wrong[0] ^= 1;
            assert!(proof::verify(&p, &r, i..j, &wrong).is_err());
            assert!(proof::verify(&p[..p.len() - 1], &r, i..j, values).is_err());
            p[13] ^= 1;
            assert!(proof::verify(&p, &r, i..j, values).is_err());
        }
    }
}
#[test]
fn proven_reuse() {
    let f = Fixture::new();
    let raw = data(500);
    let a = f.pack("a", &raw, "f16");
    let b = f.pack("b", &raw[20..], "f16");
    let root = pass(f.run(&["portable", "proof", "root", "a", &a, "secret"]));
    let r = pass(f.run(&[
        "portable", "proof", "create", "a", &a, "17", "90", "p", "secret",
    ]));
    assert_eq!(root, r);
    let other = pass(f.run(&[
        "portable", "proof", "create", "b", &b, "7", "80", "q", "secret",
    ]));
    f.put("candidate", &raw[34..180]);
    pass(f.run(&[
        "portable",
        "proof",
        "verify",
        "p",
        r.trim(),
        "17",
        "90",
        "candidate",
        "--also",
        "q",
        other.trim(),
        "7",
        "80",
    ]));
}
#[test]
fn profile_constraints() {
    let f = Fixture::new();
    let raw = data(70000);
    f.put("raw", &raw);
    let report: Value = serde_json::from_str(&pass(f.run(&[
        "portable",
        "optimise",
        "bf16",
        "raw",
        "selected",
        "--optimise",
        "size",
        "--random-access-granularity",
        "4096",
    ])))
    .unwrap();
    assert_eq!(report["chosen"], "fine");
    assert_eq!(report["sha256"], hash(&f.get("selected")));
    pass(f.run(&["native", "decode", "selected", "out"]));
    assert_eq!(f.get("out"), raw);
    f.put("raw", &raw[..128]);
    for (key, value) in [
        ("--max-encoded-bytes", "1"),
        ("--random-access-granularity", "1"),
        ("--max-work-bytes", "1"),
        ("--max-verify-us", "0"),
        ("--min-encode-mib-s", "4294967295"),
        ("--min-decode-mib-s", "4294967295"),
    ] {
        fail(
            f.run(&["portable", "optimise", "f16", "raw", "bad", key, value]),
            &key[2..].replace('-', "_"),
        );
        f.absent("bad");
    }
}
#[test]
fn standalone_fallback_whole_base_and_pins() {
    use qatq::checkpoint::portable::{Bundle, pack, proof};
    let f = Fixture::new();
    let raw = data(131072);
    let pin = f.pack("base", &raw, "bf16");
    let base = f.get("base");
    let a = Bundle::open(&base, &pin, None).unwrap();
    let json = map(raw.len(), "bf16");
    let other = vec![0; raw.len()];
    let cold = pack(&json, &other, Some(&a)).unwrap();
    assert_eq!(cold, pack(&json, &other, None).unwrap());
    let cold = Bundle::open(&cold, &hash(&cold), None).unwrap();
    let same = pack(&json, &raw, Some(&a)).unwrap();
    assert!(same.len() < 500);
    let sha = hash(&same);
    assert!(Bundle::open(&same, &sha, Some(&cold)).is_err());
    let delta = Bundle::open(&same, &sha, Some(&a)).unwrap();
    assert_eq!(delta.restore().unwrap(), raw);
    assert!(pack(&json, &raw, Some(&delta)).is_err());
    assert!(qatq::checkpoint::portable::edit::compose(&json, &[delta], &[]).is_err());
    assert!(pack(&map(raw.len(), "f16"), &raw, Some(&a)).is_err());
    f.put("delta", &same);
    pass(f.run(&["portable", "layout", "delta", &sha, "saved"]));
    assert_eq!(f.get("saved"), json);
    let root = pass(f.run(&[
        "portable", "proof", "create", "delta", &sha, "1", "2", "p", "secret", "--base", "base",
        &pin,
    ]));
    assert_eq!(root.trim(), proof::root(&a, &[7; 32]).unwrap());
    assert!(proof::create(&a, 0..0, &[7; 32]).is_err());
    assert!(proof::create(&a, 0..usize::MAX, &[7; 32]).is_err());
    let mut proof = f.get("p");
    for i in [12, 45, 77, 81, 85] {
        proof[i] ^= 1;
        assert!(proof::verify(&proof, root.trim(), 1..2, &raw[2..4]).is_err());
        proof[i] ^= 1;
    }
    proof.push(0);
    assert!(proof::verify(&proof, root.trim(), 1..2, &raw[2..4]).is_err());
    assert!(
        !f.run(&["portable", "restore", "base", &pin, "saved"])
            .status
            .success()
    );
    assert_eq!(f.get("saved"), json);
}
#[test]
fn progressive_fail_closed() {
    use qatq::{
        TensorDType,
        checkpoint::portable::progressive::{HEADER, Reader, encode},
    };
    let ty = TensorDType::BF16;
    for bad in [&[][..], &[1][..]] {
        assert!(encode(bad, ty).is_err())
    }
    let (mut pg, pin) = encode(&[255, 255], ty).unwrap();
    for n in 0..pg.len() {
        assert!(
            Reader::open(&pg[..n], &pin)
                .and_then(|r| r.restore())
                .is_err()
        );
    }
    pg.push(0);
    assert!(
        Reader::open(pg.as_slice(), &pin)
            .unwrap()
            .restore()
            .is_err()
    );
    pg.pop();
    pg[HEADER + 1] |= 128;
    let digest = Sha256::digest(&pg[HEADER..HEADER + 2]);
    pg[49..81].copy_from_slice(&digest);
    let mut r = Reader::open(pg.as_slice(), &hash(&pg[..HEADER])).unwrap();
    assert!(r.advance().unwrap_err().contains("padding"));
    assert!(r.restore().is_err());
    let f = Fixture::new();
    let (pg, pin) = encode(&[0; 20000], ty).unwrap();
    f.put("prefix", &pg[..HEADER]);
    let status: Value = serde_json::from_str(&pass(f.run(&[
        "portable",
        "progressive",
        "inspect",
        "prefix",
        &pin,
        "0",
    ])))
    .unwrap();
    assert_eq!(status["total_bytes"], pg.len());
    let mut r = Reader::open(pg.as_slice(), &pin).unwrap();
    let stats = r.advance().unwrap();
    assert_eq!(stats.significant_bits, 9);
    assert_eq!(stats.exponent_histogram[0], 10000);
    assert_eq!(r.restore().unwrap(), vec![0; 20000]);
}
#[test]
fn small_profile_requires_authenticated_random_access() {
    use qatq::checkpoint::native::SubblockReader;
    let f = Fixture::new();
    let input = data(128);
    f.put("raw", &input);
    for goal in ["speed", "balanced"] {
        let report: Value = serde_json::from_str(&pass(f.run(&[
            "portable",
            "optimise",
            "f16",
            "raw",
            goal,
            "--optimise",
            goal,
            "--random-access-granularity",
            "4096",
        ])))
        .unwrap();
        let file = fs::File::open(f.0.join(goal)).unwrap();
        let size = file.metadata().unwrap().len();
        let mut reader =
            SubblockReader::open(file, size, report["directory_root"].as_str().unwrap()).unwrap();
        assert_eq!(reader.read_values(1..3).unwrap(), input[2..6]);
    }
    fail(
        f.run(&[
            "portable",
            "optimise",
            "f16",
            "raw",
            "bad",
            "--max-decode-overhead",
            "5",
        ]),
        "percentage",
    );
    fail(
        f.run(&[
            "portable",
            "optimise",
            "f16",
            "raw",
            "bad",
            "--optimise",
            "size",
            "--optimise",
            "speed",
        ]),
        "duplicate",
    );
    f.absent("bad");
}
#[test]
fn compose_strided_heads_split_and_repartition() {
    use qatq::checkpoint::portable::{
        Bundle,
        edit::{Part, compose},
        pack,
    };
    let raw = data(40000);
    let json = map(raw.len(), "bf16");
    let bytes = pack(&json, &raw, None).unwrap();
    let b = Bundle::open(&bytes, &hash(&bytes), None).unwrap();
    let parts: Vec<_> = (0..5000)
        .map(|i| Part {
            source: 0,
            first: i * 4,
            end: i * 4 + 1,
        })
        .collect();
    let (heads, work) = compose(&map(10000, "bf16"), &[b], &parts).unwrap();
    assert!(work.decoded_bytes <= 40000);
    assert!(heads.len() < 11000);
    let restored = Bundle::open(&heads, &hash(&heads), None)
        .unwrap()
        .restore()
        .unwrap();
    assert_eq!(
        restored,
        raw.chunks_exact(8)
            .flat_map(|s| s[..2].iter().copied())
            .collect::<Vec<_>>()
    );
    let b = Bundle::open(&bytes, &hash(&bytes), None).unwrap();
    let layout=serde_json::to_vec(&json!({"version":1,"identity":identity(),"spans":[span("layer0",20000,"bf16"),span("layer1",20000,"bf16")]})).unwrap();
    let (changed, work) = compose(
        &layout,
        &[b],
        &[Part {
            source: 0,
            first: 0,
            end: 20000,
        }],
    )
    .unwrap();
    assert_eq!(work.decoded_bytes, 0);
    assert_eq!(
        Bundle::open(&changed, &hash(&changed), None)
            .unwrap()
            .restore()
            .unwrap(),
        raw
    );
}
#[test]
fn incompatible_proven_sources_and_zero_overhead() {
    let f = Fixture::new();
    let raw = data(8192);
    let a = f.pack("a", &raw, "bf16");
    let b = f.pack("b", &raw, "f16");
    let r = pass(f.run(&[
        "portable", "proof", "create", "a", &a, "0", "4096", "p", "secret",
    ]));
    let s = pass(f.run(&[
        "portable", "proof", "create", "b", &b, "0", "4096", "q", "secret",
    ]));
    assert_eq!(f.get("p").len(), 117);
    fail(
        f.run(&[
            "portable",
            "proof",
            "verify",
            "p",
            r.trim(),
            "0",
            "4096",
            "raw",
            "--also",
            "q",
            s.trim(),
            "0",
            "4096",
        ]),
        "incompatible",
    );
    fail(
        f.run(&[
            "portable",
            "proof",
            "verify",
            "p",
            r.trim(),
            "0",
            "4096",
            "raw",
            "--also",
            "q",
            s.trim(),
            "0",
            "12",
        ]),
        "length",
    );
    let report: Value = serde_json::from_str(&pass(f.run(&[
        "portable",
        "optimise",
        "bf16",
        "raw",
        "fast",
        "--max-decode-overhead",
        "0%",
    ])))
    .unwrap();
    let rows = report["candidates"].as_array().unwrap();
    let fastest = rows
        .iter()
        .filter_map(|r| r["decode_ns"].as_u64())
        .min()
        .unwrap();
    for row in rows {
        assert_eq!(
            row["rejected"].as_array().unwrap().is_empty(),
            row["decode_ns"] == fastest
        );
    }
    let tiny: Value = serde_json::from_str(&pass(f.run(&[
        "portable",
        "optimise",
        "bf16",
        "raw",
        "fine",
        "--random-access-granularity",
        "4096",
    ])))
    .unwrap();
    assert!(tiny["directory_root"].is_string());
}

#[test]
fn blinded_neighbors_and_private_producer_key() {
    use qatq::checkpoint::portable::{Bundle, pack, proof};
    let f = Fixture::new();
    #[cfg(unix)]
    {
        pass(f.run(&["portable", "proof", "keygen", "a.key"]));
        pass(f.run(&["portable", "proof", "keygen", "b.key"]));
        assert_eq!(f.get("a.key").len(), 32);
        assert_ne!(f.get("a.key"), f.get("b.key"));
        assert!(
            !f.run(&["portable", "proof", "keygen", "a.key"])
                .status
                .success()
        );
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(
                fs::metadata(f.0.join("a.key"))
                    .unwrap()
                    .permissions()
                    .mode()
                    & 0o077,
                0
            );
        }
    }
    f.put("invalid-key", [1; 31]);
    let pin = f.pack("tiny", &[0, 0], "f16");
    fail(
        f.run(&["portable", "proof", "root", "tiny", &pin, "invalid-key"]),
        "32-byte",
    );
    let json = map(4, "bf16");
    let raw = [0, 0, 1, 0];
    let data = pack(&json, &raw, None).unwrap();
    let bundle = Bundle::open(&data, &hash(&data), None).unwrap();
    let (p, root) = proof::create(&bundle, 0..1, &[3; 32]).unwrap();
    let (q, other) = proof::create(&bundle, 0..1, &[4; 32]).unwrap();
    assert_ne!(&p[117..], &q[117..]);
    assert_ne!(root, other);
    assert!(proof::verify(&q, &root, 0..1, &raw[..2]).is_err());
    let changed = pack(&json, &[0, 0, 2, 0], None).unwrap();
    let b = Bundle::open(&changed, &hash(&changed), None).unwrap();
    let (changed, _) = proof::create(&b, 0..1, &[3; 32]).unwrap();
    assert_ne!(&p[85..117], &changed[85..117]);
    let mut legacy = p.clone();
    legacy[7] = b'1';
    assert!(proof::verify(&legacy, &root, 0..1, &raw[..2]).is_err());
}

#[test]
fn profile_observed_memory_gate() {
    let f = Fixture::new();
    f.put("raw", data(4096));
    let out = f.run(&[
        "portable",
        "optimise",
        "bf16",
        "raw",
        "bad",
        "--max-peak-rss-bytes",
        "1",
    ]);
    assert!(!out.status.success());
    f.absent("bad");
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    {
        let report: Value = serde_json::from_str(&pass(f.run(&[
            "portable",
            "optimise",
            "bf16",
            "raw",
            "ok",
            "--max-peak-rss-bytes",
            "1073741824",
        ])))
        .unwrap();
        assert!(report["peak_rss_bytes"].as_u64().unwrap() > 4096);
    }
}

#[test]
fn selection_lifecycle() {
    let f = Fixture::new();
    let mut raw = data(262144);
    let layout = map(raw.len(), "bf16");
    f.put("id", identity().to_string());
    f.put("layout", &layout);
    f.put("input", &raw);
    let first: Value = serde_json::from_str(&pass(
        f.run(&["portable", "select", "layout", "input", "store", "base"]),
    ))
    .unwrap();
    let pin = first["sha256"].as_str().unwrap();
    assert_eq!(first["format"], "manifest");
    let paths = || fs::read_dir(f.0.join("store")).unwrap().count();
    assert_eq!(paths(), 1);
    let check = |name: &str, bytes: &[u8], expected: &str| {
        f.put("input", bytes);
        let report: Value = serde_json::from_str(&pass(f.run(&[
            "portable", "select", "layout", "input", "store", name, "--base", "base", pin,
        ])))
        .unwrap();
        assert_eq!(report["format"], expected);
        assert!(report["new_bytes"].as_u64() <= report["manifest_and_objects_bytes"].as_u64());
        let sha = report["sha256"].as_str().unwrap();
        fail(
            f.run(&[
                "portable",
                "resolve",
                name,
                sha,
                "id",
                "store",
                "bad",
                "--base",
                "base",
                &"0".repeat(64),
            ]),
            "SHA",
        );
        f.absent("bad");
        let out = format!("{name}-out");
        pass(f.run(&[
            "portable", "resolve", name, sha, "id", "store", &out, "--base", "base", pin,
        ]));
        assert_eq!(f.get(out), bytes);
    };
    check("same", &raw, "portable");
    raw.rotate_left(62);
    check("shift", &raw, "portable");
    let pinned = hash(&f.get("shift"));
    fail(
        f.run(&[
            "portable", "resolve", "shift", &pinned, "id", "store", "invalid",
        ]),
        "requires --base",
    );
    f.put(
        "other-id",
        identity().to_string().replace("pinned-test", "other"),
    );
    fail(
        f.run(&[
            "portable", "resolve", "shift", &pinned, "other-id", "store", "invalid", "--base",
            "base", pin,
        ]),
        "identity",
    );
    f.absent("invalid");
    raw.rotate_right(62);
    let split = json!({"version":1,"identity":identity(),"spans":[span("a",raw.len()/2,"bf16"),span("b",raw.len()/2,"bf16")]});
    f.put("layout", split.to_string());
    check("repart", &raw, "portable");
    assert_eq!(paths(), 1);
    f.put("layout", &layout);
    raw[43] ^= 1;
    check("edit", &raw, "manifest");
    let next = json!({"version":1,"identity":identity(),"spans":[span("k",raw.len(),"bf16"),span("extra",128,"bf16")]});
    f.put("layout", next.to_string());
    raw[43] ^= 1;
    raw.extend(data(128));
    check("append", &raw, "manifest");
    let sha = hash(&f.get("shift"));
    let base: Value = serde_json::from_slice(&f.get("base")).unwrap();
    f.put(
        format!("store/{}", base["blocks"][0]["digest"].as_str().unwrap()),
        b"broken",
    );
    assert!(
        !f.run(&[
            "portable", "resolve", "shift", &sha, "id", "store", "partial", "--base", "base", pin
        ])
        .status
        .success()
    );
    f.absent("partial");
}

#[test]
fn reject_selection_store_alias() {
    let f = Fixture::new();
    f.put("raw", data(128));
    f.put("layout", map(128, "f16"));
    for (store, out) in [
        ("missing", "missing"),
        ("missing/sub", "missing"),
        ("missing", "missing/out"),
    ] {
        assert!(
            !f.run(&["portable", "select", "layout", "raw", store, out])
                .status
                .success()
        );
        f.absent("missing");
    }
    fs::create_dir(f.0.join("store")).unwrap();
    fail(
        f.run(&[
            "portable",
            "select",
            "layout",
            "raw",
            "./store",
            "store/bad",
        ]),
        "outside",
    );
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink("store", f.0.join("alias")).unwrap();
        fail(
            f.run(&["portable", "select", "layout", "raw", "store", "alias/bad"]),
            "outside",
        );
        std::os::unix::fs::symlink("missing", f.0.join("out")).unwrap();
        fail(
            f.run(&["portable", "select", "layout", "raw", "store", "out"]),
            "exists",
        );
    }
    assert_eq!(fs::read_dir(f.0.join("store")).unwrap().count(), 0);
}

#[test]
fn parallel_proof_crosses_odd_split() {
    use qatq::checkpoint::portable::{Bundle, pack, proof};
    if cfg!(debug_assertions) {
        return;
    }
    let raw = data((4 << 20) + 2);
    let spans: Vec<_> = raw
        .chunks(1 << 20)
        .enumerate()
        .map(|(i, c)| span(&format!("k{i}"), c.len(), "f16"))
        .collect();
    let map =
        serde_json::to_vec(&json!({"identity":identity(),"version":1,"spans":spans})).unwrap();
    let bytes = pack(&map, &raw, None).unwrap();
    let b = Bundle::open(&bytes, &hash(&bytes), None).unwrap();
    let key = [81; 32];
    let range = (1 << 20) - 1..(1 << 20) + 2;
    let (p, r) = proof::create(&b, range.clone(), &key).unwrap();
    assert_eq!(r, proof::root(&b, &key).unwrap());
    proof::verify(&p, &r, range.clone(), &raw[range.start * 2..range.end * 2]).unwrap();
}

#[test]
fn metadata_caps_and_optimise_no_clobber() {
    let f = Fixture::new();
    f.put("id", identity().to_string());
    let oversized = fs::File::create(f.0.join("oversized")).unwrap();
    oversized.set_len((16 << 20) + 1).unwrap();
    fail(
        f.run(&[
            "portable",
            "resolve",
            "oversized",
            &"0".repeat(64),
            "id",
            "store",
            "bad",
        ]),
        "exceeds size",
    );
    f.absent("bad");
    f.put("raw", data(64));
    fail(
        f.run(&[
            "portable",
            "optimise",
            "bf16",
            "raw",
            "bad",
            "--unknown-limit",
            "5",
        ]),
        "--unknown-limit",
    );
    fail(
        f.run(&["portable", "optimise", "bf16", "missing", "raw"]),
        "exists",
    );
    assert_eq!(f.get("raw"), data(64));
}
