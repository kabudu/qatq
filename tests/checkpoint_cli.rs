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
            "qatq-checkpoint-test-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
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

    fn pack(&self, input: &[u8], spans: &[Value], manifest: &str) -> String {
        let identity = identity();
        self.put("id.json", serde_json::to_vec(&identity).unwrap());
        self.put(
            "layout.json",
            serde_json::to_vec(&json!({
                "version": 1, "identity": identity, "spans": spans
            }))
            .unwrap(),
        );
        self.put("input", input);
        pass(self.run(&["pack", "layout.json", "input", "src", manifest]))
            .trim()
            .to_owned()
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

#[test]
fn parallel_pack_and_restore_match_serial_objects_and_manifests() {
    let f = Fixture::new();
    let ordinary: Vec<_> = (1..=11).map(|id| random_bytes(id, 8192)).collect();
    let mut payloads = ordinary.iter().collect::<Vec<_>>();
    payloads.push(&ordinary[0]);
    let spans = payloads
        .iter()
        .enumerate()
        .map(|(i, raw)| {
            span(
                &format!("kv.{i}"),
                raw.len(),
                ["f16", "bf16", "bytes"][i % 3],
            )
        })
        .collect::<Vec<_>>();
    let mut spans = spans;
    spans[11]["dtype"] = json!("f16");
    let input = payloads
        .iter()
        .flat_map(|raw| raw.iter().copied())
        .collect::<Vec<_>>();
    let serial = f.pack(&input, &spans, "serial");
    fail(
        f.run(&[
            "pack",
            "layout.json",
            "input",
            "bad-store",
            "bad-manifest",
            "--jobs",
            "17",
        ]),
        "checkpoint --jobs",
    );
    assert!(!f.0.join("bad-store").exists());

    let packed = pass(f.run(&[
        "pack",
        "layout.json",
        "input",
        "workers",
        "parallel",
        "--jobs",
        "4",
    ]));
    assert_eq!(packed.trim(), serial);
    assert_eq!(f.get("parallel"), f.get("serial"));
    let digests: Vec<String> = fs::read_dir(f.0.join("src"))
        .unwrap()
        .map(|file| file.unwrap().file_name().into_string().unwrap())
        .collect();
    assert_eq!(digests.len(), ordinary.len());
    assert_eq!(
        fs::read_dir(f.0.join("workers")).unwrap().count(),
        digests.len()
    );
    for digest in &digests {
        assert_eq!(
            f.get(Path::new("src").join(digest)),
            f.get(Path::new("workers").join(digest))
        );
    }
    pass(f.run(&[
        "restore",
        "serial",
        &serial,
        "id.json",
        "workers",
        "parallel.raw",
        "--jobs",
        "4",
    ]));
    assert_eq!(f.get("parallel.raw"), input);
    pass(f.run(&[
        "restore",
        "parallel",
        &serial,
        "id.json",
        "workers",
        "serial.raw",
    ]));
    assert_eq!(f.get("serial.raw"), input);

    let m: Value = serde_json::from_slice(&f.get("parallel")).unwrap();
    let object = m["blocks"][10]["digest"].as_str().unwrap();
    f.put(Path::new("workers").join(object), [3, 4, 5]);
    for (output, preserved) in [("failed.raw", false), ("parallel.raw", true)] {
        fail(
            f.run(&[
                "restore", "parallel", &serial, "id.json", "workers", output, "--jobs", "4",
            ]),
            "invalid object",
        );
        if preserved {
            assert_eq!(f.get(output), input);
        } else {
            assert!(!f.0.join(output).exists());
        }
    }
}

#[test]
fn parallel_restore_resolves_v2_deltas_in_manifest_order() {
    let f = Fixture::new();
    let block_size = 8192;
    let original: Vec<_> = (10..16)
        .flat_map(|seed| random_bytes(seed, block_size))
        .collect();
    let spans: Vec<_> = (0..6)
        .map(|i| span(&format!("kv.{i}"), block_size, "bf16"))
        .collect();
    let digest = f.pack(&original, &spans, "base");
    let mut changed = original;
    for (pos, block) in changed.chunks_exact_mut(block_size).enumerate() {
        block[pos] ^= 1;
    }
    f.put("input", &changed);
    let delta = pass(f.run(&[
        "pack-delta",
        "layout.json",
        "input",
        "src",
        "delta",
        "base",
        &digest,
    ]));
    let manifest: Value = serde_json::from_slice(&f.get("delta")).unwrap();
    assert_eq!(manifest["version"], 2);
    assert!(
        manifest["blocks"]
            .as_array()
            .unwrap()
            .iter()
            .all(|b| b["base"].is_string())
    );
    pass(f.run(&[
        "restore",
        "delta",
        delta.trim(),
        "id.json",
        "src",
        "restored",
        "--jobs",
        "3",
    ]));
    assert_eq!(f.get("restored"), changed);
    fail(
        f.run(&[
            "restore",
            "delta",
            delta.trim(),
            "id.json",
            "src",
            "bad",
            "--jobs",
            "0",
        ]),
        "checkpoint --jobs",
    );
    assert!(!f.0.join("bad").exists());
}

#[test]
fn incremental_pull_keeps_verified_progress_and_reads_only_selected_block() {
    let f = Fixture::new();
    let a = vec![0; 4096];
    let b = (0..4096).map(|i| (i ^ (i >> 3)) as u8).collect::<Vec<_>>();
    let c = vec![5; 4096];
    let bytes = [a.clone(), b.clone(), c.clone()].concat();
    let spans = [
        span("k.0", a.len(), "bf16"),
        span("v.0", b.len(), "f16"),
        span("k.1", c.len(), "f32"),
    ];
    let digest = f.pack(&bytes, &spans, "manifest");
    let ids = pass(f.run(&["missing", "manifest", &digest, "id.json", "dest"]));
    let ids = ids.lines().collect::<Vec<_>>();
    assert_eq!(ids.len(), 3);

    let second = Path::new("src").join(ids[1]);
    let object = f.get(&second);
    fs::remove_file(f.0.join(&second)).unwrap();
    fail(
        f.run(&["pull", "manifest", &digest, "id.json", "src", "dest"]),
        ids[1],
    );
    assert!(f.0.join("dest").join(ids[0]).exists());
    pass(f.run(&["read", "manifest", &digest, "id.json", "dest", "0", "part"]));
    assert_eq!(f.get("part"), a);

    f.put("out", b"preserve");
    fail(
        f.run(&["restore", "manifest", &digest, "id.json", "dest", "out"]),
        ids[1],
    );
    assert_eq!(f.get("out"), b"preserve");
    assert!(!f.0.join("restored").exists());
    fail(
        f.run(&[
            "restore", "manifest", &digest, "id.json", "dest", "restored",
        ]),
        ids[1],
    );
    assert!(!f.0.join("restored").exists());

    f.put(second, object);
    assert!(
        pass(f.run(&["pull", "manifest", &digest, "id.json", "src", "dest"]))
            .contains("received 2 blocks")
    );
    assert!(
        pass(f.run(&[
            "pull",
            "manifest",
            &digest,
            "id.json",
            "missing-source",
            "dest"
        ]))
        .contains("received 0 blocks")
    );
    pass(f.run(&["verify", "manifest", &digest, "id.json", "dest"]));
    pass(f.run(&[
        "restore", "manifest", &digest, "id.json", "dest", "restored",
    ]));
    assert_eq!(f.get("restored"), bytes);

    let moved = [spans[2].clone(), spans[0].clone(), spans[1].clone()];
    let bytes = [c, a, b].concat();
    let moved_digest = f.pack(&bytes, &moved, "moved");
    assert!(pass(f.run(&["missing", "moved", &moved_digest, "id.json", "dest"])).is_empty());
    pass(f.run(&[
        "restore",
        "moved",
        &moved_digest,
        "id.json",
        "dest",
        "moved-output",
    ]));
    assert_eq!(f.get("moved-output"), bytes);
}

#[test]
fn rejects_untrusted_manifest_and_repairs_corrupt_block() {
    let f = Fixture::new();
    let data = vec![0; 4096];
    let digest = f.pack(&data, &[span("v.0", data.len(), "bf16")], "manifest");
    fail(
        f.run(&["verify", "manifest", &"0".repeat(64), "id.json", "src"]),
        "manifest SHA-256 mismatch",
    );
    let mut wrong = identity();
    wrong["model_sha256"] = json!("1".repeat(64));
    f.put("wrong.json", serde_json::to_vec(&wrong).unwrap());
    fail(
        f.run(&["verify", "manifest", &digest, "wrong.json", "src"]),
        "checkpoint identity mismatch",
    );

    let mut manifest: Value = serde_json::from_slice(&f.get("manifest")).unwrap();
    let id = manifest["blocks"][0]["digest"].as_str().unwrap().to_owned();
    manifest["blocks"][0]["digest"] = json!("../arbitrary");
    let malformed = serde_json::to_vec(&manifest).unwrap();
    f.put("malformed", &malformed);
    fail(
        f.run(&["verify", "malformed", &hash(&malformed), "id.json", "src"]),
        "invalid or inconsistent block digest",
    );

    manifest["blocks"][0]["digest"] = json!(&id);
    manifest["blocks"][0]["span"]["len"] = json!(2 * 1024 * 1024);
    let malformed = serde_json::to_vec(&manifest).unwrap();
    f.put("oversized", &malformed);
    fail(
        f.run(&["verify", "oversized", &hash(&malformed), "id.json", "src"]),
        "invalid checkpoint span",
    );

    pass(f.run(&["pull", "manifest", &digest, "id.json", "src", "dest"]));
    let dest = Path::new("dest").join(&id);
    let mut encoded = f.get(&dest);
    assert_eq!(encoded[0], 1);
    encoded[9..17].copy_from_slice(&(1_u64 << 21).to_be_bytes());
    f.put(&dest, encoded);
    fail(
        f.run(&["restore", "manifest", &digest, "id.json", "dest", "output"]),
        &id,
    );
    assert!(!f.0.join("output").exists());
    assert!(
        pass(f.run(&["pull", "manifest", &digest, "id.json", "src", "dest"]))
            .contains("received 1 blocks")
    );
    pass(f.run(&["restore", "manifest", &digest, "id.json", "dest", "output"]));
    assert_eq!(f.get("output"), data);
}

#[test]
fn recover_is_atomic_and_concurrent_writers_keep_a_valid_store() {
    let f = Fixture::new();
    let a = vec![3; 4096];
    let b = vec![7; 4096];
    let data = [a, b].concat();
    let digest = f.pack(
        &data,
        &[span("k.0", 4096, "bf16"), span("v.0", 4096, "bf16")],
        "manifest",
    );
    let ids = pass(f.run(&["missing", "manifest", &digest, "id.json", "dest"]));
    let last = ids.lines().last().unwrap();
    let object = Path::new("src").join(last);
    let encoded = f.get(&object);
    f.put(&object, &encoded[..encoded.len() / 2]);
    let args = [
        "recover", "manifest", &digest, "id.json", "src", "dest", "out",
    ];
    fail(f.run(&args), last);
    assert!(!f.0.join("out").exists());
    assert_eq!(fs::read_dir(f.0.join("dest")).unwrap().count(), 1);
    f.put(&object, encoded);

    std::thread::scope(|threads| {
        let other = threads.spawn(|| f.run(&args));
        let first = f.run(&args);
        let second = other.join().unwrap();
        assert_ne!(first.status.success(), second.status.success());
    });
    assert_eq!(f.get("out"), data);
    pass(f.run(&["verify", "manifest", &digest, "id.json", "dest"]));
    fail(f.run(&args), "publish out");
    assert_eq!(f.get("out"), data);
}

#[cfg(unix)]
#[test]
fn refuses_symlink_objects_and_makes_private_files() {
    use std::os::unix::fs::{PermissionsExt, symlink};

    let f = Fixture::new();
    let digest = f.pack(&[9; 4096], &[span("v.0", 4096, "f32")], "manifest");
    let ids = pass(f.run(&["missing", "manifest", &digest, "id.json", "dest"]));
    let id = ids.trim();
    let original = f.0.join("src").join(id);
    let mode = |path| fs::metadata(path).unwrap().permissions().mode() & 0o077;
    assert_eq!(mode(&original), 0);
    assert_eq!(mode(&f.0.join("src")), 0);

    let renamed = f.0.join("other");
    fs::rename(&original, &renamed).unwrap();
    symlink(&renamed, &original).unwrap();
    fail(
        f.run(&["pull", "manifest", &digest, "id.json", "src", "dest"]),
        "expected regular file",
    );
    assert!(fs::read_dir(f.0.join("dest")).unwrap().next().is_none());
}

#[test]
fn delta_plan_and_transfer_work_with_warm_and_cold_receivers() {
    let f = Fixture::new();
    let a = random_bytes(17, 16_384);
    let b = random_bytes(29, 16_384);
    let spans = [span("k", a.len(), "bf16"), span("v", b.len(), "f16")];
    let previous = f.pack(&[a.clone(), b.clone()].concat(), &spans, "base");
    let a_id = manifest_block(&f, "base", 0)["digest"]
        .as_str()
        .unwrap()
        .to_owned();
    let b_id = manifest_block(&f, "base", 1)["digest"]
        .as_str()
        .unwrap()
        .to_owned();
    let mut a_changed = a.clone();
    a_changed[10] ^= 127;
    let mut b_changed = b.clone();
    b_changed[1111] ^= 63;
    let expected = [a_changed, b_changed].concat();
    f.put("input", &expected);
    let delta = pass(f.run(&[
        "pack-delta",
        "layout.json",
        "input",
        "src",
        "delta",
        "base",
        &previous,
    ]));
    let delta = delta.trim();
    assert_eq!(
        serde_json::from_slice::<Value>(&f.get("delta")).unwrap()["version"],
        2
    );
    let first = manifest_block(&f, "delta", 0);
    let second = manifest_block(&f, "delta", 1);
    assert_eq!(first["base"], a_id);
    assert_eq!(second["base"], b_id);
    let a_delta = format!("{}.{a_id}.delta", first["digest"].as_str().unwrap());
    let b_delta = format!("{}.{b_id}.delta", second["digest"].as_str().unwrap());
    assert!(
        !f.0.join("src")
            .join(first["digest"].as_str().unwrap())
            .exists()
    );

    fs::create_dir(f.0.join("warm")).unwrap();
    for id in [&a_id, &b_id] {
        let name = format!("src/{id}");
        f.put(format!("warm/{id}"), f.get(name));
    }
    let warm = qatq::checkpoint::plan_transfer(
        &f.0.join("delta"),
        delta,
        &f.0.join("id.json"),
        &f.0.join("src"),
        &f.0.join("warm"),
    )
    .unwrap();
    let cold: Value = serde_json::from_str(&pass(
        f.run(&["plan", "delta", delta, "id.json", "src", "cold"]),
    ))
    .unwrap();
    let warm_names: Vec<_> = warm
        .objects
        .iter()
        .map(|entry| entry.name.as_str())
        .collect();
    assert_eq!(warm_names, [&a_delta, &b_delta]);
    let cold_names: Vec<_> = cold["objects"]
        .as_array()
        .unwrap()
        .iter()
        .map(|entry| entry["name"].as_str().unwrap())
        .collect();
    assert_eq!(cold_names, [&a_id, &a_delta, &b_id, &b_delta]);
    assert_eq!(
        pass(f.run(&["missing", "delta", delta, "id.json", "cold"]))
            .lines()
            .collect::<Vec<_>>(),
        cold_names
    );
    assert_eq!(
        warm.encoded_bytes as usize,
        f.get(format!("src/{a_delta}")).len() + f.get(format!("src/{b_delta}")).len()
    );
    assert!(warm.encoded_bytes < 100);
    let installed = pass(f.run(&[
        "recover",
        "delta",
        delta,
        "id.json",
        "src",
        "cold",
        "cold-restored",
    ]));
    assert!(installed.starts_with("received 2 blocks"));
    assert_eq!(f.get("cold-restored"), expected);

    fs::create_dir(f.0.join("incoming")).unwrap();
    f.put(
        format!("incoming/{a_delta}"),
        f.get(format!("src/{a_delta}")),
    );
    fail(
        f.run(&[
            "recover", "delta", delta, "id.json", "incoming", "warm", "restored",
        ]),
        &b_delta,
    );
    assert!(!f.0.join("restored").exists());
    assert_eq!(
        pass(f.run(&["missing", "delta", delta, "id.json", "warm"])).trim(),
        b_delta
    );
    let mut bad = f.get(format!("src/{b_delta}"));
    bad.truncate(bad.len() / 2);
    f.put(format!("incoming/{b_delta}"), bad);
    fail(
        f.run(&["pull", "delta", delta, "id.json", "incoming", "warm"]),
        "invalid delta object",
    );
    assert!(!f.0.join("warm").join(&b_delta).exists());
    let wrong_residual = zstd::bulk::compress(&vec![0; b.len()], 1).unwrap();
    f.put(format!("incoming/{b_delta}"), wrong_residual);
    fail(
        f.run(&["pull", "delta", delta, "id.json", "incoming", "warm"]),
        "invalid delta object",
    );
    assert!(!f.0.join("warm").join(&b_delta).exists());
    f.put(
        format!("incoming/{b_delta}"),
        f.get(format!("src/{b_delta}")),
    );
    pass(f.run(&[
        "recover", "delta", delta, "id.json", "incoming", "warm", "restored",
    ]));
    assert_eq!(f.get("restored"), expected);
    pass(f.run(&["verify", "delta", delta, "id.json", "warm"]));
    pass(f.run(&["read", "delta", delta, "id.json", "warm", "1", "v-block"]));
    assert_eq!(f.get("v-block"), expected[b.len()..]);

    // A later legacy pack can share this store and writes independent objects.
    let v1 = f.pack(&expected, &spans, "independent");
    assert_eq!(
        serde_json::from_slice::<Value>(&f.get("independent")).unwrap()["version"],
        1
    );
    assert!(manifest_block(&f, "independent", 0).get("base").is_none());
    pass(f.run(&[
        "restore",
        "independent",
        &v1,
        "id.json",
        "src",
        "independent-restored",
    ]));
    assert_eq!(f.get("independent-restored"), expected);
}

#[test]
fn delta_selection_falls_back_and_metadata_rejects_unsafe_bases() {
    let f = Fixture::new();
    let spans = [span("k", 4096, "bf16")];
    let base = f.pack(&random_bytes(19, 4096), &spans, "base");
    f.put("input", random_bytes(71, 4096));
    let digest = pass(f.run(&[
        "pack-delta",
        "layout.json",
        "input",
        "src",
        "target",
        "base",
        &base,
    ]));
    assert_eq!(
        serde_json::from_slice::<Value>(&f.get("target")).unwrap()["version"],
        1
    );
    pass(f.run(&["verify", "target", digest.trim(), "id.json", "src"]));
    let mut changed = random_bytes(19, 4096);
    changed[2048] ^= 16;
    f.put("input", changed);
    let delta = pass(f.run(&[
        "pack-delta",
        "layout.json",
        "input",
        "src",
        "delta",
        "base",
        &base,
    ]));
    fail(
        f.run(&[
            "pack-delta",
            "layout.json",
            "input",
            "src",
            "chain",
            "delta",
            delta.trim(),
        ]),
        "independent v1 base",
    );
    let original: Value = serde_json::from_slice(&f.get("delta")).unwrap();
    for base in [json!("../outside"), original["blocks"][0]["digest"].clone()] {
        let mut invalid = original.clone();
        invalid["blocks"][0]["base"] = base;
        let encoded = serde_json::to_vec(&invalid).unwrap();
        f.put("forged", &encoded);
        fail(
            f.run(&["missing", "forged", &hash(&encoded), "id.json", "src"]),
            "invalid or inconsistent checkpoint delta base",
        );
    }
    let mut forged_version = original;
    forged_version["version"] = json!(1);
    let encoded = serde_json::to_vec(&forged_version).unwrap();
    f.put("forged", &encoded);
    fail(
        f.run(&["verify", "forged", &hash(&encoded), "id.json", "src"]),
        "invalid or inconsistent checkpoint delta base",
    );
}

fn manifest_block(f: &Fixture, manifest: &str, index: usize) -> Value {
    serde_json::from_slice::<Value>(&f.get(manifest)).unwrap()["blocks"][index].clone()
}

fn random_bytes(mut seed: u32, length: usize) -> Vec<u8> {
    (0..length)
        .map(|_| {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed as u8
        })
        .collect()
}

#[test]
fn cold_retry_keeps_verified_base_when_delta_has_not_arrived() {
    let f = Fixture::new();
    let original = random_bytes(418, 32_768);
    let base = f.pack(&original, &[span("k", original.len(), "bf16")], "base");
    let mut changed = original;
    changed[127] ^= 128;
    f.put("input", &changed);
    let digest = pass(f.run(&[
        "pack-delta",
        "layout.json",
        "input",
        "src",
        "delta",
        "base",
        &base,
    ]));
    let digest = digest.trim();
    let names = pass(f.run(&["missing", "delta", digest, "id.json", "receiver"]));
    let names: Vec<_> = names.lines().collect();
    let [base_name, delta_name] = names.as_slice() else {
        panic!("expected one base and one delta");
    };
    fs::create_dir(f.0.join("incoming")).unwrap();
    f.put(
        format!("incoming/{base_name}"),
        f.get(format!("src/{base_name}")),
    );
    for receiver in ["pull-store", "recover-store"] {
        let mut args = vec![
            if receiver == "pull-store" {
                "pull"
            } else {
                "recover"
            },
            "delta",
            digest,
            "id.json",
            "incoming",
            receiver,
        ];
        if receiver == "recover-store" {
            args.push("restored");
        }
        fail(f.run(&args), delta_name);
        assert!(!f.0.join("restored").exists());
        assert_eq!(
            pass(f.run(&["missing", "delta", digest, "id.json", receiver])).trim(),
            *delta_name
        );
    }
    fs::remove_file(f.0.join("incoming").join(base_name)).unwrap();
    f.put(
        format!("incoming/{delta_name}"),
        f.get(format!("src/{delta_name}")),
    );
    pass(f.run(&[
        "recover",
        "delta",
        digest,
        "id.json",
        "incoming",
        "recover-store",
        "restored",
    ]));
    assert_eq!(f.get("restored"), changed);
}

#[test]
fn archive_shares_blocks_chooses_an_older_base_and_exports_v1_or_v2() {
    let f = Fixture::new();
    let a = random_bytes(5, 32_768);
    let b = random_bytes(13, 32_768);
    let mut c = a.clone();
    c[17] ^= 64;
    let spans = [span("k", a.len(), "f16")];
    let ha = f.pack(&a, &spans, "a");
    let hb = f.pack(&b, &spans, "b");
    let hc = f.pack(&c, &spans, "c");
    let archive = pass(f.run(&[
        "archive",
        "pack",
        "packed",
        "id.json",
        "first",
        "a",
        &ha,
        "src",
        "second",
        "b",
        &hb,
        "src",
        "edited",
        "c",
        &hc,
        "src",
        "duplicate",
        "c",
        &hc,
        "src",
    ]));
    let archive = archive.trim();
    let independent = pass(f.run(&[
        "archive",
        "pack",
        "independent",
        "id.json",
        "first",
        "a",
        &ha,
        "src",
        "second",
        "b",
        &hb,
        "src",
        "edited",
        "c",
        &hc,
        "src",
        "duplicate",
        "c",
        &hc,
        "src",
        "--independent",
    ]));
    assert_eq!(independent.trim().len(), 64);
    let report: Value =
        serde_json::from_str(&pass(f.run(&["archive", "list", "packed", archive]))).unwrap();
    assert_eq!(report["snapshots"].as_array().unwrap().len(), 4);
    assert_eq!(report["objects"], 3);
    assert_eq!(report["delta_objects"], 1);
    assert!(f.get("packed").len() + 30_000 < f.get("independent").len());
    pass(f.run(&["archive", "verify", "packed", archive]));
    let mut reader =
        qatq::checkpoint::archive::Archive::open(&f.0.join("packed"), archive).unwrap();
    assert_eq!(
        reader.snapshots().collect::<Vec<_>>(),
        [("first", 1), ("second", 1), ("edited", 1), ("duplicate", 1)]
    );
    assert_eq!(reader.read_block("second", 0).unwrap(), b);
    assert_eq!(reader.read_block("duplicate", 0).unwrap(), c);
    assert!(reader.read_block("edited", 1).is_err());
    pass(f.run(&[
        "archive", "restore", "packed", archive, "edited", "restored",
    ]));
    assert_eq!(f.get("restored"), c);

    let compact = pass(f.run(&["archive", "compact", "packed", archive, "trimmed", "edited"]));
    pass(f.run(&[
        "archive",
        "restore",
        "trimmed",
        compact.trim(),
        "edited",
        "only",
    ]));
    assert_eq!(f.get("only"), c);
    assert!(f.get("trimmed").len() < f.get("packed").len());
    fail(
        f.run(&["archive", "compact", "packed", archive, "invalid", "absent"]),
        "unknown",
    );
    assert!(!f.0.join("invalid").exists());

    let portable = pass(f.run(&[
        "archive",
        "export",
        "packed",
        archive,
        "edited",
        "portable",
        "portable.manifest",
    ]));
    assert_eq!(
        portable.trim(),
        hc,
        "ordinary archive export preserves the v1 manifest bytes"
    );
    let warm = pass(f.run(&[
        "archive",
        "export",
        "packed",
        archive,
        "edited",
        "warm",
        "warm.manifest",
        "--with-deltas",
    ]));
    let a_block = manifest_block(&f, "a", 0);
    assert_eq!(
        manifest_block(&f, "warm.manifest", 0)["base"],
        a_block["digest"]
    );
    let base_id = a_block["digest"].as_str().unwrap();
    fs::create_dir(f.0.join("receiver")).unwrap();
    f.put(
        format!("receiver/{base_id}"),
        f.get(format!("warm/{base_id}")),
    );
    let plan: Value = serde_json::from_str(&pass(f.run(&[
        "plan",
        "warm.manifest",
        warm.trim(),
        "id.json",
        "warm",
        "receiver",
    ])))
    .unwrap();
    let requested = plan["objects"].as_array().unwrap();
    assert_eq!(requested.len(), 1);
    assert!(requested[0]["name"].as_str().unwrap().ends_with(".delta"));

    pass(f.run(&[
        "restore",
        "warm.manifest",
        warm.trim(),
        "id.json",
        "warm",
        "warm-restored",
    ]));
    assert_eq!(f.get("warm-restored"), c);
}

#[test]
fn archive_indexes_are_authenticated_and_unrelated_damage_does_not_block_a_read() {
    let f = Fixture::new();
    let original = random_bytes(19, 4096);
    let other = random_bytes(28, 4096);
    let first = f.pack(&original, &[span("k", 4096, "bf16")], "first");
    let second = f.pack(&other, &[span("k", 4096, "bf16")], "second");
    let digest = pass(f.run(&[
        "archive", "pack", "archive", "id.json", "first", "first", &first, "src", "second",
        "second", &second, "src",
    ]));
    let digest = digest.trim();
    fail(
        f.run(&["archive", "list", "archive", &"0".repeat(64)]),
        "SHA-256 mismatch",
    );
    let mut damaged = f.get("archive");
    damaged[20] ^= 1;
    f.put("damaged", &damaged);
    pass(f.run(&[
        "archive",
        "read",
        "damaged",
        digest,
        "second",
        "0",
        "second.raw",
    ]));
    assert_eq!(f.get("second.raw"), other);
    fail(
        f.run(&["archive", "verify", "damaged", digest]),
        "invalid object",
    );
    fail(
        f.run(&[
            "archive",
            "compact",
            "damaged",
            digest,
            "incomplete",
            "first",
        ]),
        "invalid object",
    );
    assert!(!f.0.join("incomplete").exists());
    fail(
        f.run(&["archive", "restore", "damaged", digest, "first", "partial"]),
        "invalid object",
    );
    assert!(!f.0.join("partial").exists());
    f.put("existing", b"keep");
    fail(
        f.run(&["archive", "restore", "archive", digest, "first", "existing"]),
        "publish existing",
    );
    assert_eq!(f.get("existing"), b"keep");

    let mut oversized_footer = f.get("archive");
    let len_offset = oversized_footer.len() - 40;
    oversized_footer[len_offset..len_offset + 8].copy_from_slice(&u64::MAX.to_le_bytes());
    f.put("oversized-footer", oversized_footer);
    fail(
        f.run(&["archive", "list", "oversized-footer", digest]),
        "index exceeds file or size limit",
    );
    let original_len = damaged.len();
    let index_len = u64::from_le_bytes(
        damaged[original_len - 40..original_len - 32]
            .try_into()
            .unwrap(),
    ) as usize;
    let index_offset = original_len - 40 - index_len;
    let mut index: Value =
        serde_json::from_slice(&damaged[index_offset..original_len - 40]).unwrap();
    index["objects"][0]["base"] = json!(1);
    index["objects"][0]["encoded_len"] = json!(4096);
    let forged_index = serde_json::to_vec(&index).unwrap();
    let forged_digest = Sha256::digest(&forged_index);
    let mut forged = damaged[..index_offset].to_vec();
    forged.extend(&forged_index);
    forged.extend((forged_index.len() as u64).to_le_bytes());
    forged.extend(forged_digest);
    f.put("forged", forged);
    fail(
        f.run(&["archive", "list", "forged", &hash(&forged_index)]),
        "invalid checkpoint archive base",
    );
}

#[test]
fn archive_accepts_verified_delta_input_and_rejects_an_incomplete_source() {
    let f = Fixture::new();
    let original = random_bytes(114, 16_384);
    let spans = [span("k", original.len(), "f16")];
    let base = f.pack(&original, &spans, "base");
    let mut changed = original;
    changed[400] ^= 47;
    f.put("input", &changed);
    let delta = pass(f.run(&[
        "pack-delta",
        "layout.json",
        "input",
        "src",
        "delta",
        "base",
        &base,
    ]));
    let delta = delta.trim();
    let archived = pass(f.run(&[
        "archive", "pack", "packed", "id.json", "changed", "delta", delta, "src",
    ]));
    let archived = archived.trim();
    pass(f.run(&[
        "archive", "restore", "packed", archived, "changed", "restored",
    ]));
    assert_eq!(f.get("restored"), changed);
    let object = manifest_block(&f, "delta", 0);
    let base_name = object["base"].as_str().unwrap();
    fs::remove_file(f.0.join("src").join(base_name)).unwrap();
    fail(
        f.run(&[
            "archive",
            "pack",
            "incomplete",
            "id.json",
            "changed",
            "delta",
            delta,
            "src",
        ]),
        "missing or invalid checkpoint object",
    );
    assert!(!f.0.join("incomplete").exists());
}

#[test]
fn adaptive_plan_shares_cold_base_and_uses_verified_partial_inventory() {
    let f = Fixture::new();
    let raw = random_bytes(732, 16384);
    let mut first = raw.clone();
    first[617] ^= 31;
    let mut second = raw.clone();
    second[1511] ^= 88;
    let spans = [
        span("k.0", raw.len(), "bf16"),
        span("v.0", raw.len(), "bf16"),
    ];
    let input = [first, second].concat();
    let base_sha = f.pack(&[raw.clone(), raw.clone()].concat(), &spans, "base");
    let target_sha = f.pack(&input, &spans, "target");
    let base_id = manifest_block(&f, "base", 0)["digest"]
        .as_str()
        .unwrap()
        .to_owned();

    let plan = |receiver, store, manifest, delta_cost| {
        serde_json::from_str::<Value>(&pass(f.run(&[
            "plan-adaptive",
            "target",
            &target_sha,
            "id.json",
            "src",
            receiver,
            store,
            manifest,
            "0",
            delta_cost,
            "base",
            &base_sha,
        ])))
        .unwrap()
    };
    let cold = plan("empty", "selected-cold", "planned-cold", "0");
    let cold_objects = cold["plan"]["objects"].as_array().unwrap();
    assert_eq!(cold_objects.len(), 3);
    assert_eq!(cold_objects[0]["name"], base_id);
    assert!(
        cold_objects[1..]
            .iter()
            .all(|o| o["name"].as_str().unwrap().ends_with(".delta"))
    );
    assert!(cold["plan"]["encoded_bytes"].as_u64().unwrap() < input.len() as u64);
    pass(f.run(&[
        "recover",
        "planned-cold",
        cold["manifest_sha256"].as_str().unwrap(),
        "id.json",
        "selected-cold",
        "empty",
        "restored-cold",
    ]));
    assert_eq!(f.get("restored-cold"), input);

    fs::create_dir(f.0.join("partial")).unwrap();
    let first_id = manifest_block(&f, "target", 0)["digest"]
        .as_str()
        .unwrap()
        .to_owned();
    f.put(
        Path::new("partial").join(&base_id),
        f.get(Path::new("src").join(&base_id)),
    );
    f.put(
        Path::new("partial").join(&first_id),
        f.get(Path::new("src").join(&first_id)),
    );
    let partial = plan("partial", "selected-partial", "planned-partial", "0");
    assert_eq!(partial["plan"]["reusable_blocks"], 1);
    assert_eq!(partial["plan"]["objects"].as_array().unwrap().len(), 1);
    assert!(
        partial["plan"]["objects"][0]["name"]
            .as_str()
            .unwrap()
            .ends_with(".delta")
    );
    pass(f.run(&[
        "recover",
        "planned-partial",
        partial["manifest_sha256"].as_str().unwrap(),
        "id.json",
        "selected-partial",
        "partial",
        "restored-partial",
    ]));
    assert_eq!(f.get("restored-partial"), input);
    let retry = plan("partial", "selected-retry", "planned-retry", "0");
    assert_eq!(retry["plan"]["encoded_bytes"], 0);
    let direct = plan("high-cpu", "selected-direct", "planned-direct", "65536");
    assert!(
        direct["plan"]["objects"]
            .as_array()
            .unwrap()
            .iter()
            .all(|o| !o["name"].as_str().unwrap().ends_with(".delta"))
    );
}

#[test]
fn canonical_layout_shares_objects_and_restores_original_axis_order() {
    let f = Fixture::new();
    let values: Vec<u16> = (0..12).map(|n| (n * 317) ^ 0x8600).collect();
    let canonical: Vec<_> = values.iter().flat_map(|n| n.to_le_bytes()).collect();
    let mut alternate = Vec::new();
    for channel in 0..2 {
        for token in 0..2 {
            for head in 0..3 {
                alternate
                    .extend_from_slice(&values[(token * 3 + head) * 2 + channel].to_be_bytes());
            }
        }
    }
    let mut rule = span("key", canonical.len(), "bf16");
    rule["token_count"] = json!(2);
    let digest = f.pack(&canonical, &[rule], "canonical.pack");
    f.put(
        "source-map.json",
        json!({"version":1,"layout_sha256":hash(&f.get("layout.json")),"blocks":[{"shape":[2,3,2],"order":[2,0,1],"big_endian":true}]})
            .to_string(),
    );
    f.put("physical", &alternate);
    pass(f.run(&[
        "layout",
        "normalize",
        "layout.json",
        "source-map.json",
        "physical",
        "normalized",
    ]));
    assert_eq!(f.get("normalized"), canonical);
    assert_eq!(
        pass(f.run(&["pack", "layout.json", "normalized", "src", "converted.pack"])).trim(),
        digest
    );
    pass(f.run(&[
        "layout",
        "denormalize",
        "layout.json",
        "source-map.json",
        "normalized",
        "repacked",
    ]));
    assert_eq!(f.get("repacked"), alternate);
    f.put(
        "bad-map.json",
        json!({"version":1,"layout_sha256":hash(&f.get("layout.json")),"blocks":[{"shape":[2,3,2],"order":[0,0,2]}]}).to_string(),
    );
    fail(
        f.run(&[
            "layout",
            "normalize",
            "layout.json",
            "bad-map.json",
            "physical",
            "bad-output",
        ]),
        "permutation",
    );
    assert!(!f.0.join("bad-output").exists());

    let mut mismatched_map: Value = serde_json::from_slice(&f.get("source-map.json")).unwrap();
    mismatched_map["layout_sha256"] = json!("01".repeat(32));
    f.put("mismatched-map.json", mismatched_map.to_string());
    fail(
        f.run(&[
            "layout",
            "denormalize",
            "layout.json",
            "mismatched-map.json",
            "normalized",
            "bad-output",
        ]),
        "layout map SHA-256",
    );
    assert!(!f.0.join("bad-output").exists());
}

#[test]
fn native_codec_preserves_every_bit_pattern_and_rejects_invalid_payloads() {
    let f = Fixture::new();
    let all: Vec<_> = (0..=u16::MAX).flat_map(u16::to_le_bytes).collect();
    for kind in ["f16", "bf16"] {
        let repeated = all.repeat(2);
        f.put("native-input", &repeated);
        let packed = format!("{kind}.packed");
        let decoded = format!("{kind}.decoded");
        pass(f.run(&["native", "encode", kind, "native-input", &packed]));
        pass(f.run(&["native", "decode", &packed, &decoded]));
        assert_eq!(f.get(decoded), repeated);
        let mut invalid = f.get(packed);
        invalid[14] ^= 1;
        f.put("broken", invalid);
        fail(
            f.run(&["native", "decode", "broken", "must-not-exist"]),
            "digest",
        );
        assert!(!f.0.join("must-not-exist").exists());
    }
    let random = random_bytes(519, 8192);
    let varied_residual = random
        .iter()
        .flat_map(|&byte| {
            ((127_u16 << 7) | u16::from(byte & 0x7f) | (u16::from(byte & 0x80) << 8)).to_le_bytes()
        })
        .collect::<Vec<_>>();
    f.put("residual-input", &varied_residual);
    pass(f.run(&[
        "native",
        "encode",
        "bf16",
        "residual-input",
        "residual-packed",
    ]));
    assert_eq!(f.get("residual-packed")[9], 2);
    pass(f.run(&["native", "decode", "residual-packed", "residual-output"]));
    assert_eq!(f.get("residual-output"), varied_residual);

    f.put("small", [0x0f, 0xff]);
    pass(f.run(&["native", "encode", "f16", "small", "raw-envelope"]));
    assert_eq!(f.get("raw-envelope")[9], 0);
    let mut trailing = f.get("residual-packed");
    trailing.push(0);
    f.put("native-trailing", trailing);
    fail(
        f.run(&["native", "decode", "native-trailing", "must-not-exist"]),
        "Zstd frame",
    );
    let mut wrong_len = f.get("raw-envelope");
    wrong_len[10..14].copy_from_slice(&u32::MAX.to_le_bytes());
    f.put("invalid-length", wrong_len);
    fail(
        f.run(&["native", "decode", "invalid-length", "must-not-exist"]),
        "length",
    );
}

#[test]
fn native_subblocks_verify_partial_reads_and_publish_atomically() {
    use qatq::checkpoint::native::SubblockReader;

    struct RejectCombined {
        source: TraceRead,
        rejected: std::ops::Range<usize>,
    }

    impl qatq::checkpoint::archive::RangeRead for RejectCombined {
        fn read_exact_at(&mut self, offset: u64, dest: &mut [u8]) -> std::io::Result<()> {
            self.source.read_exact_at(offset, dest)?;
            if offset as usize == self.rejected.start && dest.len() == self.rejected.len() {
                return Err(std::io::ErrorKind::UnexpectedEof.into());
            }
            Ok(())
        }
    }

    let f = Fixture::new();
    let all: Vec<_> = (0..=u16::MAX).flat_map(u16::to_le_bytes).collect();
    for kind in ["f16", "bf16"] {
        f.put("subblock-input", &all);
        let packed = format!("{kind}.subblocks");
        let decoded = format!("{kind}.raw");
        let root = pass(f.run(&[
            "native",
            "encode",
            kind,
            "subblock-input",
            &packed,
            "--sub-blocks",
        ]));
        pass(f.run(&["native", "decode", &packed, &decoded]));
        assert_eq!(f.get(decoded), all);
        let encoded = f.get(&packed);
        let trace = Default::default();
        let mut reader = SubblockReader::open(
            TraceRead {
                bytes: encoded.clone(),
                reads: std::rc::Rc::clone(&trace),
            },
            encoded.len() as u64,
            root.trim(),
        )
        .unwrap();
        assert_eq!(reader.read_values(8190..8194).unwrap(), all[16380..16388]);
        assert_eq!(trace.borrow().len(), 3); // header, directory, one combined payload
        assert!(reader.read_values(65535..65537).is_err());
        trace.borrow_mut().clear();
        assert_eq!(reader.read_values(0..65536).unwrap(), all);
        let reads = trace.borrow();
        assert_eq!(reads.len(), 2); // two batches of 64 KiB raw data
        assert_eq!(reads[0].end, reads[1].start);
        assert_eq!(reads[1].end, encoded.len());
        assert!(reads.iter().all(|range| range.len() <= 64 * 1024));
        let retry_trace = Default::default();
        let mut retry = SubblockReader::open(
            RejectCombined {
                source: TraceRead {
                    bytes: encoded.clone(),
                    reads: std::rc::Rc::clone(&retry_trace),
                },
                rejected: reads[0].clone(),
            },
            encoded.len() as u64,
            root.trim(),
        )
        .unwrap();
        assert_eq!(retry.read_values(0..65536).unwrap(), all);
        assert_eq!(retry_trace.borrow().len(), 11); // metadata, failed batch, 8 precise reads

        let mut bad_directory = encoded.clone();
        bad_directory[47] ^= 1;
        f.put("bad-directory", bad_directory);
        fail(
            f.run(&[
                "native",
                "range",
                "bad-directory",
                root.trim(),
                "0",
                "3",
                "absent",
            ]),
            "directory digest mismatch",
        );
        fail(
            f.run(&[
                "native",
                "range",
                &packed,
                &"ab".repeat(32),
                "0",
                "3",
                "absent",
            ]),
            "directory digest mismatch",
        );
        let mut bad_tail = encoded.clone();
        *bad_tail.last_mut().unwrap() ^= 1;
        f.put("bad-tail", bad_tail);
        f.put("existing", b"previous output");
        for destination in ["absent", "existing"] {
            let failure = f.run(&["native", "decode", "bad-tail", destination]);
            assert!(!failure.status.success());
            let failure = f.run(&[
                "native",
                "range",
                "bad-tail",
                root.trim(),
                "0",
                "65536",
                destination,
            ]);
            assert!(!failure.status.success());
        }
        let selected = format!("{kind}.slice");
        pass(f.run(&[
            "native",
            "range",
            "bad-tail",
            root.trim(),
            "17",
            "65",
            &selected,
        ]));
        assert_eq!(f.get(selected), all[34..130]);
        assert!(!f.0.join("absent").exists());
        assert_eq!(f.get("existing"), b"previous output");
        assert!(!fs::read_dir(&f.0).unwrap().any(|file| {
            file.unwrap()
                .file_name()
                .to_string_lossy()
                .contains(".tmp.")
        }));
    }
}

struct TraceRead {
    bytes: Vec<u8>,
    reads: std::rc::Rc<std::cell::RefCell<Vec<std::ops::Range<usize>>>>,
}

#[test]
fn native_export_and_parallel_decode_preserve_exact_values_and_atomic_failure() {
    let raw: Vec<_> = (0..=u16::MAX)
        .chain(0..=u16::MAX)
        .chain(0..=u16::MAX)
        .flat_map(u16::to_le_bytes)
        .collect();
    for dtype in ["f16", "bf16"] {
        for flag in [
            "--sub-blocks",
            "--indexed-sub-blocks",
            "--dense-indexed-sub-blocks",
        ] {
            let f = Fixture::new();
            f.put("tensor.raw", &raw);
            let root = pass(f.run(&["native", "encode", dtype, "tensor.raw", "source", flag]));
            pass(f.run(&["native", "decode", "source", "restore", "--jobs", "16"]));
            assert_eq!(f.get("restore"), raw);
            let slice_root = pass(f.run(&[
                "native",
                "export",
                "source",
                root.trim(),
                "11",
                "190001",
                "export",
            ]));
            let slice = &raw[22..380002];
            pass(f.run(&["native", "decode", "export", "slice.raw", "--jobs", "4"]));
            assert_eq!(f.get("slice.raw"), slice);
            let nested_root = pass(f.run(&[
                "native",
                "export",
                "export",
                slice_root.trim(),
                "3",
                "17000",
                "nested",
            ]));
            pass(f.run(&[
                "native",
                "range",
                "nested",
                nested_root.trim(),
                "8180",
                "8220",
                "nested.raw",
            ]));
            assert_eq!(f.get("nested.raw"), slice[2 * 8183..2 * 8223]);
            fail(
                f.run(&["native", "decode", "source", "absent", "--jobs", "17"]),
                "must be between",
            );
            let mut corrupt = f.get("export");
            *corrupt.last_mut().unwrap() ^= 1;
            f.put("bad", corrupt);
            f.put("sentinel", b"unchanged");
            for destination in ["sentinel", "absent"] {
                fail(
                    f.run(&["native", "decode", "bad", destination, "--jobs", "4"]),
                    "payload digest mismatch",
                );
                fail(
                    f.run(&[
                        "native",
                        "export",
                        "bad",
                        slice_root.trim(),
                        "0",
                        "189990",
                        destination,
                    ]),
                    "payload digest mismatch",
                );
            }
            assert_eq!(f.get("sentinel"), b"unchanged");
            assert!(!f.0.join("absent").exists());
            assert!(
                !fs::read_dir(&f.0).unwrap().any(|f| f
                    .unwrap()
                    .file_name()
                    .to_string_lossy()
                    .contains(".tmp."))
            );
        }
    }
}

impl qatq::checkpoint::archive::RangeRead for TraceRead {
    fn read_exact_at(&mut self, offset: u64, destination: &mut [u8]) -> std::io::Result<()> {
        let start = usize::try_from(offset).unwrap();
        let range = start..start + destination.len();
        self.reads.borrow_mut().push(range.clone());
        let bytes = self
            .bytes
            .get(range)
            .ok_or(std::io::ErrorKind::UnexpectedEof)?;
        destination.copy_from_slice(bytes);
        Ok(())
    }
}

#[test]
fn authenticated_range_read_fetches_one_index_page_and_one_payload() {
    use qatq::checkpoint::archive::RangeArchive;
    let f = Fixture::new();
    let data: Vec<_> = (1..=130).flat_map(|i| random_bytes(i, 128)).collect();
    let spans: Vec<_> = (0..130)
        .map(|i| span(&format!("k.{i}"), 128, "bytes"))
        .collect();
    let sha = f.pack(&data, &spans, "m");
    let index = pass(f.run(&[
        "archive", "pack", "archive", "id.json", "snapshot", "m", &sha, "src",
    ]));
    let root = pass(f.run(&["archive", "index", "archive", index.trim(), "ranges"]));
    let archive_bytes = f.get("archive");
    let index_bytes = f.get("ranges");
    let a_reads = Default::default();
    let i_reads = Default::default();
    let mut archive = RangeArchive::open(
        TraceRead {
            bytes: index_bytes.clone(),
            reads: std::rc::Rc::clone(&i_reads),
        },
        index_bytes.len() as u64,
        TraceRead {
            bytes: archive_bytes.clone(),
            reads: std::rc::Rc::clone(&a_reads),
        },
        archive_bytes.len() as u64,
        root.trim(),
    )
    .unwrap();
    assert_eq!(
        archive.read_block("snapshot", 72).unwrap(),
        data[72 * 128..73 * 128]
    );
    assert_eq!(i_reads.borrow().len(), 4); // header, footer, root, one page
    assert_eq!(a_reads.borrow().len(), 2); // header and payload
    assert_eq!(
        archive.read_block("snapshot", 73).unwrap(),
        data[73 * 128..74 * 128]
    );
    assert_eq!(i_reads.borrow().len(), 4); // reuse the verified index page
    let page = i_reads.borrow().last().unwrap().start;
    for block in [0, 129, 72, 0, 129] {
        assert_eq!(
            archive.read_block("snapshot", block).unwrap(),
            data[block * 128..(block + 1) * 128]
        );
    }
    assert_eq!(i_reads.borrow().len(), 6); // only the two newly encountered pages

    let mut corrupt = index_bytes;
    corrupt[page] ^= 1;
    f.put("corrupt-pages", corrupt);
    fail(
        f.run(&[
            "archive",
            "range",
            "archive",
            "corrupt-pages",
            root.trim(),
            "snapshot",
            "72",
            "73",
            "bad-output",
        ]),
        "range digest mismatch",
    );
    assert!(!f.0.join("bad-output").exists());
}

#[derive(Clone, Copy)]
enum BatchFault {
    None,
    Short,
    Corrupt,
}

struct BatchReader {
    source: TraceRead,
    fault: BatchFault,
}

impl qatq::checkpoint::archive::RangeRead for BatchReader {
    fn read_exact_at(&mut self, offset: u64, dest: &mut [u8]) -> std::io::Result<()> {
        self.source.read_exact_at(offset, dest)?;
        if dest.len() > 1025 {
            match self.fault {
                BatchFault::None => {}
                BatchFault::Short => return Err(std::io::ErrorKind::UnexpectedEof.into()),
                BatchFault::Corrupt => dest[1] ^= 1,
            }
        }
        Ok(())
    }
}

#[test]
fn range_reuses_verified_objects_across_windows_and_pages() {
    use qatq::checkpoint::archive::RangeArchive;

    let f = Fixture::new();
    let shared = random_bytes(201, 1024);
    let spans: Vec<_> = (0..70)
        .map(|i| span(&format!("layer.{i}"), 1024, "bytes"))
        .collect();
    let data: Vec<_> = (0..70)
        .flat_map(|i| match i {
            0 | 9 | 17 | 32 | 47 | 64 => shared.clone(),
            _ => random_bytes(i + 1, 1024),
        })
        .collect();
    let digest = f.pack(&data, &spans, "manifest");
    let archive_sha = pass(f.run(&[
        "archive", "pack", "archive", "id.json", "snapshot", "manifest", &digest, "src",
    ]));
    let root = pass(f.run(&["archive", "index", "archive", archive_sha.trim(), "ranges"]));
    let index = f.get("ranges");
    let archive = f.get("archive");
    let trace = Default::default();
    let mut reader = RangeArchive::open(
        TraceRead {
            bytes: index.clone(),
            reads: Default::default(),
        },
        index.len() as u64,
        TraceRead {
            bytes: archive.clone(),
            reads: std::rc::Rc::clone(&trace),
        },
        archive.len() as u64,
        root.trim(),
    )
    .unwrap();
    assert_eq!(&archive[9..1033], &shared); // first encoded object starts at byte 8
    reader
        .restore_range("snapshot", 0..70, &f.0.join("repeated"))
        .unwrap();
    assert_eq!(f.get("repeated"), data);
    assert_eq!(
        trace
            .borrow()
            .iter()
            .filter(|range| range.contains(&8))
            .count(),
        1
    );
}

#[test]
fn range_repair_reuses_members_from_an_earlier_window() {
    use qatq::checkpoint::archive::RangeArchive;

    let f = Fixture::new();
    let objects: Vec<_> = (1..=16).map(|i| random_bytes(i, 1024)).collect();
    let spans: Vec<_> = (0..16)
        .map(|i| span(&format!("layer.{i}"), 1024, "bytes"))
        .collect();
    let first = f.pack(&objects.concat(), &spans, "first");
    let order = [0, 1, 2, 3, 4, 5, 6, 8, 7, 9, 10, 11, 12, 13, 14, 15];
    let shuffled: Vec<_> = order.into_iter().flat_map(|i| objects[i].clone()).collect();
    let second = f.pack(&shuffled, &spans, "second");
    let sha = pass(f.run(&[
        "archive",
        "pack",
        "archive",
        "id.json",
        "a",
        "first",
        &first,
        "src",
        "b",
        "second",
        &second,
        "src",
        "--independent",
    ]));
    let root = pass(f.run(&[
        "archive",
        "index",
        "archive",
        sha.trim(),
        "ranges",
        "--parity-bytes",
        "2050",
    ]));
    let index = f.get("ranges");
    let mut encoded = f.get("archive");
    let bad = 8 + 7 * 1025;
    assert_eq!(&encoded[bad + 1..bad + 1025], &objects[7]);
    encoded[bad + 1] ^= 1;
    let trace = Default::default();
    let mut reader = RangeArchive::open(
        TraceRead {
            bytes: index.clone(),
            reads: Default::default(),
        },
        index.len() as u64,
        BatchReader {
            source: TraceRead {
                bytes: encoded.clone(),
                reads: std::rc::Rc::clone(&trace),
            },
            fault: BatchFault::Short,
        },
        encoded.len() as u64,
        root.trim(),
    )
    .unwrap();
    reader
        .restore_range("b", 0..16, &f.0.join("recovered"))
        .unwrap();
    assert_eq!(f.get("recovered"), shuffled);
    assert_eq!(
        trace
            .borrow()
            .iter()
            .filter(|r| r.len() == 1025 && r.start < bad)
            .count(),
        7,
        "earlier verified stripe siblings each need only one exact request"
    );
}

#[test]
fn archive_reports_and_repairs_bursts_with_opt_in_spread_parity() {
    use qatq::checkpoint::archive::RangeArchive;

    let f = Fixture::new();
    let data: Vec<_> = (1..=32).flat_map(|i| random_bytes(i, 1024)).collect();
    let spans: Vec<_> = (0..32)
        .map(|i| {
            let mut rule = span("kv", 1024, "bytes");
            rule["first_token"] = json!(i);
            rule
        })
        .collect();
    let digest = f.pack(&data, &spans, "manifest");
    let sha = pass(f.run(&[
        "archive", "pack", "archive", "id.json", "snapshot", "manifest", &digest, "src",
    ]));
    let local = pass(f.run(&[
        "archive",
        "index",
        "archive",
        sha.trim(),
        "local",
        "--parity-bytes",
        "4100",
    ]));
    let spread = pass(f.run(&[
        "archive",
        "index",
        "archive",
        sha.trim(),
        "spread",
        "--parity-layout",
        "spread",
        "--parity-bytes",
        "4100",
    ]));
    let unprotected = pass(f.run(&["archive", "index", "archive", sha.trim(), "plain"]));
    let report = |name, root, selection: &[&str]| {
        let mut args = vec![
            "archive",
            "recovery-report",
            "archive",
            name,
            root,
            "snapshot",
            "4",
        ];
        args.extend_from_slice(selection);
        serde_json::from_str::<Value>(&pass(f.run(&args))).unwrap()
    };
    let mut encoded = f.get("archive");
    for sidecar in ["local", "spread"] {
        let bytes = f.get(sidecar);
        let len = u64::from_le_bytes(bytes[bytes.len() - 8..].try_into().unwrap()) as usize;
        let root: Value =
            serde_json::from_slice(&bytes[bytes.len() - 8 - len..bytes.len() - 8]).unwrap();
        let parity: u64 = root["repair"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| {
                let start = r["offset"].as_u64().unwrap() as usize;
                let end = start + r["len"].as_u64().unwrap() as usize;
                let stripe: Value = serde_json::from_slice(&bytes[start..end]).unwrap();
                stripe["parity"]["len"].as_u64().unwrap()
            })
            .sum();
        assert_eq!(parity, 4100);
    }
    assert_eq!(
        report("local", local.trim(), &[])["guaranteed_gap_bytes"],
        1
    );
    let spread_report = report("spread", spread.trim(), &["kv", "0", "32"]);
    assert_eq!(spread_report["protected_dependencies"], 32);
    assert_eq!(spread_report["unrecoverable_starts"], 0);
    assert_eq!(spread_report["guaranteed_gap_bytes"], 3076);
    assert_eq!(
        report("plain", unprotected.trim(), &["0", "1"])["guaranteed_gap_bytes"],
        0
    );
    let index = f.get("spread");
    let trace = Default::default();
    let mut reader = RangeArchive::open(
        TraceRead {
            bytes: index.clone(),
            reads: Default::default(),
        },
        index.len() as u64,
        TraceRead {
            bytes: encoded.clone(),
            reads: std::rc::Rc::clone(&trace),
        },
        encoded.len() as u64,
        spread.trim(),
    )
    .unwrap();
    assert_eq!(
        reader
            .recovery_report("snapshot", None, 4)
            .unwrap()
            .unrecoverable_starts,
        0
    );
    assert_eq!(trace.borrow().len(), 1); // report reads no archive payload
    assert_eq!(trace.borrow()[0], 0..8);
    assert!(reader.recovery_report("snapshot", None, 0).is_err());

    encoded[8 + 1024..8 + 1028]
        .iter_mut()
        .for_each(|byte| *byte ^= 1);
    f.put("damaged", &encoded);
    let restore = |name, root, output| {
        f.run(&[
            "archive", "range", "damaged", name, root, "snapshot", "0", "32", output,
        ])
    };
    fail(
        restore("local", local.trim(), "failed"),
        "range digest mismatch",
    );
    assert!(!f.0.join("failed").exists());
    pass(restore("spread", spread.trim(), "recovered"));
    assert_eq!(f.get("recovered"), data);

    let gap = &spread_report["shortest_failure"]["gap"];
    let mut encoded = f.get("archive");
    let start = gap["start"].as_u64().unwrap() as usize;
    let end = gap["end"].as_u64().unwrap() as usize;
    encoded[start..end].iter_mut().for_each(|byte| *byte ^= 1);
    f.put("damaged", encoded);
    f.put("existing", b"verified");
    fail(
        restore("spread", spread.trim(), "failed"),
        "range digest mismatch",
    );
    fail(
        restore("spread", spread.trim(), "existing"),
        "range digest mismatch",
    );
    assert!(!f.0.join("failed").exists());
    assert_eq!(f.get("existing"), b"verified");
    assert!(!fs::read_dir(&f.0).unwrap().any(|file| {
        file.unwrap()
            .file_name()
            .to_string_lossy()
            .contains(".tmp.")
    }));
}

#[test]
fn range_reads_coalesce_and_retry_only_selected_objects() {
    use qatq::checkpoint::archive::RangeArchive;
    let f = Fixture::new();
    let data: Vec<_> = (1..=24).flat_map(|i| random_bytes(i, 1024)).collect();
    let spans: Vec<_> = (0..24)
        .map(|i| span(&format!("layer.{i}"), 1024, "bytes"))
        .collect();
    let digest = f.pack(&data, &spans, "manifest");
    let index = pass(f.run(&[
        "archive", "pack", "archive", "id.json", "snapshot", "manifest", &digest, "src",
    ]));
    let root = pass(f.run(&["archive", "index", "archive", index.trim(), "ranges"]));
    let index = f.get("ranges");
    let encoded = f.get("archive");

    let cases = [
        ("coalesced", BatchFault::None, 2),
        ("short", BatchFault::Short, 10),
        ("bad-bytes", BatchFault::Corrupt, 3),
    ];
    for (output, fault, expected_reads) in cases {
        let trace = Default::default();
        let mut archive = RangeArchive::open(
            TraceRead {
                bytes: index.clone(),
                reads: Default::default(),
            },
            index.len() as u64,
            BatchReader {
                source: TraceRead {
                    bytes: encoded.clone(),
                    reads: std::rc::Rc::clone(&trace),
                },
                fault,
            },
            encoded.len() as u64,
            root.trim(),
        )
        .unwrap();
        archive
            .restore_range("snapshot", 0..8, &f.0.join(output))
            .unwrap();
        assert_eq!(f.get(output), data[..8 * 1024]);
        let reads = trace.borrow();
        assert_eq!(reads.len(), expected_reads, "{output}: {reads:?}");
        assert_eq!(reads[1], 8..8 + 8 * 1025);
        assert!(
            reads[2..]
                .iter()
                .all(|range| range.start >= 8 && range.end <= reads[1].end)
        );
    }

    let trace = Default::default();
    let mut reader = RangeArchive::open(
        TraceRead {
            bytes: index.clone(),
            reads: Default::default(),
        },
        index.len() as u64,
        BatchReader {
            source: TraceRead {
                bytes: encoded.clone(),
                reads: std::rc::Rc::clone(&trace),
            },
            fault: BatchFault::Short,
        },
        encoded.len() as u64,
        root.trim(),
    )
    .unwrap();
    for output in ["fallback-first", "fallback-next"] {
        trace.borrow_mut().clear();
        reader
            .restore_range("snapshot", 0..24, &f.0.join(output))
            .unwrap();
        assert_eq!(f.get(output), data);
        let reads = trace.borrow();
        assert_eq!(reads.len(), 26);
        assert_eq!(reads.iter().filter(|range| range.len() > 1025).count(), 2);
    }

    let mut damaged = encoded;
    damaged[9 + 7 * 1025] ^= 1;
    let mut archive = RangeArchive::open(
        TraceRead {
            bytes: index.clone(),
            reads: Default::default(),
        },
        index.len() as u64,
        TraceRead {
            bytes: damaged.clone(),
            reads: Default::default(),
        },
        damaged.len() as u64,
        root.trim(),
    )
    .unwrap();
    assert!(
        archive
            .restore_range("snapshot", 0..8, &f.0.join("must-not-exist"))
            .is_err()
    );
    assert!(!f.0.join("must-not-exist").exists());
}

#[test]
fn tensor_ranges_bound_extra_reads_and_ignore_damage_in_gaps() {
    use qatq::checkpoint::archive::RangeArchive;
    for (gap, expected_reads) in [(16, 2), (8192, 3)] {
        let f = Fixture::new();
        let first = random_bytes(431, 1024);
        let last = random_bytes(632, 1024);
        let data = [first.clone(), random_bytes(884, gap), last.clone()].concat();
        let mut tail = span("key", 1024, "bytes");
        tail["first_token"] = json!(1);
        let spans = [span("key", 1024, "bytes"), span("gap", gap, "bytes"), tail];
        let manifest = f.pack(&data, &spans, "manifest");
        let index = pass(f.run(&[
            "archive", "pack", "archive", "id.json", "snapshot", "manifest", &manifest, "src",
        ]));
        let root = pass(f.run(&["archive", "index", "archive", index.trim(), "ranges"]));
        let index = f.get("ranges");
        let mut archive = f.get("archive");
        archive[8 + 1025 + 1] ^= 1;
        let archive_len = archive.len() as u64;
        let trace = Default::default();
        let mut reader = RangeArchive::open(
            TraceRead {
                bytes: index.clone(),
                reads: Default::default(),
            },
            index.len() as u64,
            TraceRead {
                bytes: archive,
                reads: std::rc::Rc::clone(&trace),
            },
            archive_len,
            root.trim(),
        )
        .unwrap();
        reader
            .restore_tensor_range("snapshot", "key", 0..2, &f.0.join("result"))
            .unwrap();
        assert_eq!(f.get("result"), [first, last].concat());
        let reads = trace.borrow();
        assert_eq!(reads.len(), expected_reads);
        let expected_bytes = 8 + 2 * 1025 + if gap == 16 { gap + 1 } else { 0 };
        assert_eq!(
            reads.iter().map(std::ops::Range::len).sum::<usize>(),
            expected_bytes
        );
    }
}

#[test]
fn range_reads_cache_alternating_verified_delta_bases() {
    use qatq::checkpoint::archive::RangeArchive;
    let f = Fixture::new();
    let block_len = 8192;
    let a = random_bytes(451, block_len);
    let b = random_bytes(652, block_len);
    let base = [a.clone(), b.clone(), a, b].concat();
    let mut changed = base.clone();
    for (block, bytes) in changed.chunks_exact_mut(block_len).enumerate() {
        bytes[8 + block] ^= 0x55;
    }
    let spans: Vec<_> = (0..4)
        .map(|i| span(&format!("layer.{i}"), block_len, "bytes"))
        .collect();
    let base_sha = f.pack(&base, &spans, "base");
    let target_sha = f.pack(&changed, &spans, "target");
    let index = pass(f.run(&[
        "archive",
        "pack",
        "archive",
        "id.json",
        "previous",
        "base",
        &base_sha,
        "src",
        "edited",
        "target",
        &target_sha,
        "src",
    ]));
    let root = pass(f.run(&["archive", "index", "archive", index.trim(), "ranges"]));
    let index = f.get("ranges");
    let archive = f.get("archive");
    let trace = Default::default();
    let mut reader = RangeArchive::open(
        TraceRead {
            bytes: index.clone(),
            reads: Default::default(),
        },
        index.len() as u64,
        TraceRead {
            bytes: archive.clone(),
            reads: std::rc::Rc::clone(&trace),
        },
        archive.len() as u64,
        root.trim(),
    )
    .unwrap();
    for (block, expected) in changed.chunks_exact(block_len).enumerate() {
        assert_eq!(reader.read_block("edited", block).unwrap(), expected);
    }
    let reads = trace.borrow();
    assert_eq!(
        reads.len(),
        7,
        "archive header, two independent bases and four deltas"
    );
    assert_eq!(
        reads
            .iter()
            .filter(|range| range.len() == block_len + 1)
            .count(),
        2
    );
}

#[test]
fn range_repair_recovers_damaged_delta_base_and_fails_closed_beyond_budget() {
    let f = Fixture::new();
    let base = random_bytes(27, 16384);
    let mut changed = base.clone();
    changed[8192] ^= 7;
    let peer = random_bytes(111, base.len());
    let layout = [
        span("k.0", base.len(), "bf16"),
        span("k.1", peer.len(), "bf16"),
    ];
    let base_sha = f.pack(&[base.clone(), peer.clone()].concat(), &layout, "base");
    let target_sha = f.pack(&[changed.clone(), peer.clone()].concat(), &layout, "target");
    let index = pass(f.run(&[
        "archive",
        "pack",
        "arc",
        "id.json",
        "base",
        "base",
        &base_sha,
        "src",
        "edit",
        "target",
        &target_sha,
        "src",
    ]));
    let show: Value =
        serde_json::from_str(&pass(f.run(&["archive", "list", "arc", index.trim()]))).unwrap();
    assert_eq!(show["delta_objects"], 1);
    let root = pass(f.run(&[
        "archive",
        "index",
        "arc",
        index.trim(),
        "repair",
        "--parity-bytes",
        "20000",
    ]));
    let mut archive = f.get("arc");
    let index_len = u64::from_le_bytes(
        archive[archive.len() - 40..archive.len() - 32]
            .try_into()
            .unwrap(),
    ) as usize;
    let raw_index: Value =
        serde_json::from_slice(&archive[archive.len() - 40 - index_len..archive.len() - 40])
            .unwrap();
    archive[8] ^= 0x10;
    f.put("broken-base", &archive);
    pass(f.run(&[
        "archive",
        "range",
        "broken-base",
        "repair",
        root.trim(),
        "edit",
        "0",
        "2",
        "repaired",
    ]));
    assert_eq!(f.get("repaired"), [changed, peer].concat());
    let peer_offset = raw_index["objects"][1]["offset"].as_u64().unwrap() as usize;
    archive[peer_offset] ^= 0x10;
    f.put("two-damaged", archive);
    fail(
        f.run(&[
            "archive",
            "range",
            "two-damaged",
            "repair",
            root.trim(),
            "edit",
            "0",
            "1",
            "bad-output",
        ]),
        "range digest mismatch",
    );
    assert!(!f.0.join("bad-output").exists());
}

#[test]
fn range_repair_reuses_verified_window_bytes_and_batches_missing_siblings() {
    use qatq::checkpoint::archive::RangeArchive;

    let f = Fixture::new();
    let data: Vec<_> = (1..=8).flat_map(|i| random_bytes(i, 1024)).collect();
    let spans: Vec<_> = (0..8)
        .map(|i| span(&format!("layer.{i}"), 1024, "bytes"))
        .collect();
    let digest = f.pack(&data, &spans, "manifest");
    let index = pass(f.run(&[
        "archive", "pack", "archive", "id.json", "snapshot", "manifest", &digest, "src",
    ]));
    let root = pass(f.run(&[
        "archive",
        "index",
        "archive",
        index.trim(),
        "ranges",
        "--parity-bytes",
        "2048",
    ]));
    let index = f.get("ranges");
    let mut encoded = f.get("archive");
    assert_eq!(&encoded[9..9 + 1024], &data[..1024]);
    encoded[9] ^= 1;
    let open = |encoded: &[u8], fault| {
        let trace = Default::default();
        let reader = RangeArchive::open(
            TraceRead {
                bytes: index.clone(),
                reads: Default::default(),
            },
            index.len() as u64,
            BatchReader {
                source: TraceRead {
                    bytes: encoded.to_vec(),
                    reads: std::rc::Rc::clone(&trace),
                },
                fault,
            },
            encoded.len() as u64,
            root.trim(),
        )
        .unwrap();
        (reader, trace)
    };

    let (mut reader, trace) = open(&encoded, BatchFault::None);
    reader
        .restore_range("snapshot", 0..8, &f.0.join("buffered"))
        .unwrap();
    assert_eq!(f.get("buffered"), data);
    assert_eq!(&*trace.borrow(), &[0..8, 8..8 + 8 * 1025, 8..8 + 1025]);

    for (fault, extra_reads) in [
        (BatchFault::None, 0),
        (BatchFault::Corrupt, 1),
        (BatchFault::Short, 7),
    ] {
        let (mut reader, trace) = open(&encoded, fault);
        assert_eq!(reader.read_block("snapshot", 0).unwrap(), data[..1024]);
        let reads = trace.borrow();
        assert_eq!(reads.len(), 3 + extra_reads, "{reads:?}");
        assert_eq!(reads[2], 8 + 1025..8 + 8 * 1025);
    }

    let mut late_damage = encoded.clone();
    late_damage[9] ^= 1;
    late_damage[9 + 7 * 1025] ^= 1;
    let (mut reader, trace) = open(&late_damage, BatchFault::Short);
    reader
        .restore_range("snapshot", 0..8, &f.0.join("exact-buffered"))
        .unwrap();
    assert_eq!(f.get("exact-buffered"), data);
    assert_eq!(trace.borrow().len(), 10); // header, rejected batch and eight exact reads

    encoded[9 + 1025] ^= 1;
    let (mut reader, _) = open(&encoded, BatchFault::None);
    assert!(
        reader
            .restore_range("snapshot", 0..8, &f.0.join("incomplete"))
            .is_err()
    );
    assert!(!f.0.join("incomplete").exists());
}

#[test]
fn archive_token_range_fetches_only_intersecting_tensor_pages() {
    use qatq::checkpoint::archive::RangeArchive;
    let f = Fixture::new();
    let data: Vec<_> = (1..=130).flat_map(|i| random_bytes(i, 32)).collect();
    let spans: Vec<_> = (0..130)
        .map(|i| {
            let mut rule = span("k.0", 32, "bf16");
            rule["first_token"] = json!(i * 2);
            rule["token_count"] = json!(2);
            rule
        })
        .collect();
    let sha = f.pack(&data, &spans, "m");
    let index = pass(f.run(&[
        "archive",
        "pack",
        "archive",
        "id.json",
        "snapshot",
        "m",
        &sha,
        "src",
        "--independent",
    ]));
    let root = pass(f.run(&["archive", "index", "archive", index.trim(), "ranges"]));
    let archive_bytes = f.get("archive");
    let index_bytes = f.get("ranges");
    let archive_reads = Default::default();
    let index_reads = Default::default();
    let mut reader = RangeArchive::open(
        TraceRead {
            bytes: index_bytes.clone(),
            reads: std::rc::Rc::clone(&index_reads),
        },
        index_bytes.len() as u64,
        TraceRead {
            bytes: archive_bytes.clone(),
            reads: std::rc::Rc::clone(&archive_reads),
        },
        archive_bytes.len() as u64,
        root.trim(),
    )
    .unwrap();
    reader
        .restore_tensor_range("snapshot", "k.0", 145..147, &f.0.join("result"))
        .unwrap();
    assert_eq!(f.get("result"), data[72 * 32..74 * 32]);
    assert_eq!(index_reads.borrow().len(), 4);
    assert_eq!(archive_reads.borrow().len(), 2); // header and coalesced payload
    fail(
        f.run(&[
            "archive",
            "tensor-range",
            "archive",
            "ranges",
            &"0".repeat(64),
            "snapshot",
            "k.0",
            "145",
            "147",
            "untrusted",
        ]),
        "root digest mismatch",
    );
    fail(
        f.run(&[
            "archive",
            "tensor-range",
            "archive",
            "ranges",
            root.trim(),
            "snapshot",
            "k.0",
            "1000",
            "1001",
            "out-of-range",
        ]),
        "no tensor blocks",
    );
    assert!(!f.0.join("out-of-range").exists());
}

#[test]
fn adaptive_plan_prefers_better_warm_base_and_sends_a_target_base_once() {
    let f = Fixture::new();
    let near = random_bytes(642, 16384);
    let mut middle = near.clone();
    middle[808] ^= 5;
    let mut far = near.clone();
    for (byte, mask) in far.iter_mut().zip(random_bytes(813, 750)) {
        *byte ^= mask;
    }
    let mut target_b = far.clone();
    target_b[813] ^= 64;
    let mut target_c = far.clone();
    target_c[1000] ^= 8;
    let spans = [
        span("key.0", near.len(), "bf16"),
        span("key.1", near.len(), "bf16"),
        span("key.2", near.len(), "bf16"),
    ];
    let far_sha = f.pack(&far.repeat(3), &spans, "far");
    let near_sha = f.pack(
        &[near.clone(), far.clone(), far.clone()].concat(),
        &spans,
        "near",
    );
    let target_sha = f.pack(&[middle.clone(), target_b, target_c].concat(), &spans, "t");
    let far_digest = manifest_block(&f, "far", 0)["digest"]
        .as_str()
        .unwrap()
        .to_owned();
    let near_digest = manifest_block(&f, "near", 0)["digest"]
        .as_str()
        .unwrap()
        .to_owned();
    fs::create_dir(f.0.join("warm")).unwrap();
    for id in [&far_digest, &near_digest] {
        f.put(Path::new("warm").join(id), f.get(Path::new("src").join(id)));
    }
    pass(f.run(&[
        "plan-adaptive",
        "t",
        &target_sha,
        "id.json",
        "src",
        "warm",
        "out",
        "p",
        "0",
        "0",
        "far",
        &far_sha,
        "near",
        &near_sha,
    ]));
    assert_eq!(manifest_block(&f, "p", 0)["base"], near_digest);

    let mut a = near.clone();
    a[777] ^= 32;
    let mut b = near.clone();
    b[1700] ^= 12;
    let takes_base_sha = f.pack(&[near.clone(), a, b].concat(), &spans, "targets");
    let uses_target_sha = f.pack(
        &[far.clone(), near.clone(), near].concat(),
        &spans,
        "uses-target",
    );
    fs::create_dir(f.0.join("far-only")).unwrap();
    f.put(
        Path::new("far-only").join(&far_digest),
        f.get(Path::new("src").join(&far_digest)),
    );
    let response: Value = serde_json::from_str(&pass(f.run(&[
        "plan-adaptive",
        "targets",
        &takes_base_sha,
        "id.json",
        "src",
        "far-only",
        "shared",
        "shared-plan",
        "0",
        "0",
        "uses-target",
        &uses_target_sha,
    ])))
    .unwrap();
    assert!(manifest_block(&f, "shared-plan", 0)["base"].is_null());
    let objects = response["plan"]["objects"].as_array().unwrap();
    assert_eq!(objects.len(), 3);
    assert_eq!(objects[0]["name"], near_digest);
    assert!(
        objects[1..]
            .iter()
            .all(|obj| obj["name"].as_str().unwrap().ends_with(".delta"))
    );
}

#[test]
fn collective_lifecycle_and_isolated_publication() {
    let f = Fixture::new();
    let a: Vec<u8> = (0..131072u32)
        .map(|i| i.wrapping_mul(117563).rotate_left(i % 29) as u8)
        .collect();
    let mut b = a.clone();
    b[211] ^= 1;
    let mut c = a.clone();
    c[307] ^= 2;
    let layout = json!({"version":1,"identity":identity(),"spans":[{"name":"k","first_token":0,"token_count":64,"len":a.len(),"dtype":"bf16"}]});
    f.put("layout", layout.to_string());
    f.put("a", &a);
    f.put("b", &b);
    f.put("c", &c);
    let call = |args: &[&str]| f.run(&[&["portable", "collective"][..], args].concat());
    let ok = |args: &[&str]| {
        let result = call(args);
        assert!(
            result.status.success(),
            "{args:?}: {}",
            String::from_utf8_lossy(&result.stderr)
        );
        String::from_utf8(result.stdout).unwrap().trim().to_owned()
    };
    let pin = ok(&["pack", "layout", "file", "--train", "a", "a", "b", "c"]);
    let stats: Value = serde_json::from_str(&ok(&["inspect", "file", &pin])).unwrap();
    assert_eq!(stats["snapshots"], 3);
    ok(&["batch", "file", &pin, "4", "0", "oa", "1", "ob", "2", "oc"]);
    assert_eq!(f.get("oa"), a);
    assert_eq!(f.get("ob"), b);
    assert_eq!(f.get("oc"), c);
    ok(&["range", "file", &pin, "1", "202", "230", "piece"]);
    assert_eq!(f.get("piece"), b[202..230]);
    let ab = ok(&["diff", "file", &pin, "0", "1", "ab"]);
    let bc = ok(&["diff", "file", &pin, "1", "2", "bc"]);
    let ac = ok(&["compose", "ab", &ab, "bc", &bc, "ac"]);
    let rebased = ok(&["rebase", "ac", &ac, "ab", &ab, "newbc"]);
    let cb = ok(&["invert", "newbc", &rebased, "cb"]);
    ok(&["apply", "cb", &cb, "layout", "c", "reversed"]);
    assert_eq!(f.get("reversed"), b);
    assert!(
        !call(&["apply", "cb", &cb, "layout", "a", "wrong"])
            .status
            .success()
    );
    assert!(!f.0.join("wrong").exists());
    let mut file = f.get("file");
    *file.last_mut().unwrap() ^= 1;
    f.put("bad", file);
    assert!(
        !call(&["batch", "bad", &pin, "4", "0", "healthy", "2", "failed"])
            .status
            .success()
    );
    assert_eq!(f.get("healthy"), a);
    assert!(!f.0.join("failed").exists());
    assert!(
        !call(&["restore", "file", &pin, "1", "healthy"])
            .status
            .success()
    );
    assert_eq!(f.get("healthy"), a);
    ok(&["restore", "file", &pin, "2", "failed"]);
    assert_eq!(f.get("failed"), c);
}

#[cfg(unix)]
#[test]
fn collective_mapped_read() {
    use qatq::checkpoint::portable::collective::{Archive, pack};
    use std::{io::Write, os::fd::AsRawFd};
    let f = Fixture::new();
    let raw = vec![17; 131072];
    let layout = json!({"version":1,"identity":identity(),"spans":[{"name":"k","first_token":0,"token_count":64,"len":raw.len(),"dtype":"f16"}]});
    let (bytes, pin) = pack(layout.to_string().as_bytes(), &[&raw]).unwrap();
    let path = f.0.join("private");
    let mut file = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .open(&path)
        .unwrap();
    fs::remove_file(path).unwrap();
    file.write_all(&bytes).unwrap();
    // SAFETY: This test exclusively owns an unlinked file of exactly this
    // length. No writes or truncation occur while the read-only map exists.
    let ptr = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            bytes.len(),
            libc::PROT_READ,
            libc::MAP_PRIVATE,
            file.as_raw_fd(),
            0,
        )
    };
    assert_ne!(ptr, libc::MAP_FAILED);
    {
        // SAFETY: The successful mapping remains live for this scope.
        let data = unsafe { std::slice::from_raw_parts(ptr.cast::<u8>(), bytes.len()) };
        let archive = Archive::open(data, &pin).unwrap();
        let batch = archive.ranges(&[(0, 65530..65550)], 1).unwrap();
        assert_eq!(batch.blocks, 1);
        assert_eq!(batch.outputs[0].as_ref().unwrap(), &raw[65530..65550]);
    }
    // SAFETY: No live references remain and the mapping is released once.
    assert_eq!(unsafe { libc::munmap(ptr, bytes.len()) }, 0);
}
#[test]
fn living_cli() {
    let f = Fixture::new();
    let cmd = |args: &[&str]| f.run(&[&["portable", "living"][..], args].concat());
    let run = |args: &[&str]| pass(cmd(args)).trim().to_owned();
    assert!(run(&["--help"]).contains("pipeline"));
    run(&["create", "store"]);
    f.put(
        "g",
        json!({"identity":"c".repeat(64),"layers":[2,5],"heads":[0,1],"width":1,"dtype":"F16"})
            .to_string(),
    );
    let data: Vec<u8> = (0..128).collect();
    f.put("data", &data);
    let id = run(&["append", "store", "new", "g", "3", "auto", "data"]);
    run(&["pipeline", "store", &id, "2", "decoded"]);
    assert_eq!(f.get("decoded"), data);
    let sealed = run(&["seal", "store", &id, "cache.lp"]);
    let pin = sealed.strip_prefix("LP01 ").unwrap();
    f.json_cli(&["verify", "cache.lp", "--pin", pin]);
    f.json_cli(&["restore", "cache.lp", "guided", "--pin", pin]);
    assert_eq!(f.get("guided"), data);
    run(&["unseal", "cache.lp", pin, "exact"]);
    assert_eq!(f.get("exact"), data);
    let mut damaged = f.get("cache.lp");
    *damaged.last_mut().unwrap() ^= 1;
    f.put("damaged", damaged);
    fail(cmd(&["unseal", "damaged", pin, "partial"]), "hash mismatch");
    assert!(!f.0.join("partial").exists());
    fail(
        cmd(&["seal-adaptive-llama", "store", &id, "unsupported"]),
        "dense llama",
    );
    assert!(!f.0.join("unsupported").exists());
    // A second process must not mutate the store during a read session.
    let held = qatq::checkpoint::portable::living::Store::open(&f.0.join("store")).unwrap();
    fail(cmd(&["forget", "store", &id]), "checkpoint store is locked");
    drop(held);
    f.put("rows", [170u8; 8]);
    // Stream index 2, rows 2 and 3, crossing a three-row tile boundary.
    let changed = run(&["replace", "store", &id, "2", "2", "rows"]);
    run(&["restore", "store", &changed, "changed"]);
    let mut expected = data.clone();
    expected[72..80].fill(170);
    assert_eq!(f.get("changed"), expected);
    run(&["verify", "store", &id]);
    let p = run(&["prefix", "store", &id, "4"]);
    let b = run(&["append", "store", &p, "g", "2", "fast", "data"]);
    let compact = run(&["transform", "store", &b, "6", "reuse", "all", "all"]);
    run(&["export", "store", &compact, "other"]);
    run(&["verify", "other", &compact]);
    run(&["forget", "store", &p]);
    run(&["collect", "store"]);
    assert!(!cmd(&["restore", "store", &id, "decoded"]).status.success());
    assert_eq!(f.get("decoded"), data);
    let bytes = f.get(format!("store/g-{id}"));
    let meta: Value = serde_json::from_slice(&bytes).unwrap();
    let obj = meta["streams"][3][2]["object"].as_str().unwrap();
    f.put(format!("store/b-{obj}"), "truncated");
    assert!(
        !cmd(&["pipeline", "store", &id, "2", "bad"])
            .status
            .success()
    );
    assert!(!cmd(&["restore", "store", &id, "bad"]).status.success());
    assert!(!f.0.join("bad").exists());
}

impl Fixture {
    fn cli(&self, args: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_qatq"))
            .current_dir(&self.0)
            .args(args)
            .output()
            .unwrap()
    }
    fn json_cli(&self, args: &[&str]) -> Value {
        serde_json::from_str(&pass(self.cli(&[args, &["--json"]].concat()))).unwrap()
    }
}
#[test]
fn guided_cli_help_and_tensors() {
    let f = Fixture::new();
    for (cmd, contains) in [
        ("--help", "qatq compress"),
        ("--version", env!("CARGO_PKG_VERSION")),
        ("encode --help", "--mode"),
        ("checkpoint portable collective --help", "batch"),
        ("checkpoint portable living seal --help", "<new-file>"),
        ("checkpoint portable progressive --help", "<header-pin>"),
        ("checkpoint archive index --help", "--parity-layout"),
        ("checkpoint native --help", "--indexed-sub-blocks"),
        ("checkpoint portable --help", "collective"),
        ("save --help", "--layout"),
        ("recommend -h", "--profile"),
        ("verify --help", "--pin"),
        ("inspect --help", "untrusted"),
        ("restore --help", "--member"),
    ] {
        let text = pass(f.cli(&cmd.split_whitespace().collect::<Vec<_>>()));
        assert!(text.contains(contains), "{cmd}: {text}");
        assert!(text.lines().all(|l| l.len() <= 80), "{text}");
    }
    for shell in ["bash", "zsh", "fish"] {
        assert!(pass(f.cli(&["completions", shell])).contains("recommend"));
    }
    let data = (0..=255).collect::<Vec<u8>>();
    f.put("tensor", &data);
    f.put("--dash", &data);
    pass(f.cli(&["compress", "--", "--dash", "--packed"]));
    pass(f.cli(&["decompress", "--", "--packed", "--restored"]));
    assert_eq!(f.get("--restored"), data);
    for ty in ["f16", "bf16", "f32"] {
        let old = format!("{ty}.old");
        let new = format!("{ty}.new");
        let decoded = format!("{ty}.raw");
        pass(f.cli(&["encode", "--dtype", ty, "tensor", &old]));
        assert_eq!(
            f.json_cli(&["compress", "tensor", &new, "--dtype", ty, "--dry-run"])["dry_run"],
            true
        );
        assert!(!f.0.join(&new).exists());
        f.json_cli(&[
            "compress",
            "tensor",
            &new,
            "--dtype",
            ty,
            "--progress",
            "--explain",
        ]);
        assert_eq!(f.get(&old), f.get(&new));
        pass(f.cli(&["decompress", &old, &decoded]));
        assert_eq!(f.get(&decoded), data);
        fail(f.cli(&["decompress", &old, &decoded]), "new output");
    }
}
#[test]
fn guided_cli_profiles_and_recovery() {
    let f = Fixture::new();
    let raw = (0..=255).cycle().take(8192).collect::<Vec<u8>>();
    f.put("input", &raw);
    for ty in ["f16", "bf16"] {
        f.put(
            "layout",
            json!({"version":1,"identity":identity(),"spans":[span("kv",raw.len(),ty)]})
                .to_string(),
        );
        for profile in ["balanced", "size", "speed", "resilient"] {
            let name = format!("{ty}-{profile}");
            let restored = format!("{name}.raw");
            let flags = &["--layout", "layout", "--profile", profile];
            let save = [&["save", "input", &name][..], flags].concat();
            let dry = f.json_cli(&[&save[..], &["--dry-run", "--explain"]].concat());
            assert!(dry.get("pin").is_none() && !f.0.join(&name).exists());
            let r = f.json_cli(&[&["recommend", "input"][..], flags].concat());
            let options = r["candidates"].as_array().unwrap();
            for row in options {
                let mut samples = row["restore_samples_ns"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_u64().unwrap())
                    .collect::<Vec<_>>();
                assert_eq!(samples.len(), 5);
                samples.sort_unstable();
                assert_eq!(row["median_restore_ns"], samples[2]);
            }
            if profile == "size" {
                assert_eq!(
                    r["file_bytes"],
                    options
                        .iter()
                        .map(|v| v["bytes"].as_u64().unwrap())
                        .min()
                        .unwrap()
                );
            }
            if profile == "speed" {
                assert_eq!(
                    r["format"],
                    options
                        .iter()
                        .min_by_key(|v| v["median_restore_ns"].as_u64())
                        .unwrap()["format"]
                );
            }
            let saved = f.json_cli(&save);
            let pin = saved["pin"].as_str().unwrap();
            let bytes = f.get(&name);
            assert_eq!(saved["file_bytes"], bytes.len());
            assert_eq!(f.json_cli(&["inspect", &name])["verified"], false);
            assert_eq!(
                f.json_cli(&["verify", &name, "--pin", pin])["verified"],
                true
            );
            assert_eq!(
                f.json_cli(&["restore", &name, &restored, "--pin", pin, "--dry-run"])["dry_run"],
                true
            );
            assert!(!f.0.join(&restored).exists());
            let old = format!("{restored}.old");
            if saved["format"] == "PB01" {
                pass(f.run(&["portable", "restore", &name, pin, &old]));
            } else {
                pass(f.run(&["portable", "collective", "restore", &name, pin, "0", &old]));
            }
            assert_eq!(f.get(&old), raw);
            let mut damaged = bytes.clone();
            *damaged.last_mut().unwrap() ^= 1;
            f.put(&name, &damaged);
            let bad = f.cli(&["restore", &name, &restored, "--pin", pin, "--json"]);
            assert!(!bad.status.success() && bad.stdout.is_empty());
            assert!(serde_json::from_slice::<Value>(&bad.stderr).unwrap()["error"].is_string());
            assert!(!f.0.join(&restored).exists());
            let source = if profile == "resilient" {
                assert_eq!(saved["total_bytes"], bytes.len() * 2);
                format!("{name}.backup")
            } else {
                f.put(&name, &bytes);
                name.clone()
            };
            f.json_cli(&["restore", &source, &restored, "--pin", pin]);
            assert_eq!(f.get(&restored), raw);
        }
    }
}
#[test]
fn guided_cli_trust_and_paths() {
    let f = Fixture::new();
    let template = pass(f.cli(&["save", "--example-layout"]));
    assert_eq!(template, include_str!("../docs/layout-example.json"));
    f.put("layout", template);
    f.put("kv", [0; 7]);
    fail(
        f.cli(&["save", "kv", "file", "--layout", "layout"]),
        "expects 8",
    );
    f.put("kv", [0; 8]);
    for args in [
        &["--profile", "bogus"][..],
        &["--profile", "size", "--profile", "speed"],
        &["--backup", "dest"],
        &["--compat", "future"],
        &["--profile", "resilient", "--backup", "file"],
    ] {
        let bad = f.cli(&[&["save", "kv", "file", "--layout", "layout"], args].concat());
        assert!(!bad.status.success() && !f.0.join("file").exists());
    }
    let r = f.json_cli(&[
        "save", "kv", "file", "--layout", "layout", "--compat", "0.8",
    ]);
    assert_eq!(r["format"], "PB01");
    fail(f.cli(&["verify", "file"]), "--pin");
    assert!(
        !f.cli(&["restore", "file", "bad", "--pin", &"f".repeat(64)])
            .status
            .success()
    );
    assert!(!f.0.join("bad").exists());
    let bad = f.cli(&[
        "save",
        "kv",
        "absent/file",
        "--layout",
        "layout",
        "--profile",
        "resilient",
        "--backup",
        "spare",
        "--json",
    ]);
    assert!(!bad.status.success());
    let receipt: Value = serde_json::from_slice(&bad.stderr).unwrap();
    assert_eq!(receipt["backup"], "spare");
    f.json_cli(&["verify", "spare", "--pin", receipt["pin"].as_str().unwrap()]);
    assert_eq!(f.get("file"), f.get("spare"));
}

#[test]
fn guided_cli_existing_formats() {
    let f = Fixture::new();
    let a = random_bytes(123, 4096);
    let b = random_bytes(42, 4096);
    let span = span("k", 4096, "bf16");
    let first = f.pack(&a, std::slice::from_ref(&span), "one");
    let second = f.pack(&b, &[span], "two");
    let index = pass(f.run(&[
        "archive", "pack", "history", "id.json", "first", "one", &first, "src", "second", "two",
        &second, "src",
    ]));
    let pin = index.trim();
    fail(
        f.cli(&["restore", "history", "unknown", "--pin", pin]),
        "--member",
    );
    f.json_cli(&[
        "restore", "history", "snapshot", "--pin", pin, "--member", "second",
    ]);
    assert_eq!(f.get("snapshot"), b);
    f.json_cli(&["verify", "history", "--pin", pin]);
    f.put("a", &a);
    let group = pass(f.run(&[
        "portable",
        "collective",
        "pack",
        "layout.json",
        "group",
        "a",
        "input",
    ]));
    fail(
        f.cli(&["restore", "group", "unknown", "--pin", group.trim()]),
        "--member",
    );
    f.json_cli(&[
        "restore",
        "group",
        "selected",
        "--pin",
        group.trim(),
        "--member",
        "1",
    ]);
    assert_eq!(f.get("selected"), b);
    let progressive = pass(f.run(&["portable", "progressive", "encode", "bf16", "a", "planes"]));
    f.json_cli(&["restore", "planes", "full", "--pin", progressive.trim()]);
    assert_eq!(f.get("full"), a);
    pass(f.run(&[
        "native",
        "encode",
        "bf16",
        "a",
        "block",
        "--indexed-sub-blocks",
    ]));
    f.json_cli(&[
        "restore",
        "block",
        "result",
        "--pin",
        &hash(&f.get("block")),
    ]);
    assert_eq!(f.get("result"), a);
}

#[test]
fn planner_dictionary_and_atomic_output() {
    let f = Fixture::new();
    let run = |args: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_qatq"))
            .current_dir(&f.0)
            .args(args)
            .output()
            .unwrap()
    };
    let read = |args: &[&str]| -> Value { serde_json::from_str(&pass(run(args))).unwrap() };
    f.put(
        "shape",
        json!({"identity":"a".repeat(64),"layers":[0],"heads":[0],"dtype":"F16","width":128})
            .to_string(),
    );
    let raw: Vec<u8> = (0..131072u32)
        .map(|i| (i.wrapping_mul(i | 71) >> 7) as u8)
        .collect();
    f.put("raw", &raw);
    let saved = read(&[
        "save",
        "raw",
        "in",
        "--geometry",
        "shape",
        "--optimize",
        "restore",
    ]);
    let pin = saved["pin"].as_str().unwrap();
    let report = read(&["analyze", "in", "--pin", pin]);
    assert_eq!(report["content_id"], saved["content_id"]);
    assert!(report["hot_saved_ns_interval"].is_array());
    assert!(report["pin"].is_null());
    let dict = read(&["dictionary", "train", "in", "dict", "--pin", pin]);
    let dp = dict["dictionary_pin"].as_str().unwrap();
    assert_eq!(dp, hash(&f.get("dict")));
    let r = read(&[
        "optimize",
        "in",
        "out",
        "--pin",
        pin,
        "--max-size-overhead",
        "0%",
        "--dictionary",
        "dict",
        "--dictionary-pin",
        dp,
    ]);
    let op = r["pin"].as_str().unwrap();
    for command in ["inspect", "verify"] {
        assert!(pass(run(&[command, "--help"])).contains("--dictionary"));
        let receipt = read(&[
            command,
            "out",
            "--pin",
            op,
            "--dictionary",
            "dict",
            "--json",
        ]);
        assert_eq!(receipt["verified"], true);
        assert!(
            !run(&[command, "out", "--dictionary", "dict"])
                .status
                .success()
        );
    }
    let independent = report["smallest_tested_bytes"].as_u64().unwrap();
    assert_eq!(r["independent_minimum_bytes"], independent);
    let minimum = r["selected_bytes"].as_u64().unwrap();
    let dict_len = f.get("dict").len() as u64;
    let threshold = independent
        .checked_sub(minimum)
        .filter(|n| *n > 0)
        .map(|n| dict_len / n + 1);
    assert_eq!(r["dictionary_break_even_files"], json!(threshold));
    let receipt = read(&[
        "identity",
        "out",
        "--pin",
        op,
        "--dictionary",
        "dict",
        "--receipt",
        "dictionary.json",
    ]);
    assert_eq!(
        receipt["content_id"],
        read(&["identity", "in", "--pin", pin])["content_id"]
    );
    assert!(receipt["receipt_pin"].as_str().unwrap().starts_with("qr1:"));
    assert_eq!(r["format"], "QD01");
    assert_eq!(r["selected_bytes"], r["budget_bytes"]);
    assert_eq!(
        read(&[
            "equivalent",
            "in",
            "out",
            "--pin",
            pin,
            "--other-pin",
            op,
            "--other-dictionary",
            "dict"
        ])["equivalent"],
        true
    );
    pass(run(&[
        "restore",
        "out",
        "recovered",
        "--pin",
        op,
        "--dictionary",
        "dict",
    ]));
    assert_eq!(f.get("recovered"), raw);
    // Malformed Zstd dictionary magic, including a correct external digest.
    let bad = [0x37, 0xa4, 0x30, 0xec, 1, 0, 0, 0, 0, 0, 0, 0];
    f.put("invalid.qdict", bad);
    let failed = run(&[
        "optimize",
        "in",
        "fail",
        "--pin",
        pin,
        "--dictionary",
        "invalid.qdict",
        "--dictionary-pin",
        &hash(&bad),
        "--json",
    ]);
    assert!(!failed.status.success());
    let message: Value = serde_json::from_slice(&failed.stderr).unwrap();
    assert!(message["error"].is_string());
    assert!(!f.0.join("fail").exists());
    f.put("wrong", [1, 2, 3]);
    for args in [
        vec!["restore", "out", "fail", "--pin", op],
        vec![
            "restore",
            "out",
            "fail",
            "--pin",
            op,
            "--dictionary",
            "wrong",
        ],
        vec![
            "restore",
            "out",
            "fail",
            "--pin",
            pin,
            "--dictionary",
            "dict",
        ],
        vec![
            "optimize",
            "in",
            "fail",
            "--pin",
            pin,
            "--dictionary",
            "dict",
            "--dictionary-pin",
            pin,
        ],
        vec![
            "optimize",
            "in",
            "fail",
            "--pin",
            pin,
            "--max-size-overhead",
            "101%",
        ],
        vec!["optimize", "in", "fail", "--pin", pin, "--pin", pin],
        vec![
            "save",
            "raw",
            "fail",
            "--geometry",
            "shape",
            "--optimize",
            "invalid",
        ],
    ] {
        assert!(!run(&args).status.success());
        assert!(!f.0.join("fail").exists());
    }
    let mut damaged = f.get("out");
    *damaged.last_mut().unwrap() ^= 1;
    f.put("out", damaged);
    assert!(
        !run(&[
            "restore",
            "out",
            "fail",
            "--pin",
            op,
            "--dictionary",
            "dict"
        ])
        .status
        .success()
    );
    assert!(!f.0.join("fail").exists());
    assert!(
        fs::read_dir(&f.0).unwrap().all(|x| !x
            .unwrap()
            .file_name()
            .to_string_lossy()
            .contains(".tmp."))
    );
}

#[test]
fn offline_workload_and_scoped_receipts_are_fail_closed() {
    let f = Fixture::new();
    let run = |args: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_qatq"))
            .current_dir(&f.0)
            .args(args)
            .output()
            .unwrap()
    };
    let read = |args: &[&str]| -> Value { serde_json::from_str(&pass(run(args))).unwrap() };
    let reject = |args: &[&str]| {
        let n = fs::read_dir(&f.0).unwrap().count();
        let output = run(args);
        assert!(
            !output.status.success() && output.stdout.is_empty(),
            "{args:?}"
        );
        assert_eq!(fs::read_dir(&f.0).unwrap().count(), n);
    };
    f.put(
        "shape",
        json!({"identity":"a".repeat(64),"layers":[0],"heads":[0],"dtype":"F16","width":8})
            .to_string(),
    );
    let raw: Vec<_> = (0..16 * 300 * 2).map(|x| x as u8).collect();
    f.put("raw", &raw);
    let saved = read(&[
        "save",
        "raw",
        "base",
        "--geometry",
        "shape",
        "--optimize",
        "restore",
    ]);
    let p = saved["pin"].as_str().unwrap();
    f.put(
        "w",
        json!({"full_weight":1,"requests":[{"stream":0,"start":7,"end":10,"weight":u32::MAX}]})
            .to_string(),
    );
    let a = read(&[
        "analyze",
        "base",
        "--pin",
        p,
        "--workload",
        "w",
        "--efficiency",
        "--max-size-overhead",
        "0%",
    ]);
    assert_eq!(a["selected_bytes"], a["smallest_tested_bytes"]);
    assert!(a["efficiency"]["estimated_break_even_requests"].is_null());
    let r = read(&[
        "optimize",
        "base",
        "out",
        "--pin",
        p,
        "--workload",
        "w",
        "--incremental",
    ]);
    assert_eq!(r["guard_method"], "paired_replay");
    assert!(r["adaptive_full_replay_ratio"].is_null());
    assert!(r["fixed_candidate_full_replay_ratio"].is_number());
    let full = read(&[
        "analyze",
        "base",
        "--pin",
        p,
        "--efficiency",
        "--max-size-overhead",
        "100%",
    ]);
    assert_eq!(full["guard_method"], "paired_replay");
    assert!(full["adaptive_full_replay_ratio"].is_number());
    assert_eq!(r["untried_tiles"], 5);
    assert_eq!(r["untried_raw_bytes"], raw.len() - 16 * 128);
    assert!(r["selected_bytes"].as_u64().unwrap() <= r["budget_bytes"].as_u64().unwrap());
    let op = r["pin"].as_str().unwrap();
    let a = read(&["identity", "base", "--pin", p, "--receipt", "a"]);
    let b = read(&["identity", "out", "--pin", op, "--receipt", "b"]);
    let (ap, bp) = (
        a["receipt_pin"].as_str().unwrap(),
        b["receipt_pin"].as_str().unwrap(),
    );
    assert!(ap.starts_with("qr1:"));
    let proof = [
        "equivalent",
        "--proof",
        "a",
        "b",
        "--pin",
        ap,
        "--other-pin",
        bp,
    ];
    let eq = read(&proof);
    assert_eq!(eq["committed_equivalent"], true);
    assert_eq!(eq["payloads_checked"], false);
    reject(&[
        "equivalent",
        "--proof",
        "a",
        "b",
        "--pin",
        p,
        "--other-pin",
        bp,
    ]);
    reject(&[
        "equivalent",
        "--proof",
        "a",
        "b",
        "--pin",
        ap,
        "--other-pin",
        bp,
        "--stream",
        "0",
        "--start",
        "0",
        "--end",
        "1",
    ]);
    let scoped = |path: &str, pin: &str, out: &str| {
        read(&[
            "identity",
            path,
            "--pin",
            pin,
            "--receipt",
            out,
            "--stream",
            "1",
            "--start",
            "120",
            "--end",
            "260",
        ])
    };
    let left = scoped("base", p, "left");
    let right = scoped("out", op, "right");
    let mut args = [
        "equivalent",
        "--proof",
        "left",
        "right",
        "--pin",
        left["receipt_pin"].as_str().unwrap(),
        "--other-pin",
        right["receipt_pin"].as_str().unwrap(),
        "--stream",
        "1",
        "--start",
        "120",
        "--end",
        "260",
    ];
    assert_eq!(read(&args)["committed_equivalent"], true);
    args[13] = "261";
    reject(&args);
    reject(&[
        "analyze",
        "base",
        "--pin",
        p,
        "--workload",
        "w",
        "--max-size-overhead",
        "101%",
    ]);
    f.put("a", "{}");
    reject(&proof);
    reject(&["optimize", "base", "out", "--pin", p, "--workload", "w"]);
    reject(&["optimize", "base", "bad", "--pin", p, "--incremental"]);
    reject(&[
        "optimize",
        "base",
        "bad",
        "--pin",
        p,
        "--workload",
        "w",
        "--workload",
        "w",
    ]);
    read(&[
        "window", "out", "partial", "--pin", op, "--stream", "1", "--start", "120", "--end", "260",
    ]);
    assert_eq!(f.get("partial"), raw[16 * 420..16 * 560]);
    let mut damaged = f.get("out");
    *damaged.last_mut().unwrap() ^= 1;
    f.put("damaged", damaged);
    reject(&[
        "window", "damaged", "bad", "--pin", op, "--stream", "1", "--start", "0", "--end", "300",
    ]);
    reject(&[
        "optimize",
        "damaged",
        "bad",
        "--pin",
        op,
        "--workload",
        "w",
        "--incremental",
    ]);
    reject(&["identity", "damaged", "--pin", op, "--receipt", "bad"]);
    assert_eq!(
        read(&["identity", "out", "--pin", op])["content_id"],
        r["content_id"]
    );
}

#[test]
fn requested_cuts_survive_entropy_pressure_within_record_limit() {
    let f = Fixture::new();
    let read = |args: &[&str]| -> Value {
        serde_json::from_str(&pass(
            Command::new(env!("CARGO_BIN_EXE_qatq"))
                .current_dir(&f.0)
                .args(args)
                .output()
                .unwrap(),
        ))
        .unwrap()
    };
    let layers: Vec<_> = (0..32).collect();
    f.put(
        "shape",
        json!({"identity":"a".repeat(64),"layers":layers,
        "heads":[0],"width":1,"dtype":"F16"})
        .to_string(),
    );
    let stream: Vec<_> = (0..47 * 8)
        .flat_map(|block| (0u8..16).flat_map(move |v| [v, if block % 2 == 0 { 0 } else { v }]))
        .collect();
    f.put("raw", stream.repeat(64));
    let base = read(&[
        "save",
        "raw",
        "base",
        "--geometry",
        "shape",
        "--optimize",
        "restore",
    ]);
    assert_eq!(base["tiles"], 3008);
    for n in [1, 17, 18] {
        let requests: Vec<_> = (1..=n)
            .map(|i| json!({"start":0,"end":if i==1 {8} else {8+i},"weight":9}))
            .collect();
        f.put(
            "w",
            json!({"full_weight":0,"requests":requests}).to_string(),
        );
        let r = read(&[
            "analyze",
            "base",
            "--pin",
            base["pin"].as_str().unwrap(),
            "--workload",
            "w",
            "--max-size-overhead",
            "100%",
        ]);
        // Each new endpoint adds 64 records. Exactly 17 fit.
        let fits = n <= 17;
        assert_eq!(r["adaptive_minimum_bytes"].is_number(), fits);
        assert_eq!(r["adaptive_full_replay_ratio"].is_number(), fits);
        assert_eq!(r["guard_method"], "paired_replay");
        assert!(r["fixed_candidate_full_replay_ratio"].is_number());
        if r["selected_layout"] == "source" {
            assert_eq!(r["selected_full_ratio"], 1.0);
            assert!(
                r["layout_decision"]
                    .as_str()
                    .unwrap()
                    .starts_with("source_")
            );
        } else if r["selected_layout"] == "adaptive" && n == 1 {
            assert_eq!(
                r["efficiency"]["selected"]["window_decode_amplification"],
                1.0
            );
        }
    }
}
