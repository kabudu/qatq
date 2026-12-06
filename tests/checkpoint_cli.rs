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
