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
