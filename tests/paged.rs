#![cfg(feature = "checkpoint")]
use serde_json::{Value, json};
use std::{fs, path::PathBuf, process::Command};
struct Demo(PathBuf);
impl Drop for Demo {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}
impl Demo {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!(
            "qatq-paged-{}-{}",
            std::process::id(),
            getrandom::u64().unwrap()
        ));
        fs::create_dir(&path).unwrap();
        let f = Self(path);
        f.put(
            "geometry",
            json!({"identity":"0".repeat(64),"layers":[3],"heads":[0],"dtype":"F16","width":4})
                .to_string(),
        );
        f
    }
    fn put(&self, name: &str, data: impl AsRef<[u8]>) {
        fs::write(self.0.join(name), data).unwrap()
    }
    fn read(&self, name: &str) -> Vec<u8> {
        fs::read(self.0.join(name)).unwrap()
    }
    fn run(&self, args: &[&str], ok: bool) -> Value {
        let before = fs::read_dir(&self.0).unwrap().count();
        let o = Command::new(env!("CARGO_BIN_EXE_qatq"))
            .arg("paged")
            .args(args)
            .current_dir(&self.0)
            .output()
            .unwrap();
        assert_eq!(
            o.status.success(),
            ok,
            "{args:?} {}",
            String::from_utf8_lossy(&o.stderr)
        );
        if !ok {
            assert!(o.stdout.is_empty() && o.status.code() == Some(1));
            assert_eq!(before, fs::read_dir(&self.0).unwrap().count());
            return Value::Null;
        }
        serde_json::from_slice(&o.stdout).unwrap()
    }
}
#[test]
fn exact_and_isolated() {
    let f = Demo::new();
    let raw: Vec<u8> = (0..16 * 65539).map(|i| (i % 251) as u8).collect();
    f.put("raw", &raw);
    let r = f.run(&["pack", "raw", "a", "geometry", "8", "3"], true);
    let p = r["pin"].as_str().unwrap();
    f.run(&["restore", "a", p, "out", "2"], true);
    assert_eq!(f.read("out"), raw);
    f.run(&["restore", "a", p, "out", "1"], false);
    assert_eq!(f.read("out"), raw);
    f.run(&["gather", "a", p, "w", "1:7:10", "0:0:8"], true);
    assert_eq!(
        f.read("w"),
        [&raw[65539 * 8 + 56..65539 * 8 + 80], &raw[..64]].concat()
    );
    let mut data = f.read("a");
    let end = data.len() - 12;
    let root = u32::from_le_bytes(data[end..end + 4].try_into().unwrap()) as usize;
    data[end - root - 1] ^= 1;
    f.put("bad", data);
    f.run(&["restore", "bad", p, "fail", "4"], false);
    f.run(&["gather", "bad", p, "prefix", "0:0:8"], true);
    f.run(&["verify", "bad", p, "2"], false);
    f.run(
        &["gather", "bad", p, "fail", "0:0:8", "1:65538:65539"],
        false,
    );
}

#[test]
fn edits_preserve_order_and_isolate_damage() {
    let f = Demo::new();
    let n = 65539;
    let raw: Vec<u8> = (0..16 * n).map(|i| (i % 251) as u8).collect();
    let other: Vec<_> = raw.iter().map(|b| b ^ 255).collect();
    f.put("raw", &raw);
    f.put("donor", &other);
    let pack = |r, o| {
        f.run(&["pack", r, o, "geometry", "8", "1"], true)["pin"]
            .as_str()
            .unwrap()
            .to_string()
    };
    let p = &pack("raw", "a");
    let q = &pack("donor", "b");
    for (name, args, remove, insert) in [
        (
            "mid",
            vec!["slice", "a", p, "mid", "7", "65537"],
            0..n,
            7..65537,
        ),
        (
            "patched",
            vec!["patch", "a", p, "patched", "7", "10", "b", q],
            7..10,
            7..10,
        ),
        (
            "inserted",
            vec!["splice", "a", p, "inserted", "9", "9", "b", q, "2", "7"],
            9..9,
            2..7,
        ),
        (
            "repacked",
            vec!["repack", "a", p, "repacked", "32"],
            0..0,
            0..0,
        ),
    ] {
        let r = f.run(&args, true);
        let pin = r["pin"].as_str().unwrap();
        let out = format!("{name}.raw");
        f.run(&["restore", name, pin, &out, "3"], true);
        let mut expected = vec![];
        for i in [0, n] {
            expected.extend_from_slice(&raw[i * 8..(i + remove.start) * 8]);
            let donor = if name == "mid" { &raw } else { &other };
            expected.extend_from_slice(&donor[(i + insert.start) * 8..(i + insert.end) * 8]);
            expected.extend_from_slice(&raw[(i + remove.end) * 8..(i + n) * 8]);
        }
        assert_eq!(f.read(out.as_str()), expected);
        if name == "patched" {
            assert_eq!(r["copied_tiles"], 2);
            assert_eq!(
                f.run(&["diff", "a", p, name, pin], true)["changed_tiles"],
                4
            )
        } else {
            f.run(&["diff", "a", p, name, pin], false);
        }
    }
    f.run(&["slice", "a", p, "fail", "0", "0"], false);
    f.run(
        &["splice", "a", p, "fail", "3", "2", "b", q, "0", "8"],
        false,
    );
    f.run(&["patch", "a", p, "fail", "0", "7", "b", p], false);
}

fn hash(tag: u8, data: &[u8]) -> [u8; 32] {
    use sha2::{Digest, Sha256};
    Sha256::new()
        .chain_update(b"QATQPX01")
        .chain_update([tag])
        .chain_update(Sha256::digest(data))
        .finalize()
        .into()
}
fn footer(b: &[u8]) -> usize {
    let end = b.len() - 12;
    end - u32::from_le_bytes(b[end..end + 4].try_into().unwrap()) as usize
}
fn repin(b: &[u8]) -> String {
    hash(b'R', &b[footer(b)..])
        .iter()
        .map(|x| format!("{x:02x}"))
        .collect()
}
#[test]
fn hostile_roots_and_authenticated_malformed_records() {
    let f = Demo::new();
    f.put("raw", [0; 8192]);
    let receipt = f.run(&["pack", "raw", "a", "geometry", "0", "1"], true);
    let p = receipt["pin"].as_str().unwrap();
    let b = f.read("a");
    let root = footer(&b);
    let end = b.len() - 12;
    assert_eq!(repin(&b), p);
    for len in [0, 1, 11, 12, 144, root, b.len() - 1] {
        f.put("bad", &b[..len]);
        f.run(&["verify", "bad", p, "1"], false);
    }
    for i in [0, 8, 40, 143, 144, root - 1, root, end, b.len() - 1] {
        let mut bad = b.clone();
        bad[i] ^= 1;
        f.put("bad", bad);
        f.run(&["restore", "bad", p, "fail", "8"], false);
    }
    for i in [root, root + 8, root + 12, end - 48, end - 40] {
        let mut bad = b.clone();
        bad[i..i + 4].fill(255);
        f.put("bad", &bad);
        f.run(&["verify", "bad", &repin(&bad), "1"], false);
    }
    for (at, value) in [(0, 1), (4, 255), (40, 55), (144, 255), (145, 1)] {
        let mut bad = b.clone();
        bad[at] ^= value;
        if at >= 144 {
            let payload = 144 + u32::from_le_bytes(b[4..8].try_into().unwrap()) as usize;
            let h = hash(b'E', &bad[144..payload]);
            bad[8..40].copy_from_slice(&h)
        }
        let h = hash(b'T', &bad[..144]);
        bad[end - 32..end].copy_from_slice(&h);
        f.put("bad", &bad);
        f.run(&["restore", "bad", &repin(&bad), "fail", "2"], false);
    }
    f.run(&["verify", "a", p, "0"], false);
    f.run(&["verify", "a", p, "9"], false);
    f.run(&["gather", "a", p, "fail", "0:0:1", "2:0:1"], false);
    f.run(
        &["gather", "a", p, "fail", "0:0:18446744073709551615"],
        false,
    );
    f.run(&["pack", "raw", "fail", "geometry", "513", "1"], false);
    f.put("short", [0; 17]);
    f.run(&["pack", "short", "fail", "geometry", "0", "1"], false);
}

#[test]
fn cross_page_order_and_random_bits() {
    let f = Demo::new();
    let mut raw = vec![0; 9 * 1024 * 1024];
    getrandom::fill(&mut raw).unwrap();
    f.put("raw", &raw);
    let pin = f.run(&["pack", "raw", "a", "geometry", "1", "8"], true);
    let p = pin["pin"].as_str().unwrap();
    f.run(&["restore", "a", p, "out", "8"], true);
    assert!(f.read("out") == raw);
    assert_eq!(
        f.run(&["pack", "raw", "single", "geometry", "1", "1"], true)["pin"],
        p
    );
    f.run(
        &[
            "gather",
            "a",
            p,
            "tail",
            "1:589820:589824",
            "1:589822:589824",
        ],
        true,
    );
    assert_eq!(
        f.read("tail"),
        [&raw[raw.len() - 32..], &raw[raw.len() - 16..]].concat()
    );
    let mut b = f.read("a");
    let second = u64::from_le_bytes(b[b.len() - 108..b.len() - 100].try_into().unwrap()) as usize;
    b[second] ^= 1;
    f.put("bad", b);
    f.run(&["gather", "bad", p, "prefix", "0:0:1"], true);
    f.run(&["restore", "bad", p, "fail", "8"], false);
}

#[test]
fn edit_trust_and_mismatched_cuts() {
    use qatq::checkpoint::portable::living::paged::Paged;
    let f = Demo::new();
    f.put("raw", [0; 8192]);
    let pin = f.run(&["pack", "raw", "a", "geometry", "0", "1"], true);
    let p = pin["pin"].as_str().unwrap();
    let mut b = f.read("a");
    let end = b.len() - 12;
    b[40] ^= 1;
    let h = hash(b'T', &b[..144]);
    b[end - 32..end].copy_from_slice(&h);
    f.put("bad", &b);
    let bad = repin(&b);
    f.run(&["slice", "bad", &bad, "fail", "0", "512"], false);
    let assumed = f.run(
        &["slice", "bad", &bad, "copy", "0", "512", "--reuse-verified"],
        true,
    );
    assert_eq!(assumed["copied_without_decode"], 2);
    f.run(
        &["verify", "copy", assumed["pin"].as_str().unwrap(), "1"],
        false,
    );
    b[144] ^= 1;
    f.put("bad", &b);
    f.run(
        &["slice", "bad", &bad, "fail", "0", "512", "--reuse-verified"],
        false,
    );
    f.put("raw2", [255; 8192]);
    let other = f.run(&["pack", "raw2", "b", "geometry", "17", "1"], true);
    let receipt = f.run(
        &[
            "patch",
            "a",
            p,
            "patched",
            "16",
            "18",
            "b",
            other["pin"].as_str().unwrap(),
        ],
        true,
    );
    let mut out = Paged::open(&f.0.join("patched"), receipt["pin"].as_str().unwrap()).unwrap();
    assert_eq!(
        out.window(1, 15..19).unwrap(),
        [vec![0; 8], vec![255; 16], vec![0; 8]].concat()
    );
    f.put(
        "wrong",
        json!({"identity":"1".repeat(64),"layers":[3],"heads":[0],"dtype":"F16","width":4})
            .to_string(),
    );
    let wrong = f.run(&["pack", "raw", "c", "wrong", "0", "1"], true);
    f.run(
        &[
            "splice",
            "a",
            p,
            "fail",
            "0",
            "8",
            "c",
            wrong["pin"].as_str().unwrap(),
            "0",
            "8",
        ],
        false,
    );
}

#[test]
fn window_cap_and_wide_rows() {
    use qatq::checkpoint::portable::living::paged::Paged;
    let f = Demo::new();
    fs::File::create(f.0.join("raw"))
        .unwrap()
        .set_len(34 << 20)
        .unwrap();
    let pin = f.run(&["pack", "raw", "a", "geometry", "0", "4"], true);
    let mut a = Paged::open(&f.0.join("a"), pin["pin"].as_str().unwrap()).unwrap();
    assert!(a.window(0, 0..(1 << 21) + 1).is_err());
    assert_eq!(a.window(1, 0..1 << 21).unwrap().len(), 16 << 20);
    f.put("wide",json!({"identity":"0".repeat(64),"layers":[3],"heads":(0..256).collect::<Vec<_>>(),"dtype":"Bf16","width":1024}).to_string());
    f.run(&["pack", "raw", "fail", "wide", "0", "1"], false);
}
