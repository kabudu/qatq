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
    f.run(&["restore", "bad", p, "fail", "1"], false);
    assert!(!f.0.join("fail").exists());
    f.run(&["verify", "bad", p, "1"], false);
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
            assert_eq!(r["copied_tiles"], 14);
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
    let root = footer(&b);
    let offset =
        root + 16 + u32::from_le_bytes(b[root + 12..root + 16].try_into().unwrap()) as usize;
    let second = u64::from_le_bytes(b[offset..offset + 8].try_into().unwrap()) as usize;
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
    f.run(
        &[
            "patch",
            "a",
            p,
            "fail",
            "0",
            "2",
            "bad",
            &bad,
            "--reuse-verified",
        ],
        false,
    );
    let assumed = f.run(
        &["slice", "bad", &bad, "copy", "0", "512", "--reuse-verified"],
        true,
    );
    assert_eq!(assumed["copied_without_decode"], 2);
    f.run(
        &["verify", "copy", assumed["pin"].as_str().unwrap(), "1"],
        false,
    );
    let mut malformed = b.clone();
    let payload_end = 144 + u32::from_le_bytes(b[4..8].try_into().unwrap()) as usize;
    assert_eq!(b[144], 1);
    malformed[145] ^= 1;
    let encoded = hash(b'E', &malformed[144..payload_end]);
    malformed[8..40].copy_from_slice(&encoded);
    let table = hash(b'T', &malformed[..144]);
    malformed[end - 32..end].copy_from_slice(&table);
    f.put("malformed", &malformed);
    // Exact windows use a private result buffer. A rejected tile must not
    // poison the next read, even after a successful partial read.
    for (name, pin) in [("bad", &bad), ("malformed", &repin(&malformed))] {
        let mut reader = Paged::open(&f.0.join(name), pin).unwrap();
        assert_eq!(reader.window(1, 1..3).unwrap(), [0; 16]);
        assert!(reader.window(0, 0..512).is_err());
        assert_eq!(reader.window(1, 0..512).unwrap(), vec![0; 4096]);
        assert!(reader.window(0, 0..512).is_err());
    }
    f.run(
        &[
            "slice",
            "malformed",
            &repin(&malformed),
            "fail",
            "0",
            "512",
            "--reuse-verified",
        ],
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

#[test]
fn short_stream_retains_a_narrow_tail() {
    for heads in [vec![0], vec![0, 1]] {
        let stride = 256 * heads.len();
        let f = Demo::new();
        f.put(
        "g",
        json!({"identity":"a".repeat(64),"layers":[0],"heads":heads,"width":128,"dtype":"Bf16"})
            .to_string(),
    );
        f.put("raw", vec![42u8; 164 * stride * 2]);
        let receipt = f.run(&["pack", "raw", "a", "g", "8", "1"], true);
        assert_eq!(receipt["tiles"], 6);
        let pin = receipt["pin"].as_str().unwrap();
        f.run(&["gather", "a", pin, "tail", "1:156:164"], true);
        assert_eq!(f.read("tail"), vec![42u8; stride * 8]);
    }
}

#[test]
fn splice_requires_both_handles_to_opt_into_reuse() {
    use qatq::checkpoint::portable::living::paged::Paged;
    let f = Demo::new();
    f.put("raw", [0; 8192]);
    let receipt = f.run(&["pack", "raw", "a", "geometry", "0", "1"], true);
    let pin = receipt["pin"].as_str().unwrap();
    let mut b = f.read("a");
    let end = b.len() - 12;
    b[40] ^= 1;
    let h = hash(b'T', &b[..144]);
    b[end - 32..end].copy_from_slice(&h);
    f.put("bad", &b);
    let mut donor = Paged::open(&f.0.join("bad"), &repin(&b)).unwrap();
    let mut base = Paged::open(&f.0.join("a"), pin)
        .unwrap()
        .reuse_verified_tiles();
    let mut args = vec![
        "splice",
        "a",
        pin,
        "ok",
        "0",
        "512",
        "a",
        pin,
        "0",
        "512",
        "--reuse-verified",
    ];
    f.run(&args, false);
    args.push("--reuse-verified-donor");
    assert_eq!(f.run(&args, true)["copied_without_decode"], 2);
    let path = f.0.join("result");
    assert!(base.splice(&path, 0..512, &mut donor, 0..512).is_err());
    assert!(!path.exists());
}

#[test]
fn maximum_index_is_bounded_and_lazy() {
    use qatq::checkpoint::portable::living::paged::Paged;
    use std::io::{Seek, SeekFrom, Write};
    let f = Demo::new();
    let geometry = f.read("geometry");
    let mut root = vec![];
    root.extend((1u64 << 21).to_le_bytes());
    root.extend((1u32 << 22).to_le_bytes());
    root.extend((geometry.len() as u32).to_le_bytes());
    root.extend(geometry);
    let page_size = 32 * 81u64;
    let pages = 1 << 17;
    for i in 1..=pages {
        root.extend((i * page_size).to_le_bytes());
        root.extend((i * 32).to_le_bytes());
        root.extend([0u8; 32]);
    }
    root.extend((root.len() as u32).to_le_bytes());
    root.extend(b"QATQPX01");
    let path = f.0.join("sparse");
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&path)
        .unwrap();
    // Append-only handles cannot resize files on Windows. The root write extends the file.
    file.seek(SeekFrom::Start(pages * page_size)).unwrap();
    file.write_all(&root).unwrap();
    drop(file);
    let mut reader = Paged::open(&path, &repin(&root)).unwrap();
    assert_eq!(reader.raw_bytes(), 1 << 25);
    assert!(reader.window(1, (1 << 21) - 1..1 << 21).is_err());
    drop(reader);
    root[8] = 1;
    f.put("over", &root);
    assert!(Paged::open(&f.0.join("over"), &repin(&root)).is_err());
}

#[test]
fn racing_publications_have_one_complete_winner() {
    use qatq::checkpoint::portable::living::paged::Paged;
    let f = Demo::new();
    let mut files = vec![];
    for (name, value) in [("a", 1u8), ("b", 2u8)] {
        f.put("raw", vec![value; 1 << 20]);
        let r = f.run(&["pack", "raw", name, "geometry", "8", "2"], true);
        files.push(Paged::open(&f.0.join(name), r["pin"].as_str().unwrap()).unwrap());
    }
    let out = &f.0.join("winner");
    let gate = &std::sync::Barrier::new(2);
    let outcomes = std::thread::scope(|s| {
        let handles: Vec<_> = files
            .iter_mut()
            .map(|p| {
                s.spawn(move || {
                    gate.wait();
                    p.restore(out, 4).is_ok()
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|t| t.join().unwrap())
            .collect::<Vec<_>>()
    });
    assert_ne!(outcomes[0], outcomes[1]);
    assert!(f.read("winner") == vec![if outcomes[0] { 1 } else { 2 }; 1 << 20]);
    assert_eq!(fs::read_dir(&f.0).unwrap().count(), 5);
}

#[cfg(unix)]
#[test]
fn private_modes_and_symlink_isolation() {
    use std::os::unix::fs::{PermissionsExt, symlink};
    let f = Demo::new();
    f.put("raw", [4; 8192]);
    let r = f.run(&["pack", "raw", "a", "geometry", "0", "1"], true);
    let pin = r["pin"].as_str().unwrap();
    symlink("a", f.0.join("link")).unwrap();
    f.run(&["verify", "link", pin, "1"], false);
    f.run(&["restore", "a", pin, "link", "1"], false);
    assert!(f.0.join("link").is_symlink());
    f.run(&["restore", "a", pin, "out", "1"], true);
    for file in ["a", "out"] {
        assert_eq!(
            fs::metadata(f.0.join(file)).unwrap().permissions().mode() & 0o077,
            0
        );
    }
}

#[test]
fn revisiting_evicted_pages_keeps_exact_stream_order() {
    use qatq::checkpoint::portable::living::paged::Paged;
    let f = Demo::new();
    let layers: Vec<_> = (0..320).collect();
    f.put(
        "g",
        json!({"identity":"a".repeat(64),"layers":layers,"heads":[0],"width":1,"dtype":"F16"})
            .to_string(),
    );
    let raw: Vec<u8> = (0u16..640).flat_map(u16::to_le_bytes).collect();
    f.put("raw", &raw);
    let r = f.run(&["pack", "raw", "a", "g", "0", "4"], true);
    let mut reader = Paged::open(&f.0.join("a"), r["pin"].as_str().unwrap()).unwrap();
    let requests: Vec<_> = (0..256).map(|i| ((i % 20) * 32 + i % 32, 0..1)).collect();
    reader.gather(&f.0.join("out"), &requests).unwrap();
    let expected: Vec<u8> = requests
        .iter()
        .flat_map(|(i, _)| (*i as u16).to_le_bytes())
        .collect();
    assert_eq!(f.read("out"), expected);
    for stream in [0, 512, 1, 513, 0, 639] {
        assert_eq!(
            reader.window(stream, 0..1).unwrap(),
            (stream as u16).to_le_bytes()
        );
    }
}

#[test]
fn adaptive_grid_roundtrips_unaligned_windows_and_repack() {
    use qatq::checkpoint::portable::living::paged::Paged;
    for (width, tokens, prefix) in [
        (32, 193, 7),
        (128, 164, 8),
        (128, 255, 1),
        (255, 201, 23),
        (256, 257, 17),
        (512, 513, 31),
    ] {
        let f = Demo::new();
        let stride = 2 * width;
        let mut raw = vec![0u8; 2 * tokens * stride];
        getrandom::fill(&mut raw).unwrap();
        // Alternate structured and literal bytes in adjacent tiles.
        raw[..stride * (tokens / 2)].fill(17);
        f.put("raw", &raw);
        f.put("g",json!({"identity":"e".repeat(64),"layers":[2],"heads":[0],"width":width,"dtype":"Bf16"}).to_string());
        let cut = prefix.to_string();
        let pin = f.run(&["pack", "raw", "a", "g", &cut, "4"], true);
        let mut a = Paged::open(&f.0.join("a"), pin["pin"].as_str().unwrap()).unwrap();
        let plain = a.repack(&f.0.join("plain"), 0).unwrap();
        let mut b = Paged::open(&f.0.join("plain"), &plain.pin).unwrap();
        assert_eq!(b.repack(&f.0.join("same"), prefix).unwrap().pin, pin["pin"]);
        for stream in 0..2 {
            for start in [0, prefix - 1, prefix + 1, 79, 127, tokens - 16, tokens - 1] {
                let end = (start + 13).min(tokens);
                let r = start as u64..end as u64;
                let want =
                    &raw[(tokens * stream + start) * stride..(tokens * stream + end) * stride];
                assert_eq!(a.window(stream, r.clone()).unwrap(), want);
                assert_eq!(b.window(stream, r).unwrap(), want);
            }
        }
        a.restore(&f.0.join("out"), 8).unwrap();
        assert_eq!(f.read("out"), raw);
    }
}

#[test]
fn failed_reads_leave_no_stale_success_or_partial_output() {
    use qatq::checkpoint::portable::living::paged::Paged;
    let f = Demo::new();
    let mut raw = vec![0u8; 8192];
    getrandom::fill(&mut raw).unwrap();
    f.put("raw", &raw);
    f.run(&["pack", "raw", "a", "geometry", "0", "1"], true);
    let mut data = f.read("a");
    // Make the last decoded commitment false but authenticate the table.
    data[72 + 40] ^= 1;
    let end = data.len() - 12;
    let table = hash(b'T', &data[..144]);
    data[end - 32..end].copy_from_slice(&table);
    let pin = repin(&data);
    f.put("bad", data);
    let mut reader = Paged::open(&f.0.join("bad"), &pin).unwrap();
    let output = f.0.join("out");
    for jobs in [1, 4, 8] {
        assert_eq!(reader.window(0, 0..512).unwrap(), raw[..4096]);
        assert!(reader.window(1, 0..512).is_err());
        assert!(reader.verify(jobs).is_err());
        assert!(reader.slice(&output, 0..512).is_err());
        assert!(reader.repack(&output, 3).is_err());
        assert!(reader.restore(&output, jobs).is_err());
        assert!(reader.gather(&output, &[(0, 1..12), (1, 8..11)]).is_err());
        assert!(!output.exists());
        assert_eq!(reader.window(0, 8..11).unwrap(), raw[64..88]);
        reader.gather(&output, &[(0, 17..31)]).unwrap();
        assert_eq!(f.read("out"), raw[136..248]);
        fs::remove_file(&output).unwrap();
    }
}

#[test]
fn offline_plan_is_bounded_reproducible_and_atomic() {
    let f = Demo::new();
    let raw: Vec<_> = (0..16 * 4096).map(|i| (i % 251) as u8).collect();
    f.put("raw", &raw);
    f.put("profile",json!({"full_weight":1,"requests":[{"start":10,"end":110,"weight":9},{"stream":1,"start":4000,"end":4096,"weight":4}]}).to_string());
    let base = f.run(&["pack", "raw", "base", "geometry", "8", "1"], true);
    let r = f.run(
        &["plan", "raw", "one", "geometry", "profile", "8", "1"],
        true,
    );
    assert_eq!(r["baseline_bytes"], base["file_bytes"]);
    assert!(r["file_bytes"].as_u64().unwrap() <= r["budget_bytes"].as_u64().unwrap());
    assert_eq!(r["file_bytes"], f.read("one").len());
    assert!(r["candidates"].as_u64().unwrap() <= 12);
    let limit = r["file_bytes"].to_string();
    let multi = f.run(
        &[
            "plan", "raw", "multi", "geometry", "profile", "8", "8", &limit,
        ],
        true,
    );
    assert_eq!(r["pin"], multi["pin"]);
    assert_eq!(f.read("one"), f.read("multi"));
    let pin = r["pin"].as_str().unwrap();
    f.run(&["restore", "one", pin, "copy", "4"], true);
    assert_eq!(f.read("copy"), raw);
    f.run(
        &["plan", "raw", "one", "geometry", "profile", "8", "2"],
        false,
    );
    assert_eq!(f.read("one"), f.read("multi"));
    for limit in ["0", "1", "-1", "18446744073709551616"] {
        f.run(
            &[
                "plan", "raw", "fail", "geometry", "profile", "8", "4", limit,
            ],
            false,
        );
    }
    for (prefix, workers) in [("4097", "1"), ("8", "9"), ("8", "0")] {
        f.run(
            &[
                "plan", "raw", "fail", "geometry", "profile", prefix, workers,
            ],
            false,
        );
    }
    for profile in [
        json!({"full_weight":0,"requests":[]}),
        json!({"full_weight":1,"unknown":true,"requests":[]}),
        json!({"full_weight":1,"requests":[{"start":2,"end":2,"weight":1}]}),
        json!({"full_weight":1,"requests":[{"start":2,"end":4097,"weight":1}]}),
        json!({"full_weight":1,"requests":[{"stream":2,"start":0,"end":1,"weight":1}]}),
        json!({"full_weight":1,"requests":[{"start":0,"end":1,"weight":0}]}),
        json!({"full_weight":1,"requests":vec![json!({"start":0,"end":1,"weight":1});33]}),
    ] {
        f.put("invalid", profile.to_string());
        f.run(
            &["plan", "raw", "fail", "geometry", "invalid", "0", "1"],
            false,
        );
    }
    f.put("huge", vec![b' '; 65537]);
    f.run(
        &["plan", "raw", "fail", "geometry", "huge", "0", "1"],
        false,
    );
}

#[test]
fn planner_can_trade_explicit_headroom_for_selective_reads() {
    let f = Demo::new();
    let mut raw = vec![0; 16 * 4096];
    getrandom::fill(&mut raw).unwrap();
    f.put("raw", &raw);
    f.put(
        "profile",
        json!({"full_weight":1,"requests":[{"start":79,"end":91,"weight":u32::MAX}]}).to_string(),
    );
    let base = f.run(
        &["plan", "raw", "strict", "geometry", "profile", "0", "2"],
        true,
    );
    let loose = f.run(
        &[
            "plan", "raw", "loose", "geometry", "profile", "0", "2", "70000",
        ],
        true,
    );
    assert_eq!(loose["cuts"], json!([79, 91]));
    assert_eq!(loose["budget_bytes"], 70000);
    assert!(loose["file_bytes"].as_u64().unwrap() > base["file_bytes"].as_u64().unwrap());
    assert!(
        loose["selected_cost"]
            .as_str()
            .unwrap()
            .parse::<u128>()
            .unwrap()
            < base["selected_cost"]
                .as_str()
                .unwrap()
                .parse::<u128>()
                .unwrap()
    );
    f.run(
        &[
            "restore",
            "loose",
            loose["pin"].as_str().unwrap(),
            "copy",
            "2",
        ],
        true,
    );
    assert_eq!(f.read("copy"), raw);
    // An unnecessary prefix on incompressible data costs an extra record per stream.
    let cap = base["file_bytes"].to_string();
    let tighter = f.run(
        &[
            "plan", "raw", "tight", "geometry", "profile", "8", "1", &cap,
        ],
        true,
    );
    assert!(tighter["file_bytes"].as_u64().unwrap() < tighter["baseline_bytes"].as_u64().unwrap());
    #[cfg(unix)]
    {
        for name in ["raw", "profile", "geometry"] {
            std::os::unix::fs::symlink(name, f.0.join(format!("{name}.link"))).unwrap();
            let mut args = ["plan", "raw", "fail", "geometry", "profile", "0", "1"];
            let link = format!("{name}.link");
            let pos = args.iter().position(|v| *v == name).unwrap();
            args[pos] = &link;
            f.run(&args, false);
        }
    }
}

#[test]
fn repeated_windows_larger_than_one_mib_preserve_every_stream() {
    use qatq::checkpoint::portable::living::paged::Paged;
    let f = Demo::new();
    let layers: Vec<_> = (0..48).collect();
    f.put(
        "g",
        json!({"identity":"a".repeat(64),"layers":layers,"heads":[0],"width":128,"dtype":"Bf16"})
            .to_string(),
    );
    let mut raw = vec![0; 96 * 16384];
    for (i, block) in raw.chunks_mut(16384).enumerate() {
        for (j, word) in block.chunks_exact_mut(2).enumerate() {
            word.copy_from_slice(&[j as u8, i as u8]);
        }
    }
    f.put("raw", &raw);
    let r = f.run(&["pack", "raw", "a", "g", "0", "1"], true);
    assert_eq!(r["tiles"], 96);
    let mut reader = Paged::open(&f.0.join("a"), r["pin"].as_str().unwrap()).unwrap();
    for _ in 0..5 {
        for (i, block) in raw.chunks_exact(16384).enumerate() {
            assert_eq!(reader.window(i, 0..64).unwrap(), block);
        }
    }
}
