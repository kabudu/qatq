// Compile only via build.sh on macOS. All FFI checks are fail-stop in this disposable process.
use new::checkpoint::portable::living::*;
use old::checkpoint::portable as pb;
use sha2::{Digest, Sha256};
use std::{
    ffi::{CString, c_char, c_void},
    fs::{self, File},
    io::Read,
    os::fd::AsRawFd,
    path::{Path, PathBuf},
    sync::atomic::AtomicBool,
    time::Instant,
};
type Pull = unsafe extern "C" fn(*mut c_void, i32, *mut u8, *mut u8, usize) -> bool;
unsafe extern "C" {
    fn setup(
        file: *const c_char,
        raw: *mut u8,
        capacity: usize,
        tokens: usize,
        layers: usize,
        stride: usize,
    );
    fn reset();
    fn resume_step(cb: Pull, user: *mut c_void) -> i32;
    fn finish();
    fn disk_bytes() -> u64;
    fn pages(fd: i32, n: usize, invalidate: i32) -> usize;
}
enum Input<'a> {
    Contiguous(&'a [u8]),
    Parts(&'a [Vec<u8>], usize),
    Sequence(&'a mut dyn Iterator<Item = Result<Layer, String>>),
}
// C++ invokes this only on the calling thread while step holds the exclusive
// borrow of Input, with two disjoint host cache ranges checked in cold.cpp.
unsafe extern "C" fn pull(ptr: *mut c_void, i: i32, k: *mut u8, v: *mut u8, n: usize) -> bool {
    let src = unsafe { &mut *ptr.cast::<Input>() };
    let i = usize::try_from(i).unwrap();
    let layer;
    let (a, b) = match src {
        Input::Sequence(it) => {
            layer = it.next().unwrap().unwrap();
            assert_eq!(layer.id as usize, i);
            (layer.k.as_slice(), layer.v.as_slice())
        }
        Input::Contiguous(x) => x[i * 2 * n..(i + 1) * 2 * n].split_at(n),
        Input::Parts(parts, count) => {
            let pos = i % *count * 2 * n;
            parts[i / *count][pos..pos + 2 * n].split_at(n)
        }
    };
    assert_eq!((a.len(), b.len()), (n, n));
    unsafe {
        std::ptr::copy_nonoverlapping(a.as_ptr(), k, n);
        std::ptr::copy_nonoverlapping(b.as_ptr(), v, n)
    }
    true
}
fn step(mut input: Input) -> i32 {
    unsafe { resume_step(pull, (&raw mut input).cast()) }
}
fn sha(x: &[u8]) -> String {
    Sha256::digest(x)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}
fn residency(files: &[PathBuf], evict: bool) -> usize {
    files
        .iter()
        .map(|path| {
            let f = File::open(path).unwrap();
            let n = f.metadata().unwrap().len() as usize;
            unsafe { pages(f.as_raw_fd(), n, i32::from(evict)) }
        })
        .sum()
}
fn main() {
    let args: Vec<_> = std::env::args().collect();
    let model = &args[1];
    let rounds: usize = args[2].parse().unwrap();
    let seed: usize = args[3].parse().unwrap();
    let mut file = File::open(model).unwrap();
    let mut h = Sha256::new();
    let mut buf = [0; 65536];
    loop {
        let n = file.read(&mut buf).unwrap();
        if n == 0 {
            break;
        }
        h.update(&buf[..n])
    }
    let id: String = h.finalize().iter().map(|b| format!("{b:02x}")).collect();
    let (name, tokens, layers, heads, width) = match id.as_str() {
        "74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db" => {
            ("qwen", 1024, 24usize, 2, 64)
        }
        "2e8040ceae7815abe0dcb3540b9995eaa1fa0d2ca9e797d0a635ae4433c68c2d" => {
            ("smol", 1024, 30, 3, 64)
        }
        "3c168af1dea0a414299c7d9077e100ac763370e5a98b3c53801a958a47f0a5db" => {
            ("phi", 512, 32, 8, 128)
        }
        _ => panic!("unrecognized fixture"),
    };
    let stride = heads * width * 2;
    let n = tokens * stride;
    let mut raw = vec![0; 2 * layers * n];
    let path = CString::new(model.as_bytes()).unwrap();
    unsafe {
        setup(
            path.as_ptr(),
            raw.as_mut_ptr(),
            raw.len(),
            tokens,
            layers,
            stride,
        )
    }
    let g = Geometry {
        identity: id.clone(),
        layers: (0..layers as u32).collect(),
        heads: (0..heads as u32).collect(),
        width,
        dtype: Precision::F16,
    };
    let folder = Path::new("target").join(format!("cold-{}", std::process::id()));
    assert_eq!(
        sha(&fs::read("target/data/prompt").unwrap()),
        "0cb17134c5e22bbbe2274d1f47737c75545386a8822a4f662b400cc964ac1b38"
    );
    let fast = Store::create(&folder).unwrap();
    let inputs = raw.chunks_exact(n).collect::<Vec<_>>();
    let mut packs = Vec::new();
    let mut sets: Vec<Vec<PathBuf>> = vec![vec![]; 7];
    for (arm, per) in [(0, layers), (5, layers.div_ceil(4))] {
        let mut hashes = vec![];
        for (i, x) in raw.chunks(per * 2 * n).enumerate() {
            let spans=(0..x.len()/n).map(|j|format!(r#"{{"name":"kv{}","first_token":0,"token_count":{tokens},"len":{n},"dtype":"f16"}}"#,i*2*per+j)).collect::<Vec<_>>().join(",");
            let json = format!(
                r#"{{"version":1,"identity":{{"runtime":"llama","kv_layout":"row","position_semantics":"absolute","model_sha256":"{id}"}},"spans":[{spans}]}}"#
            );
            let bytes = pb::pack(json.as_bytes(), x, None).unwrap();
            let pin = sha(&bytes);
            assert_eq!(
                pb::Bundle::open(&bytes, &pin, None)
                    .unwrap()
                    .restore()
                    .unwrap(),
                x
            );
            let p = folder.join(format!("p{arm}-{i}"));
            fs::write(&p, &bytes).unwrap();
            sets[arm].push(p);
            hashes.push(pin);
        }
        packs.push(hashes);
    }
    let file = folder.join("raw");
    fs::write(&file, &raw).unwrap();
    sets[4].push(file);
    let root = fast.append(None, &g, &inputs, tokens).unwrap();

    let snapshot = fast.snapshot(&root.pin).unwrap();
    let plain = folder.join("plain");
    let best = folder.join("best");
    let pin = snapshot.seal(&plain).unwrap();
    let choice = snapshot.seal_adaptive_llama(&best).unwrap();
    assert_eq!(choice.portable_bytes, sets[0][0].metadata().unwrap().len());
    assert_eq!(
        best.metadata().unwrap().len(),
        choice.portable_bytes.min(choice.sealed_bytes)
    );
    eprintln!("selection {choice:?}");
    sets[1].push(plain);
    sets[3].push(best);
    for (arm, key) in [(1, &pin), (3, &choice.pin)] {
        if arm == 3 && choice.is_portable() {
            assert_eq!(key, &packs[0][0]);
            assert_eq!(
                fs::read(&sets[3][0]).unwrap(),
                fs::read(&sets[0][0]).unwrap()
            );
            continue;
        }
        let a = Sealed::open(&sets[arm][0], key).unwrap();
        assert_eq!(a.geometry(), &g);
        assert_eq!(a.tokens(), tokens);
        a.with_workers(4, 1, &AtomicBool::new(false), |it| {
            for i in 0..layers {
                let layer = it.next().unwrap()?;
                assert_eq!(layer.id as usize, i);
                assert_eq!(layer.k, inputs[i * 2]);
                assert_eq!(layer.v, inputs[i * 2 + 1]);
            }
            Ok(())
        })
        .unwrap();
    }
    for (s, p, dir, arm) in [(&fast, &root, &folder, 2)] {
        let snap = s.snapshot(&p.pin).unwrap();
        for (i, x) in inputs.iter().enumerate() {
            let mut y = vec![0; n];
            snap.restore_into(i, &mut y).unwrap();
            assert_eq!(y, *x)
        }
        for entry in fs::read_dir(dir).unwrap() {
            let e = entry.unwrap();
            let f = e.file_name();
            let f = f.to_str().unwrap();
            if f.starts_with("b-") || f.starts_with("g-") {
                sets[arm].push(e.path())
            }
        }
    }

    for arm in [2] {
        assert_eq!(
            sets[arm]
                .iter()
                .filter(|p| p.file_name().unwrap().to_str().unwrap().starts_with("g-"))
                .count(),
            1
        );
    }
    let blocks: Vec<u64> = sets
        .iter()
        .map(|ps| {
            ps.iter()
                .map(|p| p.metadata().unwrap().len().next_multiple_of(4096))
                .sum()
        })
        .collect();
    let required: Vec<usize> = sets
        .iter()
        .map(|ps| {
            ps.iter()
                .map(|p| p.metadata().unwrap().len().div_ceil(16384) as usize)
                .sum()
        })
        .collect();
    for paths in &sets {
        for p in paths {
            File::open(p).unwrap().sync_all().unwrap()
        }
    }
    let cancel = AtomicBool::new(false);
    let load = |file: &Path, pin: &str| {
        let bytes = fs::read(file).unwrap();
        pb::Bundle::open(&bytes, pin, None)
            .unwrap()
            .restore()
            .unwrap()
    };
    let bytes: Vec<u64> = sets
        .iter()
        .map(|ps| ps.iter().map(|p| p.metadata().unwrap().len()).sum())
        .collect();
    eprintln!("fixture {name} {id} {} {bytes:?}", sha(&raw));
    eprintln!("blocks {blocks:?}, pages {required:?}");
    for r in 0..rounds {
        // Each arm appears once per pass, seven operations apart. Rotate
        // in both directions over the 14 measured rounds after warmup.
        for pass in 0..2 {
            for k in 0..7 {
                let arm = if (r.saturating_sub(1) / 7 + seed) % 2 == 0 {
                    (r + k + seed) % 7
                } else {
                    (r + 7 - k + seed) % 7
                };
                let paths = &sets[arm];

                let cold = (r + seed + arm + pass) % 2 == 0;
                if !cold {
                    for path in paths {
                        std::hint::black_box(fs::read(path).unwrap());
                    }
                }
                unsafe { reset() }
                let before = residency(paths, cold);
                assert_eq!(before, if cold { 0 } else { required[arm] });
                let initial = unsafe { disk_bytes() };
                let start = Instant::now();
                let token = match arm {
                    0 => step(Input::Contiguous(&load(&paths[0], &packs[0][0]))),
                    3 if choice.is_portable() => {
                        step(Input::Contiguous(&load(&paths[0], &choice.pin)))
                    }
                    1 | 3 => Sealed::open(&paths[0], if arm == 1 { &pin } else { &choice.pin })
                        .unwrap()
                        .with_workers(4, 1, &cancel, |it| Ok(step(Input::Sequence(it))))
                        .unwrap(),
                    2 => {
                        let (store, pin) = (&fast, &root.pin);
                        store
                            .snapshot(pin)
                            .unwrap()
                            .with_workers(4, 1, &cancel, |it| Ok(step(Input::Sequence(it))))
                            .unwrap()
                    }
                    4 => step(Input::Contiguous(&fs::read(&paths[0]).unwrap())),
                    5 => {
                        let shards = std::thread::scope(|s| {
                            let tasks: Vec<_> = paths
                                .iter()
                                .zip(&packs[1])
                                .map(|(p, h)| s.spawn(move || load(p, h)))
                                .collect();
                            tasks
                                .into_iter()
                                .map(|t| t.join().unwrap())
                                .collect::<Vec<_>>()
                        });
                        step(Input::Parts(&shards, layers.div_ceil(4)))
                    }
                    _ => step(Input::Contiguous(&raw)),
                };
                let us = start.elapsed().as_micros();
                let read = unsafe { disk_bytes() } - initial;
                let after = residency(paths, false);
                assert_eq!(after, required[arm]);
                if cold {
                    assert!(read >= bytes[arm])
                }
                println!(
                    "{name},{seed},{r},{arm},{cold},{us},{token},{before},{after},{read},{}",
                    bytes[arm]
                );
            }
        }
    }
    unsafe { finish() }
    drop(fast);

    fs::remove_dir_all(folder).unwrap();
}
