use new::checkpoint::portable::living::*;
use old::checkpoint::portable as pb;
use std::{
    ffi::{CString, c_char, c_void},
    fs,
    path::Path,
    sync::atomic::AtomicBool,
    time::Instant,
};
const N: usize = 262144;
type Pull = unsafe extern "C" fn(*mut c_void, i32, *mut u8, *mut u8, usize) -> bool;
unsafe extern "C" {
    fn setup(model: *const c_char, raw: *mut u8);
    fn resume_step(pull: Pull, state: *mut c_void) -> i32;
    fn finish();
}
type Layers<'a> = &'a mut dyn Iterator<Item = Result<Layer, String>>;
// Test-only CPU fixture. Same-thread callback, borrowed only during resume_step.
// runtime.cpp checks host buffers, layer indices and sizes before each copy.
unsafe extern "C" fn pull(ptr: *mut c_void, index: i32, k: *mut u8, v: *mut u8, n: usize) -> bool {
    let source = unsafe { &mut *ptr.cast::<Layers>() };
    let Some(Ok(layer)) = source.next() else {
        return false;
    };
    if layer.id != index as u32 || layer.k.len() != n || layer.v.len() != n {
        return false;
    }
    unsafe {
        std::ptr::copy_nonoverlapping(layer.k.as_ptr(), k, n);
        std::ptr::copy_nonoverlapping(layer.v.as_ptr(), v, n)
    }
    true
}
fn run(mut it: Layers) -> Result<i32, String> {
    Ok(unsafe { resume_step(pull, (&raw mut it).cast()) })
}
fn sha(data: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    Sha256::digest(data)
        .iter()
        .map(|x| format!("{x:02x}"))
        .collect()
}
unsafe extern "C" fn contiguous(
    ptr: *mut c_void,
    index: i32,
    k: *mut u8,
    v: *mut u8,
    n: usize,
) -> bool {
    if n != N || !(0..24).contains(&index) {
        return false;
    }
    unsafe {
        let at = ptr.cast::<u8>().add(index as usize * 2 * N);
        std::ptr::copy_nonoverlapping(at, k, N);
        std::ptr::copy_nonoverlapping(at.add(N), v, N)
    }
    true
}
unsafe extern "C" fn sharded(
    ptr: *mut c_void,
    index: i32,
    k: *mut u8,
    v: *mut u8,
    n: usize,
) -> bool {
    let (parts, shards) = unsafe { &*ptr.cast::<(Vec<Vec<u8>>, usize)>() };
    if n != N || !(0..24).contains(&index) {
        return false;
    }
    let pos = index as usize * 2;
    let data = &parts[pos / shards][pos % shards * N..];
    if data.len() < 2 * N {
        return false;
    }
    unsafe {
        std::ptr::copy_nonoverlapping(data.as_ptr(), k, N);
        std::ptr::copy_nonoverlapping(data.as_ptr().add(N), v, N)
    }
    true
}
fn main() {
    let mut raw = vec![0; 48 * N];
    let model = CString::new(std::env::args().nth(1).unwrap()).unwrap();

    let id = sha(&fs::read(std::env::args().nth(1).unwrap()).unwrap());
    assert_eq!(
        id,
        "74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db"
    );
    unsafe { setup(model.as_ptr(), raw.as_mut_ptr()) }
    let g = Geometry {
        identity: id.clone(),
        layers: (0..24).collect(),
        heads: vec![0, 1],
        width: 64,
        dtype: Precision::F16,
    };
    let layout = |start: usize, end: usize| {
        let spans = (start..end)
        .map(|i| {
            format!(
                r#"{{"name":"kv{i}","first_token":0,"token_count":1024,"len":{N},"dtype":"f16"}}"#
            )
        })
        .collect::<Vec<_>>()
        .join(",");
        let map = format!(
            r#"{{"version":1,"identity":{{"runtime":"llama","kv_layout":"row","position_semantics":"absolute","model_sha256":"{id}"}},"spans":[{spans}]}}"#
        );
        map
    };
    let map = layout(0, 48);
    let base = pb::pack(map.as_bytes(), &raw, None).unwrap();
    let pin = sha(&base);
    let path = Path::new("target").join(format!("cpu-{}", std::process::id()));
    let store = Store::create(&path).unwrap();
    let file = path.join("pb");
    fs::write(&file, &base).unwrap();
    let tails = raw.chunks(N).collect::<Vec<_>>();
    let root = store.append(None, &g, &tails, 1024).unwrap();
    let dense = Store::create(&path.join("dense")).unwrap();
    let trial = Instant::now();
    let planned = dense
        .append_with(None, &g, &tails, 1024, Some(Policy::default()))
        .unwrap();
    println!("plan_us {}", trial.elapsed().as_micros());
    println!(
        "sizes {id} {} {} {} {:?}",
        base.len() + 32,
        root.written + 32,
        planned.written + 32,
        planned.plan
    );
    for (i, chunk) in tails.iter().enumerate() {
        let mut out = vec![0; N];
        dense
            .snapshot(&planned.pin)
            .unwrap()
            .restore_into(i, &mut out)
            .unwrap();
        assert_eq!(*chunk, out)
    }
    let cancel = AtomicBool::new(false);
    if std::env::var_os("FIRST_LAYER_ONLY").is_some() {
        for jobs in 1..=4 {
            for r in 0..24 {
                let start = Instant::now();
                let first = store
                    .snapshot(&root.pin)
                    .unwrap()
                    .with_workers(jobs, 1, &cancel, |it| {
                        let layer = it.next().ok_or("no layer")??;
                        let us = start.elapsed().as_micros();
                        assert_eq!(layer.id, 0);
                        assert_eq!(layer.k, tails[0]);
                        assert_eq!(layer.v, tails[1]);
                        for x in it {
                            x?;
                        }
                        Ok(us)
                    })
                    .unwrap();
                println!("{jobs},{r},{first}");
            }
        }
    } else {
        for jobs in [1, 2, 3, 4] {
            let shards = 48 / jobs;
            let parts: Vec<_> = raw
                .chunks(shards * N)
                .enumerate()
                .map(|(i, x)| {
                    let b =
                        pb::pack(layout(i * shards, (i + 1) * shards).as_bytes(), x, None).unwrap();
                    let path = path.join(format!("shard{jobs}-{i}"));
                    fs::write(&path, &b).unwrap();
                    (path, sha(&b))
                })
                .collect();
            for r in 0..24 {
                for offset in 0..6 {
                    let arm = if (r / 6) % 2 == 0 {
                        (r + offset) % 6
                    } else {
                        (r + 6 - offset) % 6
                    };
                    let t = Instant::now();
                    let token = match arm {
                        0 => {
                            let bytes = fs::read(&file).unwrap();
                            let data = pb::Bundle::open(&bytes, &pin, None)
                                .unwrap()
                                .restore()
                                .unwrap();
                            Ok(unsafe { resume_step(contiguous, data.as_ptr().cast_mut().cast()) })
                        }
                        1 => {
                            let s = store.snapshot(&root.pin).unwrap();
                            let layers = s
                                .with_workers(jobs, 1, &cancel, |it| {
                                    it.collect::<Result<Vec<_>, _>>()
                                })
                                .unwrap();
                            run(&mut layers.into_iter().map(Ok))
                        }
                        3 => dense
                            .snapshot(&planned.pin)
                            .unwrap()
                            .with_workers(jobs, 1, &cancel, run),
                        4 => Ok(unsafe { resume_step(contiguous, raw.as_mut_ptr().cast()) }),
                        5 => {
                            let restored = std::thread::scope(|scope| {
                                let tasks: Vec<_> = parts
                                    .iter()
                                    .map(|(f, p)| {
                                        scope.spawn(move || {
                                            let bytes = fs::read(f).unwrap();
                                            pb::Bundle::open(&bytes, p, None)
                                                .unwrap()
                                                .restore()
                                                .unwrap()
                                        })
                                    })
                                    .collect();
                                tasks
                                    .into_iter()
                                    .map(|t| t.join().unwrap())
                                    .collect::<Vec<_>>()
                            });
                            let ctx = (restored, shards);
                            Ok(unsafe { resume_step(sharded, (&raw const ctx).cast_mut().cast()) })
                        }
                        _ => store
                            .snapshot(&root.pin)
                            .unwrap()
                            .with_workers(jobs, 1, &cancel, run),
                    }
                    .unwrap();
                    println!("{jobs},{r},{arm},{},{token}", t.elapsed().as_micros());
                }
            }
        }
    }
    unsafe { finish() }
    drop(dense);
    drop(store);
    fs::remove_dir_all(path).unwrap();
}
