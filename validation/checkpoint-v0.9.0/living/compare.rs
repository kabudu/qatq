use new::checkpoint::portable::living::*;
use old::checkpoint::portable as pb;
use std::{fs, path::Path, time::Instant};
fn sha(data: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    Sha256::digest(data)
        .iter()
        .map(|x| format!("{x:02x}"))
        .collect()
}
fn main() {
    let root = Path::new("target").join(format!("measure-{}", std::process::id()));
    fs::create_dir(&root).unwrap();
    for ty in ["f16", "bf16"] {
        let load = |i| {
            let x = fs::read(format!("target/data/{ty}{i}")).unwrap();
            [0, 2, 1, 3].map(|j| x[j << 20..(j + 1) << 20].to_vec())
        };
        let g = Geometry {
            identity: sha(&fs::read(format!("target/data/{ty}")).unwrap()),
            dtype: if ty == "f16" {
                Precision::F16
            } else {
                Precision::Bf16
            },
            layers: vec![0, 15],
            heads: (0..8).collect(),
            width: 128,
        };
        let layout = |n: usize| {
            let id = &g.identity;
            let spans=["k0","v0","k15","v15"].map(|k|format!(r#"{{"name":"{k}","first_token":0,"token_count":{n},"len":{},"dtype":"{ty}"}}"#,n*2048)).join(",");
            format!(
                r#"{{"version":1,"identity":{{"runtime":"llama","kv_layout":"row","position_semantics":"absolute","model_sha256":"{id}"}},"spans":[{spans}]}}"#
            )
        };
        let from = |n: usize| n * 2048;
        let verify = |store: &Store, pin: &str, tensors: &[&[u8]]| {
            let snap = store.snapshot(pin).unwrap();
            for (i, a) in tensors.iter().enumerate() {
                let mut out = vec![0; a.len()];
                snap.restore_into(i, &mut out).unwrap();
                assert_eq!(*a, out)
            }
        };
        for i in [6, 7, 8, 9] {
            let x = load(i);
            let tails = x.each_ref().map(Vec::as_slice);
            let raw = tails.concat();
            let t = Instant::now();
            let old = pb::pack(layout(512).as_bytes(), &raw, None).unwrap();
            let us = t.elapsed().as_micros();
            assert_eq!(
                pb::Bundle::open(&old, &sha(&old), None)
                    .unwrap()
                    .restore()
                    .unwrap(),
                raw
            );
            for dense in [false, true] {
                let s = Store::create(&root.join(format!("{ty}-{i}-{dense}"))).unwrap();
                let t = Instant::now();
                let q = s
                    .append_with(None, &g, &tails, 512, dense.then(Policy::default))
                    .unwrap();
                let dt = t.elapsed().as_micros();
                verify(&s, &q.pin, &tails);
                println!(
                    "solo {ty} {i} {dense} {} {} {us} {dt} {:?}",
                    old.len() + 32,
                    q.written + 32,
                    q.plan.counts
                );
            }
        }
        let x = load(0);
        for prefix in [384, 504] {
            let s = Store::create(&root.join(format!("{ty}-{prefix}"))).unwrap();
            let first = x.each_ref().map(|a| &a[..from(prefix)]);
            let base = pb::pack(layout(prefix).as_bytes(), &first.concat(), None).unwrap();
            let basepin = sha(&base);
            let anchor = pb::Bundle::open(&base, &basepin, None).unwrap();
            let q = s.append(None, &g, &first, 512).unwrap();
            let mut independent = 0;
            let mut linked = base.len() + 32;
            let mut branched = q.written + 32;
            for i in [0, 2, 3, 4, 5, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21] {
                let y = load(i);
                let tails = y.each_ref().map(|a| &a[from(prefix)..]);
                let input: [Vec<u8>; 4] = std::array::from_fn(|j| [first[j], tails[j]].concat());
                if prefix == 384 {
                    assert_eq!(input, y)
                }
                let raw = input.concat();
                let old = pb::pack(layout(512).as_bytes(), &raw, None).unwrap();
                independent += old.len() + 32;
                let dep = pb::pack(layout(512).as_bytes(), &raw, Some(&anchor)).unwrap();
                linked += dep.len() + 32;
                assert_eq!(
                    pb::Bundle::open(&dep, &sha(&dep), Some(&anchor))
                        .unwrap()
                        .restore()
                        .unwrap(),
                    raw
                );
                let branch = s.append(Some(&q.pin), &g, &tails, 512).unwrap();
                branched += branch.written + 32;
                verify(&s, &branch.pin, &input.each_ref().map(Vec::as_slice));
            }
            println!("fork {ty} {prefix} {independent} {linked} {branched}");
        }
        let s = Store::create(&root.join(ty)).unwrap();
        let first = x.each_ref().map(|a| &a[..from(384)]);
        let base = pb::pack(layout(384).as_bytes(), &first.concat(), None).unwrap();
        let anchor = pb::Bundle::open(&base, &sha(&base), None).unwrap();
        let mut q = s.append(None, &g, &first, 512).unwrap();
        println!("initial {ty} {} {}", base.len() + 32, q.written + 32);
        for n in (392..=512).step_by(8) {
            let parts = x.each_ref().map(|v| &v[..from(n)]);
            let tails = x.each_ref().map(|v| &v[from(n - 8)..from(n)]);
            let raw = parts.concat();
            let old = pb::pack(layout(n).as_bytes(), &raw, None).unwrap();
            let dep = pb::pack(layout(n).as_bytes(), &raw, Some(&anchor)).unwrap();
            assert_eq!(
                pb::Bundle::open(&dep, &sha(&dep), Some(&anchor))
                    .unwrap()
                    .restore()
                    .unwrap(),
                raw
            );
            let t = Instant::now();
            q = s.append(Some(&q.pin), &g, &tails, 512).unwrap();
            let us = t.elapsed().as_micros();
            verify(&s, &q.pin, &parts);
            println!(
                "append {ty} {n} {} {} {} {us}",
                old.len() + 32,
                dep.len() + 32,
                q.written + 32
            );
        }
    }
    fs::remove_dir_all(root).unwrap();
}
