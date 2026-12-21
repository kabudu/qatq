use super::*;
struct Temp(PathBuf);
impl Temp {
    fn new() -> Self {
        let p = std::env::temp_dir().join(format!("qatq-lg-{:x}", getrandom::u64().unwrap()));
        fs::create_dir(&p).unwrap();
        Self(p)
    }
    fn store(&self, name: &str) -> Store {
        Store::create(&self.0.join(name)).unwrap()
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn shape() -> Geometry {
    Geometry {
        identity: "b".repeat(64),
        dtype: Precision::Bf16,
        layers: vec![3, 9],
        heads: vec![1, 4],
        width: 2,
    }
}
#[test]
fn generation() {
    let d = Temp::new();
    let s = d.store("s");
    assert!(Store::open(&s.path).is_err());
    let g = shape();
    let a = [1u8; 80];
    let b = [2u8; 8];
    let p = s.append(None, &g, &[a.as_slice(); 4], 3).unwrap();
    assert!(s.append(Some(&p.pin), &g, &[&b[..7]; 4], 1).is_err());
    let q = s.append(Some(&p.pin), &g, &[b.as_slice(); 4], 3).unwrap();
    let mut out = [0; 88];
    let snap = s.snapshot(&q.pin).unwrap();
    snap.restore_into(3, &mut out).unwrap();
    assert_eq!(out, [a.as_slice(), &b].concat().as_slice());
    let last = snap.m.streams[3].last().unwrap();
    fs::write(s.path.join(format!("b-{}", last.object)), [1]).unwrap();
    out.fill(5);
    assert!(snap.restore_into(3, &mut out).is_err());
    assert_eq!(out, [5; 88]);
    drop(s);
    let s = Store::open(&d.0.join("s")).unwrap();
    let mut old = [0; 80];
    s.snapshot(&p.pin)
        .unwrap()
        .restore_into(0, &mut old)
        .unwrap();
    assert_eq!(old, a);
    assert!(s.snapshot("../escape").is_err());
}
#[test]
fn branches() {
    let d = Temp::new();
    let mut s = d.store("a");
    let dst = d.store("b");
    let g = shape();
    let a: Vec<_> = (0..80).collect();
    let p = s.append(None, &g, &[a.as_slice(); 4], 4).unwrap();
    let fork = s.snapshot(&p.pin).unwrap().prefix(5).unwrap();
    let mut pins = vec![];
    for j in 0..32 {
        let b = [j; 16];
        let q = s
            .append(Some(&fork.pin), &g, &[b.as_slice(); 4], 2)
            .unwrap();
        pins.push(q.pin)
    }
    s.forget(&p.pin).unwrap();
    s.forget(&fork.pin).unwrap();
    for p in &pins[1..] {
        s.forget(p).unwrap();
    }
    let q = s.snapshot(&pins[0]).unwrap().export(&dst).unwrap();
    s.forget(&q.pin).unwrap();
    let mut out = [0; 56];
    dst.snapshot(&q.pin)
        .unwrap()
        .restore_into(0, &mut out)
        .unwrap();
    assert_eq!(&out[..40], &a[..40]);
    assert_eq!(&out[40..], &[0; 16]);
}
#[test]
fn bit_patterns() {
    let raw: Vec<u8> = (0..=u16::MAX).flat_map(u16::to_le_bytes).collect();
    for dtype in [Precision::Bf16, Precision::F16] {
        let mut g = shape();
        g.dtype = dtype;
        let mut other = raw.clone();
        other.reverse();
        for tag in 0..=9 {
            let data = codec::trial(&raw, tag, &g, Some(&other)).unwrap();
            assert_eq!(
                codec::decode(&data, raw.len(), &g, Some(&other)).unwrap(),
                raw
            );
            assert!(codec::decode(&data[0..data.len() - 1], raw.len(), &g, Some(&other)).is_err());
        }
    }
}
#[test]
fn planned() {
    let d = Temp::new();
    let mut s = d.store("planned");
    let g = shape();
    let mut random = vec![0u8; 8192];
    getrandom::fill(&mut random).unwrap();
    let mut near = random.clone();
    near[5] ^= 3;
    let tails = [random.as_slice(), &random, &near, &near];
    for policy in [
        Policy {
            max_decode_ns: Some(0),
            max_tile_work: None,
        },
        Policy {
            max_decode_ns: None,
            max_tile_work: Some(1),
        },
    ] {
        assert!(s.append_with(None, &g, &tails, 1024, Some(policy)).is_err());
    }
    let q = s
        .append_with(None, &g, &tails, 1024, Some(Policy::default()))
        .unwrap();
    assert_eq!(q.plan.counts[5], 2);
    let file = d.0.join("independent.lp");
    let pin = s.snapshot(&q.pin).unwrap().seal(&file).unwrap();
    let sealed = Sealed::open(&file, &pin).unwrap();
    for (i, expected) in tails.iter().enumerate() {
        let mut out = vec![42; expected.len()];
        sealed.restore_into(i, &mut out).unwrap();
        assert_eq!(&out, expected);
    }
    let patched = s.snapshot(&q.pin).unwrap().replace(0, 1, &[99; 8]).unwrap();
    let snap = s.snapshot(&patched.pin).unwrap();
    let mut bytes = vec![0; 8192];
    snap.restore_into(2, &mut bytes).unwrap();
    assert_eq!(bytes, near);
    snap.restore_into(0, &mut bytes).unwrap();
    assert_eq!(&bytes[8..16], &[99; 8]);
    assert!(snap.replace(0, usize::MAX, &[2; 8]).is_err());
    assert_eq!(q.plan.counts[0], 2);
    let fork = s.snapshot(&q.pin).unwrap().prefix(1000).unwrap();
    s.collect().unwrap();
    let mut out = vec![0; 8000];
    s.snapshot(&fork.pin)
        .unwrap()
        .restore_into(3, &mut out)
        .unwrap();
    assert_eq!(out, near[..8000]);
    let mut out = vec![0; 8192];
    s.snapshot(&q.pin)
        .unwrap()
        .restore_into(2, &mut out)
        .unwrap();
    assert_eq!(out, near);
}
#[test]
fn paged_transform() {
    let d = Temp::new();
    let mut s = d.store("s");
    let g = shape();
    let a: Vec<u8> = (0..648).map(|i| i as u8).collect();
    let mut b = a.clone();
    b.reverse();
    let p = s.append(None, &g, &[&a, &a, &b, &a], 2).unwrap();
    let snap = s.snapshot(&p.pin).unwrap();
    let q = snap
        .transform(
            &s,
            Transform {
                layers: vec![9],
                heads: vec![4, 1],
                tile_rows: 9,
                mode: Mode::Reuse,
            },
        )
        .unwrap();
    let copied = snap
        .transform(
            &s,
            Transform {
                layers: vec![3],
                heads: vec![1, 4],
                tile_rows: 2,
                mode: Mode::Reuse,
            },
        )
        .unwrap();
    assert_eq!(copied.copied, 82);
    s.forget(&p.pin).unwrap();
    assert!(s.collect().unwrap() > 0);
    let mut out = vec![0; 648];
    s.snapshot(&q.pin)
        .unwrap()
        .restore_into(0, &mut out)
        .unwrap();
    for row in b.chunks_exact_mut(8) {
        row.rotate_left(4)
    }
    assert_eq!(out, b);
    s.snapshot(&copied.pin)
        .unwrap()
        .restore_into(0, &mut out)
        .unwrap();
    assert_eq!(out, a);
}

#[test]
#[ignore = "100 GiB logical transformation, run explicitly under time -l"]
fn living_large() {
    let d = Temp::new();
    let s = d.store("s");
    let dst = d.store("dst");
    let g = Geometry {
        layers: (0..50).collect(),
        heads: vec![0; 1],
        width: 1024,
        ..shape()
    };
    let raw: Vec<_> = (0..100).map(|i| vec![i; TILE]).collect();
    let input: Vec<_> = raw.iter().map(Vec::as_slice).collect();
    let p = s.append(None, &g, &input, 512).unwrap();
    drop(input);
    drop(raw);
    let mut m = s.snapshot(&p.pin).unwrap().m;
    for stream in &mut m.streams {
        stream.resize(1024, stream[0].clone())
    }
    m.tokens *= 1024;
    let q = s.commit(m, Commit::default()).unwrap();
    let snap = s.snapshot(&q.pin).unwrap();
    let r = snap
        .transform(
            &dst,
            Transform {
                layers: g.layers.into_iter().rev().collect(),
                heads: g.heads,
                tile_rows: 512,
                mode: Mode::Reuse,
            },
        )
        .unwrap();
    assert_eq!(r.copied, 102400);
    let result = dst.snapshot(&r.pin).unwrap();
    for (i, stream) in result.m.streams.iter().enumerate() {
        let old = &snap.m.streams[98 - i / 2 * 2 + i % 2];
        assert!(
            stream
                .iter()
                .zip(old)
                .all(|(x, y)| x.raw == y.raw && x.object == y.object)
        );
        assert_eq!(
            result.unpack(i, 0).unwrap(),
            vec![(98 - i / 2 * 2 + i % 2) as u8; TILE]
        );
    }
}
#[test]
fn progressive() {
    use std::sync::atomic::{AtomicBool, Ordering};
    let d = Temp::new();
    let s = d.store("s");
    let a = [7; 256];
    let g = shape();
    let p = s.append(None, &g, &[&a, &a, &a, &[8; 256]], 4).unwrap();
    let snap = s.snapshot(&p.pin).unwrap();
    let cancel = AtomicBool::new(false);
    for ahead in [0, 1, 8] {
        snap.with_layers(ahead, &cancel, |it| {
            for x in it {
                assert_eq!(x?.k, a)
            }
            Ok(())
        })
        .unwrap();
        assert!(snap.with_layers(ahead, &cancel, |_| Ok(())).is_err());
    }
    assert!(
        snap.with_layers(0, &cancel, |it| {
            let _ = it.next();
            cancel.store(true, Ordering::Release);
            Ok(())
        })
        .is_err()
    );
    cancel.store(false, Ordering::Release);
    let bad = &snap.m.streams[3][7];
    fs::write(s.path.join(format!("b-{}", bad.object)), [0]).unwrap();
    let mut seen = vec![];
    assert!(
        snap.with_layers(1, &cancel, |it| {
            for l in it {
                seen.push(l?.id)
            }
            Ok(())
        })
        .is_err()
    );
    assert_eq!(seen, [3]);
}
#[test]
fn reject_tampering_and_preserve_pages() {
    let d = Temp::new();
    let mut s = d.store("s");
    let a = vec![3; 512];
    let g = shape();
    let p = s.append(None, &g, &[a.as_slice(); 4], 2).unwrap();
    let q = s.append(Some(&p.pin), &g, &[&a[..8]; 4], 1).unwrap();
    let snap = s.snapshot(&q.pin).unwrap();
    let mut out = vec![0; 520];
    snap.restore_into(0, &mut out).unwrap();
    assert_eq!(out, vec![3; 520]);
    let page = snap.m.pages[0][0].clone();
    let mut manifest: Manifest =
        serde_json::from_slice(&fs::read(s.path.join(format!("g-{}", q.pin))).unwrap()).unwrap();
    let publish = |m: &Manifest| {
        let bytes = serde_json::to_vec(m).unwrap();
        let id = digest(&bytes);
        fs::write(s.path.join(format!("g-{id}")), bytes).unwrap();
        id
    };
    manifest.streams[0][0].raw = "0".repeat(64);
    let bad = publish(&manifest);
    out.fill(55);
    assert!(s.snapshot(&bad).unwrap().restore_into(0, &mut out).is_err());
    assert_eq!(out, vec![55; 520]);
    manifest.streams[0][0].rows = usize::MAX;
    assert!(s.snapshot(&publish(&manifest)).is_err());
    manifest.pages[0][0] = "../x".into();
    assert!(s.snapshot(&publish(&manifest)).is_err());
    fs::write(s.path.join(format!("b-{page}")), [0]).unwrap();
    assert!(s.snapshot(&p.pin).is_err());
    assert!(s.collect().is_err());
}
#[test]
fn concurrent_commit_and_cancel() {
    use std::sync::atomic::AtomicBool;
    let d = Temp::new();
    let s = d.store("s");
    let g = shape();
    let x = vec![42; 8192];
    let pins = std::thread::scope(|scope| {
        let tasks: Vec<_> = (0..4)
            .map(|_| scope.spawn(|| s.append(None, &g, &[x.as_slice(); 4], 128).unwrap().pin))
            .collect();
        tasks
            .into_iter()
            .map(|t| t.join().unwrap())
            .collect::<Vec<_>>()
    });
    assert!(pins.iter().all(|p| p == &pins[0]));
    let snap = s.snapshot(&pins[0]).unwrap();
    let cancel = AtomicBool::new(false);
    for jobs in [1, 2, 8] {
        assert!(
            snap.with_workers(jobs, 0, &cancel, |_| Err::<(), _>("cancel".into()))
                .is_err()
        );
        assert!(
            std::panic::catch_unwind(|| snap.with_workers(jobs, 0, &cancel, |_| -> Fallible<()> {
                panic!("consumer aborted")
            }))
            .is_err()
        );
    }
    assert!(snap.with_workers(9, 0, &cancel, |_| Ok(())).is_err());
}

#[test]
fn layer_budget_includes_keys_and_values() {
    use std::sync::atomic::AtomicBool;
    let d = Temp::new();
    let s = d.store("budget");
    let g = Geometry {
        layers: vec![0],
        heads: vec![0],
        width: 512,
        ..shape()
    };
    // With two zero-depth workers, count two producers and one consumer.
    // Only test preflight. The callback deliberately declines every layer.
    let raw = vec![0u8; TILE];
    let first = s.append(None, &g, &[&raw, &raw], 1024).unwrap();
    let mut m = s.snapshot(&first.pin).unwrap().m;
    for count in [21, 22] {
        for stream in &mut m.streams {
            stream.resize(count, stream[0].clone());
        }
        m.tokens = count * 1024;
        let pin = s.commit(m.clone(), Commit::default()).unwrap().pin;
        let snap = s.snapshot(&pin).unwrap();
        let mut entered = false;
        let result = snap.with_workers(2, 0, &AtomicBool::new(false), |_| {
            entered = true;
            Err::<(), _>("stop".into())
        });
        assert!(result.is_err());
        assert_eq!(entered, count == 21);
    }
    for count in [32, 33] {
        for stream in &mut m.streams {
            stream.resize(count, stream[0].clone());
        }
        m.tokens = count * 1024;
        let pin = s.commit(m.clone(), Commit::default()).unwrap().pin;
        let file = d.0.join(format!("budget{count}"));
        if count == 33 {
            assert!(
                s.snapshot(&pin)
                    .unwrap()
                    .seal_adaptive_llama(&file)
                    .is_err()
            );
            assert!(!file.exists());
        }
        let key = s.snapshot(&pin).unwrap().seal(&file).unwrap();
        let a = Sealed::open(&file, &key).unwrap();
        let mut entered = false;
        let result = a.with_workers(1, 0, &AtomicBool::new(false), |_| {
            entered = true;
            Ok(())
        });
        assert!(result.is_err());
        assert_eq!(entered, count == 32);
    }
}

#[test]
fn live_set_limit_never_partially_sweeps() {
    let d = Temp::new();
    let mut s = d.store("limit");
    let data = [3; 32 * 8];
    let live = s.append(None, &shape(), &[data.as_slice(); 4], 1).unwrap();
    let orphan = s.path.join(format!("b-{}", digest(b"abandoned")));
    fs::write(&orphan, b"abandoned").unwrap();
    // One distinct tile and one index page, shared by all four streams.
    assert_eq!(
        s.collect_bounded(1).unwrap_err(),
        "collection requires smaller store"
    );
    assert!(orphan.exists());
    assert_eq!(s.collect_bounded(2).unwrap(), 1);
    assert!(!orphan.exists());
    let mut out = [0; 256];
    s.snapshot(&live.pin)
        .unwrap()
        .restore_into(2, &mut out)
        .unwrap();
    assert_eq!(out, data);
}

#[test]
fn sealed_records_are_independently_verified() {
    let d = Temp::new();
    let s = d.store("source");
    let g = shape();
    let input = (0..239).map(|n| n as u8).chain([255]).collect::<Vec<_>>();
    let p = s.append(None, &g, &[input.as_slice(); 4], 7).unwrap();
    let snap = s.snapshot(&p.pin).unwrap();
    let file = d.0.join("sealed");
    let pin = snap.seal(&file).unwrap();
    assert!(snap.seal(&file).is_err());
    assert!(Sealed::open(&file, &p.pin).is_err());
    let original = fs::read(&file).unwrap();
    let mut out = vec![0; input.len()];
    {
        let a = Sealed::open(&file, &pin).unwrap();
        assert_eq!(a.geometry(), &g);
        assert_eq!(a.tokens(), 30);
        assert!(a.restore_into(4, &mut out).is_err());
        for i in 0..4 {
            a.restore_into(i, &mut out).unwrap();
            assert_eq!(out, input);
        }
    }
    let pos = 16 + serde_json::to_vec(&g).unwrap().len();
    let end = pos + 4 * 5 * 72;
    for n in [0, 15, pos, end - 1, original.len() - 1] {
        fs::write(&file, &original[..n]).unwrap();
        assert!(Sealed::open(&file, &pin).is_err());
    }
    for off in [8, 12, pos, pos + 4, pos + 5 * 72] {
        let mut x = original.clone();
        x[off..off + 4].fill(255);
        fs::write(&file, &x).unwrap();
        assert!(Sealed::open(&file, &digest(&x[..end])).is_err());
    }
    for off in [end - 1, end - 33, original.len() - 1] {
        let mut x = original.clone();
        x[off] ^= 1;
        fs::write(&file, &x).unwrap();
        let a = Sealed::open(&file, &digest(&x[..end])).unwrap();
        out.fill(42);
        assert!(a.restore_into(3, &mut out).is_err());
        assert_eq!(out, vec![42; input.len()]);
    }
}

#[test]
fn adaptive_compares_complete_files() {
    let d = Temp::new();
    let s = d.store("source");
    let mut g = shape();
    let bytes = vec![0; 32768];
    let inputs = [bytes.as_slice(); 4];
    let p = s.append(None, &g, &inputs, 4096).unwrap();
    assert!(
        s.snapshot(&p.pin)
            .unwrap()
            .seal_adaptive_llama(&d.0.join("invalid"))
            .is_err()
    );
    g.layers = vec![0, 1];
    g.heads = vec![0, 1];
    for (rows, pb) in [(4096, false), (32, true)] {
        let p = s.append(None, &g, &inputs, rows).unwrap();
        let file = d.0.join(format!("out{rows}"));
        let selected = s
            .snapshot(&p.pin)
            .unwrap()
            .seal_adaptive_llama(&file)
            .unwrap();
        assert_eq!(selected.is_portable(), pb, "{selected:?}");
        let data = fs::read(&file).unwrap();
        assert_eq!(
            data.len() as u64,
            selected.sealed_bytes.min(selected.portable_bytes)
        );
        if pb {
            let raw = super::super::Bundle::open(&data, &selected.pin, None)
                .unwrap()
                .restore()
                .unwrap();
            assert_eq!(raw, inputs.concat());
        } else {
            let a = Sealed::open(&file, &selected.pin).unwrap();
            let mut out = vec![42; 32768];
            for i in 0..4 {
                a.restore_into(i, &mut out).unwrap();
                assert_eq!(out, bytes);
            }
        }
    }
}

#[test]
fn sealed_pipeline_and_atomic_publication() {
    use std::sync::atomic::{AtomicBool, Ordering};
    let d = Temp::new();
    let file = d.0.join("packed");
    let out = d.0.join("decoded");
    let s = d.store("source");
    let mut g = shape();
    g.layers = (0..20).rev().collect();
    let input = (0..40).map(|i| vec![i; 1024]).collect::<Vec<_>>();
    let streams = input.iter().map(Vec::as_slice).collect::<Vec<_>>();
    let p = s.append(None, &g, &streams, 37).unwrap();
    let pin = s.snapshot(&p.pin).unwrap().seal(&file).unwrap();
    let cancel = AtomicBool::new(false);
    {
        let mut a = Sealed::open(&file, &pin).unwrap();
        a.before_read = Some(|i| {
            if matches!(i, 0 | 9 | 22) {
                std::thread::sleep(std::time::Duration::from_millis(3));
            }
        });
        a.restore_file(&out).unwrap();
        assert_eq!(fs::read(&out).unwrap(), streams.concat());
        assert!(a.restore_file(&out).is_err());
        fs::remove_file(&out).unwrap();
        for (jobs, ahead) in [(1, 0), (2, 1), (4, 1), (8, 8)] {
            a.with_workers(jobs, ahead, &cancel, |it| {
                for (i, layer) in it.enumerate() {
                    let layer = layer?;
                    assert_eq!(layer.id, g.layers[i]);
                    assert_eq!(layer.k, input[2 * i]);
                    assert_eq!(layer.v, input[2 * i + 1]);
                    if i == 1 {
                        std::thread::sleep(std::time::Duration::from_millis(2));
                    }
                }
                Ok(())
            })
            .unwrap();
        }
        assert!(a.with_workers(1, 0, &cancel, |_| Ok(())).is_err());
        assert!(a.with_workers(0, 0, &cancel, |_| Ok(())).is_err());
        assert!(a.with_workers(1, 9, &cancel, |_| Ok(())).is_err());
        assert!(
            a.with_workers(4, 1, &cancel, |it| {
                it.next().unwrap()?;
                cancel.store(true, Ordering::Release);
                assert!(it.next().unwrap().is_err());
                Ok(())
            })
            .is_err()
        );
        cancel.store(false, Ordering::Release);
        #[cfg(panic = "unwind")]
        assert!(
            std::panic::catch_unwind(|| a.with_workers::<()>(4, 1, &cancel, |it| {
                it.next().unwrap()?;
                panic!("consumer stopped")
            }))
            .is_err()
        );
    }
    let mut data = fs::read(&file).unwrap();
    *data.last_mut().unwrap() ^= 1;
    fs::write(&file, data).unwrap();
    let a = Sealed::open(&file, &pin).unwrap();
    assert!(a.restore_file(&out).is_err());
    assert!(!out.exists());
    assert!(
        a.with_workers(4, 1, &cancel, |it| {
            assert_eq!(it.take_while(Result::is_ok).count(), 19);
            Ok(())
        })
        .is_err()
    );
}

#[test]
fn canonical_sealed_identity_and_budget() {
    let d = Temp::new();
    let s = d.store("s");
    let mut g = shape();
    let raw = [0, 128, 1, 127, 255, 255, 0, 0].repeat(20);
    let seal = |name: &str, rows, g: &Geometry| {
        let c = s.append(None, g, &[raw.as_slice(); 4], rows).unwrap();
        let path = d.0.join(name);
        let pin = s.snapshot(&c.pin).unwrap().seal(&path).unwrap();
        Sealed::open(&path, &pin).unwrap()
    };
    let a = seal("a", 3, &g);
    let b = seal("b", 10, &g);
    let id = a.content_id().unwrap();
    assert_eq!(b.content_id().unwrap(), id);
    g.dtype = Precision::F16;
    assert_ne!(seal("c", 3, &g).content_id().unwrap(), id);
    g.dtype = Precision::Bf16;
    g.heads.reverse();
    assert_ne!(seal("d", 3, &g).content_id().unwrap(), id);
    let path = d.0.join("rewritten");
    let report = a.optimize(Some(&path), 0).unwrap();
    assert_eq!(report["content_id"], id);
    assert_eq!(report["selected_bytes"], report["smallest_tested_bytes"]);
    assert_eq!(report["selected_bytes"], fs::metadata(&path).unwrap().len());
    assert!(a.optimize(Some(&path), 2).is_err());
    assert!(a.optimize(None, 101).is_err());
    let restored = Sealed::open(&path, report["pin"].as_str().unwrap()).unwrap();
    assert_eq!(restored.content_id().unwrap(), id);
    let mut bytes = fs::read(&path).unwrap();
    *bytes.last_mut().unwrap() ^= 1;
    fs::write(&path, bytes).unwrap();
    let out = d.0.join("fail");
    assert!(restored.content_id().is_err());
    assert!(restored.optimize(Some(&out), 2).is_err());
    assert!(!out.exists());
}

#[test]
fn plane_frames_roundtrip_and_reject_trailing_or_missing_bytes() {
    let g = Geometry {
        width: 1,
        heads: vec![0],
        layers: vec![0],
        ..shape()
    };
    for n in [
        1,
        3,
        15,
        16,
        17,
        63,
        127,
        128,
        129,
        65535,
        65536,
        65537,
        TILE / 2,
    ] {
        let raw: Vec<_> = (0..n).flat_map(|i| (i as u16).to_le_bytes()).collect();
        let split = codec::shuffle(&raw, 1, &g, false);
        let mut frame = codec::plane_frame(&split, &mut zstd::zstd_safe::CCtx::create()).unwrap();
        assert_eq!(frame[0], 1);
        assert_eq!(codec::decode(&frame, raw.len(), &g, None).unwrap(), raw);
        assert!(codec::decode(&frame[..frame.len() - 1], raw.len(), &g, None).is_err());
        frame.push(0);
        assert!(codec::decode(&frame, raw.len(), &g, None).is_err());
    }
}

#[test]
fn sealed_mixed_plane_and_raw_tiles_stage_until_final_hash() {
    use sha2::Digest;
    let d = Temp::new();
    let g = shape();
    let meta = serde_json::to_vec(&g).unwrap();
    let mut index = b"QATQLP01".to_vec();
    index.extend((meta.len() as u32).to_le_bytes());
    index.extend(12u32.to_le_bytes());
    index.extend(meta);
    let mut body = vec![];
    let mut expected = vec![];
    for i in 0..12 {
        let raw = vec![i; 520];
        let bytes = if i % 3 == 0 {
            codec::trial(&raw, 2, &g, None).unwrap()
        } else if i % 3 == 1 {
            codec::trial(&raw, 0, &g, None).unwrap()
        } else {
            codec::plane_frame(
                &codec::shuffle(&raw, 1, &g, false),
                &mut zstd::zstd_safe::CCtx::create(),
            )
            .unwrap()
        };
        index.extend(65u32.to_le_bytes());
        index.extend((bytes.len() as u32).to_le_bytes());
        index.extend(sha2::Sha256::digest(&bytes));
        index.extend(sha2::Sha256::digest(&raw));
        body.extend(bytes);
        expected.extend(raw);
    }
    let input = d.0.join("mixed");
    let output = d.0.join("out");
    for wrong in [false, true] {
        if wrong {
            *index.last_mut().unwrap() ^= 1
        }
        fs::write(&input, [index.as_slice(), body.as_slice()].concat()).unwrap();
        let file = Sealed::open(&input, &digest(&index)).unwrap();
        let mut out = vec![42; 1560];
        if wrong {
            assert!(file.restore_into(3, &mut out).is_err());
            assert_eq!(out, vec![42; 1560]);
            assert!(file.restore_file(&output).is_err());
            assert!(!output.exists());
        } else {
            file.restore_into(3, &mut out).unwrap();
            assert_eq!(out, &expected[4680..]);
            file.restore_file(&output).unwrap();
            assert_eq!(fs::read(&output).unwrap(), expected);
            fs::remove_file(&output).unwrap();
        }
    }
}

#[test]
fn every_window_matches_original_with_an_uneven_final_record() {
    let dir = Temp::new();
    let store = dir.store("s");
    let g = shape();
    let streams: Vec<Vec<u8>> = (0..4)
        .map(|i| (0..19 * 8).map(|x| (x + i * 17) as u8).collect())
        .collect();
    let refs: Vec<_> = streams.iter().map(Vec::as_slice).collect();
    let commit = store.append(None, &g, &refs, 4).unwrap();
    let path = dir.0.join("file");
    let pin = store.snapshot(&commit.pin).unwrap().seal(&path).unwrap();
    let s = Sealed::open(&path, &pin).unwrap();
    for (i, bytes) in streams.iter().enumerate() {
        for start in 0..19 {
            for end in start + 1..=19 {
                assert_eq!(
                    s.read_window(i, start..end).unwrap(),
                    bytes[start * 8..end * 8]
                );
            }
        }
    }
    for (i, r) in [
        (4, 0..1),
        (0, 1..1),
        (0, 19..usize::MAX),
        (usize::MAX, 0..1),
    ] {
        assert!(s.read_window(i, r).is_err());
    }
}
