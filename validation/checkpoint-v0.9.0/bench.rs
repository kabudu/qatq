// Build via benchmark.sh. Both crates expose their original in-memory APIs.
use new::checkpoint::portable::collective::{self as cl, Archive};
use old::checkpoint::portable::{self as pb, Bundle};
use std::{fs, thread, time::Instant};

fn run(ty: &str, name: &str, ids: &[usize], seed: u64) {
    let load = |i| fs::read(format!("target/data/{ty}{i}")).unwrap();
    let map = fs::read(format!("target/data/{ty}")).unwrap();
    let mut raws: Vec<_> = ids.iter().map(|&i| load(i)).collect();
    if name == "sparse" {
        let mut state = 413u32;
        for r in &mut raws[1..] {
            for x in r.iter_mut() {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                if state % 128 == 0 {
                    *x ^= (state >> 8) as u8;
                }
            }
        }
    }
    let input: Vec<_> = raws.iter().map(Vec::as_slice).collect();
    let train = load(10);
    let wanted: Vec<_> = (0..ids.len()).collect();
    let old_pack = || {
        let base = pb::pack(&map, input[0], None).unwrap();
        let pin = sha(&base);
        let root = Bundle::open(&base, &pin, None).unwrap();
        let mut rest: Vec<_> = input[1..]
            .iter()
            .map(|raw| {
                let b = pb::pack(&map, raw, Some(&root)).unwrap();
                let p = sha(&b);
                (b, p)
            })
            .collect();
        rest.insert(0, (base, pin));
        rest
    };
    let prior = old_pack();
    let plain = cl::pack(&map, &input).unwrap();
    let dense = cl::pack_trained(&map, &input, &train).unwrap();
    let size: usize = prior.iter().map(|(b, _)| b.len() + 32).sum();
    let jobs = ids.len().min(4);
    let old_restore = || {
        let root = Bundle::open(&prior[0].0, &prior[0].1, None).unwrap();
        thread::scope(|scope| {
            let handles: Vec<_> = prior
                .chunks(prior.len().div_ceil(jobs))
                .enumerate()
                .map(|(chunk, items)| {
                    let root = &root;
                    scope.spawn(move || {
                        items
                            .iter()
                            .enumerate()
                            .map(|(i, (b, p))| {
                                if chunk == 0 && i == 0 {
                                    root.restore().unwrap()
                                } else {
                                    Bundle::open(b, p, Some(root)).unwrap().restore().unwrap()
                                }
                            })
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            handles
                .into_iter()
                .flat_map(|h| h.join().unwrap())
                .collect::<Vec<_>>()
        })
    };
    let new_restore = |pair: &(Vec<u8>, String)| {
        let a = Archive::open(&pair.0, &pair.1).unwrap();
        let batch = a.restore_many(&wanted, jobs).unwrap();
        let v = batch
            .outputs
            .into_iter()
            .collect::<Result<Vec<_>, _>>()
            .unwrap();
        (v, batch.blocks, batch.encoded_bytes)
    };
    assert_eq!(old_restore(), raws);
    let mut bytes = [size, 0, 0];
    for (i, pair) in [&plain, &dense].iter().enumerate() {
        let a = Archive::open(&pair.0, &pair.1).unwrap();
        let (v, blocks, body) = new_restore(pair);
        assert_eq!(v, raws);
        bytes[i + 1] = pair.0.len() + 32;
        if seed == 1 {
            eprintln!("{ty} {name} {i} {blocks} {body} {:?}", a.stats());
        }
    }
    let mut rng = seed * 413 + 17;
    for r in 0..5 {
        let mut order = [0, 1, 2];
        for i in (1..3).rev() {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            order.swap(i, (rng >> 32) as usize % (i + 1));
        }
        for arm in order {
            let start = Instant::now();
            let output = match arm {
                0 => old_restore(),
                1 => new_restore(&plain).0,
                _ => new_restore(&dense).0,
            };
            let micros = start.elapsed().as_secs_f64() * 1e6;
            assert_eq!(output, raws);
            println!("{seed},{ty},{name},{r},{arm},{},{micros:.3}", bytes[arm]);
        }
        if r == 4 {
            for arm in order {
                let start = Instant::now();
                let (elapsed, ok) = match arm {
                    0 => {
                        let x = old_pack();
                        (start.elapsed(), x == prior)
                    }
                    1 => {
                        let x = cl::pack(&map, &input).unwrap();
                        (start.elapsed(), x == plain)
                    }
                    _ => {
                        let x = cl::pack_trained(&map, &input, &train).unwrap();
                        (start.elapsed(), x == dense)
                    }
                };
                assert!(ok);
                println!(
                    "{seed},{ty},{name},encode,{arm},{},{:.3}",
                    bytes[arm],
                    elapsed.as_secs_f64() * 1e6
                );
            }
        }
    }

    let a = Archive::open(&plain.0, &plain.1).unwrap();
    let mut direct = vec![vec![0u8; input[0].len()]; input.len()];
    for r in 0..6 {
        let mut targets = direct
            .iter_mut()
            .enumerate()
            .map(|(i, v)| (i, v.as_mut_slice()))
            .collect::<Vec<_>>();
        let t = Instant::now();
        let status = a.restore_into(&mut targets, jobs).unwrap();
        let direct_us = t.elapsed().as_micros();
        assert!(status.iter().all(Result::is_ok));
        assert_eq!(direct, raws);
        let t = Instant::now();
        let part = a.ranges(&[(1, 2048..4096)], 1).unwrap();
        let slice_us = t.elapsed().as_micros();
        assert_eq!(part.outputs[0].as_ref().unwrap(), &input[1][2048..4096]);
        let t = Instant::now();
        let ab = a.difference(0, 1).unwrap();
        let bc = a.difference(1, 2).unwrap();
        let diff_us = t.elapsed().as_micros();
        let t = Instant::now();
        let ac = ab.then(&bc).unwrap();
        let compose_us = t.elapsed().as_micros();
        let t = Instant::now();
        let next = ac.rebase(&ab).unwrap();
        let rebase_us = t.elapsed().as_micros();
        let t = Instant::now();
        let check = next.apply(&map, input[1]).unwrap();
        let apply_us = t.elapsed().as_micros();
        assert_eq!(check, input[2]);
        if r != 0 {
            eprintln!(
                "ops,{seed},{ty},{name},{r},{direct_us},{slice_us},{},{},{diff_us},{},{compose_us},{rebase_us},{apply_us}",
                part.blocks,
                part.encoded_bytes,
                ab.decoded + bc.decoded
            );
        }
    }
}
fn sha(data: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    Sha256::digest(data)
        .iter()
        .map(|x| format!("{x:02x}"))
        .collect()
}
fn main() {
    let seed = std::env::args().nth(1).unwrap().parse().unwrap();
    for ty in ["f16", "bf16"] {
        run(ty, "related", &[0, 2, 3, 4], seed);
        run(ty, "different", &[6, 7, 8, 9], seed);
        run(ty, "sparse", &[0, 0, 0, 0], seed);
        run(ty, "repeat", &[0, 1, 0, 1], seed);
        run(
            ty,
            "sixteen",
            &[0, 2, 3, 4, 5, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21],
            seed,
        );
    }
}
