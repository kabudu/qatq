use qatq::checkpoint::portable::living::{Sealed, paged::Paged};
use std::{path::Path, time::Instant};
fn main() {
    let args: Vec<_> = std::env::args().collect();
    let path = Path::new(&args[1]);
    let pin = &args[2];
    let raw = std::fs::read(&args[3]).unwrap();
    let mut px = None;
    let mut lp = None;
    let (n, t) = if args[4] == "lp" {
        let file = Sealed::open(path, pin).unwrap();
        let dims = (file.geometry().layers.len() * 2, file.tokens());
        lp = Some(file);
        dims
    } else {
        let file = Paged::open(path, pin).unwrap();
        let dims = (file.geometry().layers.len() * 2, file.tokens() as usize);
        px = Some(file);
        dims
    };
    let stride = raw.len() / n / t;
    let out = path.with_extension("restored");
    let jobs = if args[4] == "px4" { 4 } else { 1 };
    for _ in 0..4 {
        let start = Instant::now();
        if args[4] == "lp" {
            Sealed::open(path, pin).unwrap().restore_file(&out).unwrap()
        } else {
            Paged::open(path, pin).unwrap().restore(&out, jobs).unwrap()
        }
        let full = start.elapsed().as_nanos();
        assert!(std::fs::read(&out).unwrap() == raw);
        std::fs::remove_file(&out).unwrap();
        print!("{full} ");
        if jobs == 4 {
            println!();
            continue;
        }

        for start in [0, 80, t - 8] {
            let now = Instant::now();
            let windows: Vec<_> = (0..n)
                .map(|i| {
                    if let Some(px) = &mut px {
                        px.window(i, start as u64..start as u64 + 8).unwrap()
                    } else {
                        lp.as_ref()
                            .unwrap()
                            .read_window(i, start..start + 8)
                            .unwrap()
                    }
                })
                .collect();
            print!("{} ", now.elapsed().as_nanos());
            for (i, w) in windows.iter().enumerate() {
                let pos = (i * t + start) * stride;
                assert_eq!(w.as_slice(), &raw[pos..pos + 8 * stride]);
            }
        }
        // Repeat the prefix on a fresh handle, including root/index open.
        // File contents can be cached by the OS in both measurements.
        let now = Instant::now();
        let data: Vec<_> = if args[4] == "lp" {
            let fresh = Sealed::open(path, pin).unwrap();
            (0..n)
                .map(|i| fresh.read_window(i, 0..8).unwrap())
                .collect()
        } else {
            let mut fresh = Paged::open(path, pin).unwrap();
            (0..n).map(|i| fresh.window(i, 0..8).unwrap()).collect()
        };
        print!("{} ", now.elapsed().as_nanos());
        for (i, w) in data.iter().enumerate() {
            let pos = i * t * stride;
            assert_eq!(w.as_slice(), &raw[pos..pos + 8 * stride]);
        }
        // Diagnostic control without staging a file. Reuse handles and
        // request all rows via the corresponding window APIs.
        let now = Instant::now();
        let data: Vec<_> = (0..n)
            .map(|i| match &mut px {
                Some(file) => file.window(i, 0..t as u64).unwrap(),
                None => lp.as_ref().unwrap().read_window(i, 0..t).unwrap(),
            })
            .collect();
        println!("{}", now.elapsed().as_nanos());
        assert_eq!(data.concat(), raw);
    }
}
