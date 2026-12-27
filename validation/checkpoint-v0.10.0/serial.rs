//! Build separately against the release, previous planner and candidate libraries.
//! One line on stdin triggers one trial. No IPC or byte comparison in the timer.
#[cfg(release_lp)]
use qatq::checkpoint::portable::living::Sealed;
#[cfg(not(release_lp))]
use qatq::checkpoint::portable::living::paged::Paged;
use std::{io::BufRead, path::Path, time::Instant};

fn main() {
    let a: Vec<_> = std::env::args().collect();
    let raw = std::fs::read(&a[1]).unwrap();
    let path = Path::new(&a[2]);
    let pin = &a[3];
    let out = path.with_file_name("staged-output");
    for line in std::io::stdin().lock().lines() {
        let op = line.unwrap();
        #[cfg(not(release_lp))]
        if op == "verify" {
            let start = Instant::now();
            Paged::open(path, pin).unwrap().verify(1).unwrap();
            println!("{}", start.elapsed().as_nanos());
            continue;
        }
        assert_eq!(op, "restore");
        let start = Instant::now();
        #[cfg(release_lp)]
        Sealed::open(path, pin).unwrap().restore_file(&out).unwrap();
        #[cfg(not(release_lp))]
        Paged::open(path, pin).unwrap().restore(&out, 1).unwrap();
        let restore = start.elapsed().as_nanos();
        assert!(std::fs::read(&out).unwrap() == raw);
        std::fs::remove_file(&out).unwrap();
        println!("{restore}");
    }
}
