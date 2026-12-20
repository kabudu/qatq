use qatq::checkpoint::portable::living::Sealed;
use std::{path::Path, time::Instant};
fn cpu_ns() -> u64 {
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: ts is writable for the duration of this POSIX call.
    assert_eq!(
        unsafe { libc::clock_gettime(libc::CLOCK_PROCESS_CPUTIME_ID, &mut ts) },
        0
    );
    ts.tv_sec as u64 * 1_000_000_000 + ts.tv_nsec as u64
}
fn main() {
    let args: Vec<_> = std::env::args().collect();
    let path = Path::new(&args[1]);
    let raw = std::fs::read(&args[3]).unwrap();
    let open = || {
        #[cfg(dictionary)]
        if args.len() > 4 {
            return Sealed::open_with_dictionary(path, &args[2], Path::new(&args[4])).unwrap();
        }
        Sealed::open(path, &args[2]).unwrap()
    };
    let n = open().geometry().layers.len() * 2;
    let mut out = vec![0; raw.len()];
    for _ in 0..4 {
        let cpu = cpu_ns();
        let start = Instant::now();
        let file = open();
        for (i, b) in out.chunks_exact_mut(raw.len() / n).enumerate() {
            file.restore_into(i, b).unwrap()
        }
        let ns = start.elapsed().as_nanos();
        let delta = cpu_ns() - cpu;
        assert_eq!(out, raw);
        println!("{ns} {delta}");
    }
}
