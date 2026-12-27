//! Read a single verified prefix without allocating a full stream.
#[cfg(feature = "checkpoint")]
fn main() -> Result<(), String> {
    use qatq::checkpoint::portable::living::paged::Paged;
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let [path, pin] = args.as_slice() else {
        return Err("usage: paged_window FILE TRUSTED_PIN".into());
    };
    let mut file = Paged::open(path.as_ref(), pin.to_str().ok_or("invalid pin")?)?;
    let end = file.tokens().min(8);
    let bytes = file.window(0, 0..end)?;
    println!("Verified {end} tokens in stream 0 ({} bytes)", bytes.len());
    Ok(())
}
#[cfg(not(feature = "checkpoint"))]
fn main() {
    eprintln!("Enable the checkpoint feature to run this example.");
}
