//! Exact tensor shortcuts. Leave the legacy parser and wire format untouched.
use super::*;

pub(super) fn run(cmd: &str, args: &[String]) -> Result<(), String> {
    let mut positional = Vec::new();
    let mut dtype = None;
    let mut iter = args.iter();
    let mut dry = false;
    let mut progress = false;
    #[cfg(feature = "checkpoint")]
    let mut json = false;
    #[cfg(not(feature = "checkpoint"))]
    let json = false;
    let mut explain = false;
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--dtype" if cmd == "compress" && dtype.is_none() => {
                let value = iter.next().ok_or("supply --dtype f32, f16 or bf16")?;
                parse_dtype(value)?;
                dtype = Some(value.clone());
            }
            "--dry-run" if !dry => dry = true,
            "--progress" if !progress => progress = true,
            "--explain" if !explain => explain = true,
            #[cfg(feature = "checkpoint")]
            "--json" if !json => json = true,
            "--" => {
                positional.extend(iter);
                break;
            }
            a if a.starts_with('-') => {
                return Err(format!(
                    "unknown or repeated option {a}. Try qatq {cmd} --help"
                ));
            }
            _ => positional.push(arg),
        }
    }
    let [input, output] = positional.as_slice() else {
        return Err(format!("expected INPUT OUTPUT. Try qatq {cmd} --help"));
    };
    let meta = fs::metadata(input).map_err(|e| format!("{input}: {e}"))?;
    if !meta.is_file() {
        return Err(format!("{input}: expected a regular file"));
    }
    if fs::symlink_metadata(output).is_ok() {
        return Err(format!("{output}: choose a new output path"));
    }
    let dtype = dtype.unwrap_or_else(|| "f32".into());
    let chunked = if cmd == "compress" {
        let (_, n) = validate_typed_tensor_file_metadata(Path::new(input), parse_dtype(&dtype)?)?;
        if n > DEFAULT_MAX_QATC_VALUES {
            return Err(format!(
                "over {DEFAULT_MAX_QATC_VALUES} values. Split the tensor before compressing"
            ));
        }
        n > MAX_VALUES_PER_PAYLOAD
    } else {
        false
    };
    if chunked && !json {
        eprintln!("Large input. Using exact QATC chunks of 65,536 values.")
    }
    if explain {
        eprintln!(
            "Exact compression uses qatq-exact. Decompression reads the stored type. A dry run checks paths and input size only."
        )
    }
    if !dry {
        if progress {
            eprintln!("Reading {} bytes", meta.len())
        }
        // Legacy commands can replace a destination. Give them a private
        // destination, then publish without racing a concurrent creator.
        let dir = temp_output_path(Path::new(output));
        let mut builder = fs::DirBuilder::new();
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            builder.mode(0o700);
        }
        builder
            .create(&dir)
            .map_err(|e| format!("stage {output}: {e}"))?;
        let temp = dir.join("output");
        let name = temp.to_string_lossy().into_owned();
        let result = if cmd == "compress" {
            let source = if input.starts_with("--") {
                format!("./{input}")
            } else {
                (*input).clone()
            };
            if chunked {
                encode_chunked_command(&[
                    "--max-values-per-chunk".into(),
                    "65536".into(),
                    "--dtype".into(),
                    dtype,
                    source,
                    name,
                ])
            } else {
                encode_command(&["--dtype".into(), dtype, source, name])
            }
        } else {
            decode_command(&[(*input).clone(), name])
        };
        let result = result.and_then(|()| {
            fs::hard_link(&temp, output).map_err(|e| format!("publish {output}: {e}"))
        });
        let _ = fs::remove_file(temp);
        let _ = fs::remove_dir(dir);
        result?;
        if progress {
            eprintln!("Finished {output}")
        }
    }
    if json {
        println!(
            r#"{{"command":"{cmd}","dry_run":{dry},"input_bytes":{},"chunked_encode":{chunked}}}"#,
            meta.len()
        );
    } else if dry {
        println!("Would {cmd} {input} to {output}")
    }
    Ok(())
}
