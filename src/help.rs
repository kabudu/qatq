//! Preserve legacy output for actual operations. Help is a successful read.
#[cfg(feature = "checkpoint")]
const COMMANDS: &str = "compress decompress save restore inspect verify recommend window identity analyze optimize equivalent dictionary paged checkpoint encode encode-chunked decode fixture completions";
#[cfg(not(feature = "checkpoint"))]
const COMMANDS: &str = "compress decompress encode encode-chunked decode fixture completions";

fn wrap(text: &str) {
    for line in text.lines() {
        let mut n = 0;
        for word in line.split_whitespace() {
            if n + word.len() + 1 > 78 {
                print!("\n    ");
                n = 4;
            } else if n > 0 {
                print!(" ");
                n += 1;
            }
            print!("{word}");
            n += word.len();
        }
        println!();
    }
}
fn root() {
    println!(
        "QATQ {}   Exact compression for exported tensors\n",
        env!("CARGO_PKG_VERSION")
    );
    println!(
        "One tensor\n  qatq compress INPUT OUTPUT [--dtype f32|f16|bf16]\n  qatq decompress INPUT OUTPUT"
    );
    #[cfg(feature = "checkpoint")]
    println!(
        "
One checkpoint
  qatq save INPUT FILE --layout layout.json
  qatq verify FILE --pin PIN
  qatq restore FILE OUTPUT --pin PIN

Choose a strategy
  qatq recommend INPUT --layout layout.json
  qatq analyze LP01 --pin PIN
  qatq optimize LP01 NEW --pin PIN
  qatq window --help
  qatq identity --help
  qatq equivalent --help
  qatq dictionary --help
  qatq paged --help          Pack, read and edit large KV files
  qatq inspect FILE [--pin PIN]
  qatq checkpoint --help     Histories, archives, proofs and range reads"
    );
    println!(
        "
More commands
  encode, encode-chunked, decode, fixture, completions

Run qatq COMMAND --help for examples. Use qatq --version to check the build."
    );
}

fn completions(shell: &str) -> Result<(), String> {
    let template = match shell {
        "bash" => {
            r#"_qatq_complete() {
  local words=""
  if [[ $COMP_CWORD == 1 ]]; then words="@commands"
  elif [[ ${COMP_WORDS[COMP_CWORD-1]} == --profile ]]; then words="balanced speed size resilient"
  elif [[ ${COMP_WORDS[COMP_CWORD-1]} == --compat ]]; then words="0.8"
  elif [[ ${COMP_WORDS[COMP_CWORD-1]} == --dtype ]]; then words="f32 f16 bf16"
  elif [[ ${COMP_WORDS[COMP_CWORD]} == -* ]]; then
    case ${COMP_WORDS[1]} in
      save) words="--layout --example-layout --profile --compat --backup --explain --dry-run --progress --json --help";;
      recommend) words="--layout --example-layout --profile --compat --explain --progress --json --help";;
      restore) words="--pin --member --explain --dry-run --progress --json --help";;
      inspect|verify) words="--pin --explain --progress --json --help";;
      compress) words="--dtype --explain --dry-run --progress --json --help";;
      decompress) words="--explain --dry-run --progress --json --help";;
      *) words="--help";;
    esac
  fi
  COMPREPLY=( $(compgen -W "$words" -- "${COMP_WORDS[COMP_CWORD]}") )
}
complete -o default -F _qatq_complete qatq"#
        }
        "zsh" => {
            r#"_qatq_complete() {
  if (( CURRENT == 2 )); then compadd @commands
  elif [[ $words[CURRENT-1] == --profile ]]; then compadd balanced speed size resilient
  elif [[ $words[CURRENT-1] == --compat ]]; then compadd 0.8
  elif [[ $words[CURRENT-1] == --dtype ]]; then compadd f32 f16 bf16
  elif [[ $words[CURRENT] == -* ]]; then
    case $words[2] in
      save) compadd -- --layout --example-layout --profile --compat --backup --explain --dry-run --progress --json --help;;
      recommend) compadd -- --layout --example-layout --profile --compat --explain --progress --json --help;;
      restore) compadd -- --pin --member --explain --dry-run --progress --json --help;;
      inspect|verify) compadd -- --pin --explain --progress --json --help;;
      compress) compadd -- --dtype --explain --dry-run --progress --json --help;;
      decompress) compadd -- --explain --dry-run --progress --json --help;;
      *) compadd -- --help;;
    esac
  else _files; fi
}
compdef _qatq_complete qatq"#
        }
        "fish" => {
            r#"complete -c qatq -n '__fish_use_subcommand' -f -a '@commands'
complete -c qatq -n '__fish_seen_subcommand_from save recommend' -l layout -r
complete -c qatq -n '__fish_seen_subcommand_from save recommend' -l example-layout
complete -c qatq -n '__fish_seen_subcommand_from save recommend' -l compat -r -f -a '0.8'
complete -c qatq -n '__fish_seen_subcommand_from save' -l backup -r
complete -c qatq -n '__fish_seen_subcommand_from restore inspect verify' -l pin -r -f
complete -c qatq -n '__fish_seen_subcommand_from restore' -l member -r -f
complete -c qatq -n '__fish_seen_subcommand_from save restore compress decompress' -l dry-run
for opt in json progress explain
    complete -c qatq -n '__fish_seen_subcommand_from save recommend restore inspect verify compress decompress' -l $opt
end
complete -c qatq -n '__fish_seen_subcommand_from save recommend' -l profile -r -f -a 'balanced speed size resilient'
complete -c qatq -n '__fish_seen_subcommand_from compress encode encode-chunked' -l dtype -r -f -a 'f32 f16 bf16'"#
        }
        _ => return Err("choose qatq completions bash, zsh or fish".into()),
    };
    #[cfg(not(feature = "checkpoint"))]
    let template = template
        .lines()
        .filter(|line| {
            !line.contains("save")
                && !line.contains("recommend")
                && !line.contains("restore")
                && !line.contains("verify")
                && !line.contains("--compat")
                && !line.contains("--profile")
                && !line.contains("for opt in")
                && !line.starts_with("end")
        })
        .collect::<Vec<_>>()
        .join("\n")
        .replace(" --json", "");
    #[cfg(not(feature = "checkpoint"))]
    if shell == "fish" {
        println!(
            "for opt in progress explain dry-run\n  complete -c qatq -n '__fish_seen_subcommand_from compress decompress' -l $opt\nend"
        );
    }
    println!("{}", template.replace("@commands", COMMANDS));
    Ok(())
}

pub(super) fn handle(args: &[String]) -> Result<bool, String> {
    let words = args.iter().map(String::as_str).collect::<Vec<_>>();
    let topics = match words.as_slice() {
        #[cfg(feature = "checkpoint")]
        ["save" | "recommend", "--example-layout"] => {
            print!("{}", include_str!("../docs/layout-example.json"));
            return Ok(true);
        }
        ["--version" | "-V"] => {
            println!("qatq {}", env!("CARGO_PKG_VERSION"));
            return Ok(true);
        }
        ["help", rest @ ..] | [rest @ .., "--help" | "-h"] => rest,
        ["completions", shell] => {
            completions(shell)?;
            return Ok(true);
        }
        _ => return Ok(false),
    };
    if topics.contains(&"--") {
        return Ok(false);
    }
    let text = match topics {
        #[cfg(feature = "checkpoint")]
        ["paged", ..] => qatq::checkpoint::portable::living::paged::HELP,
        [] => {
            root();
            return Ok(true);
        }
        ["compress"] => {
            "qatq compress INPUT OUTPUT [--dtype f32|f16|bf16] \
        \nEncode one little-endian tensor exactly. Default f32. Above 67,108,864 values compress automatically writes bounded QATC chunks.\nqatq compress kv.raw kv.qatq --dtype f16"
        }
        ["decompress"] => {
            "qatq decompress INPUT OUTPUT\nRead QATQ or QATC using the encoded type.\nqatq decompress kv.qatq restored.raw"
        }
        ["completions"] => {
            "qatq completions bash|zsh|fish\nSource the generated script in the matching shell."
        }
        ["encode"] => {
            "qatq encode [--mode MODE] [--dtype f32|f16|bf16] [--stride-elements N] [--seed N] INPUT OUTPUT\nDefault qatq-exact. Other modes include lossy-i4, lossless-f32, turboquant-q4 and phase1-q4."
        }
        ["encode-chunked"] => {
            "qatq encode-chunked --max-values-per-chunk N [--dtype f32|f16|bf16] [--seed N] INPUT OUTPUT"
        }
        ["decode"] => "qatq decode INPUT OUTPUT\nRead a QATQ or QATC file.",
        ["fixture"] => "qatq fixture add|generate|verify --help",
        ["fixture", "generate"] => "qatq fixture generate --manifest FILE --dir DIRECTORY",
        ["fixture", "add"] => {
            "qatq fixture add --manifest FILE --name NAME --path TENSOR [--group GROUP] [--shape SHAPE] [--notes NOTES]"
        }
        ["fixture", "verify"] => "qatq fixture verify --manifest FILE [--output FILE]",
        #[cfg(feature = "checkpoint")]
        ["checkpoint", rest @ ..] => {
            if let Some(text) = qatq::checkpoint::command_help(rest) {
                wrap(&text);
                return Ok(true);
            }
            if rest.len() > 2 {
                return Ok(false);
            }
            return Err("unknown checkpoint topic. Try qatq checkpoint --help".into());
        }
        #[cfg(feature = "checkpoint")]
        ["window" | "identity" | "analyze" | "optimize" | "equivalent" | "dictionary"]
        | ["dictionary", "train"] => qatq::checkpoint::portable::living::planner::HELP,
        #[cfg(feature = "checkpoint")]
        ["save" | "recommend"] => {
            println!(
                "qatq {} INPUT{} --layout layout.json [--profile NAME] [--compat 0.8]",
                topics[0],
                if topics[0] == "save" { " OUTPUT" } else { "" }
            );
            wrap(
                "Use a v1 layout with identity and ordered spans of one f16 or bf16 type, up to 64 MiB. Run qatq save --example-layout to print a template for eight sample bytes. Replace all demo fields for real captures. See docs/START_HERE.md.\nProfiles\n balanced (default) prefers PB01 within 5% of minimum size\n speed measures median verified memory restore time\n size minimises complete file bytes\n resilient keeps a second PB01 copy\nUse --compat 0.8 to exclude CL01. Recommend measures without writing files.",
            );
            if topics[0] == "save" {
                "For LP01 use --geometry FILE --optimize restore instead of --layout. See qatq optimize --help. With resilient, use --backup PATH on another drive. Default OUTPUT.backup. Keep the returned pin separately. With --json read the pin field from stdout.\nqatq save kv.raw cache.qkv --layout layout.json"
            } else {
                "qatq recommend kv.raw --layout layout.json --profile speed"
            }
        }
        #[cfg(feature = "checkpoint")]
        ["restore"] => {
            "qatq restore FILE OUTPUT --pin PIN [--member NAME_OR_NUMBER]\nFor QD01 add --dictionary FILE. Restore to a new file. For collections choose a zero-based member number. For archives supply the snapshot name.\nqatq restore cache.qkv kv.raw --pin PIN"
        }
        #[cfg(feature = "checkpoint")]
        ["verify"] => {
            "qatq verify FILE --pin PIN [--dictionary FILE]\nFor QD01 supply its dictionary. Verify all members and payloads without writing output."
        }
        #[cfg(feature = "checkpoint")]
        ["inspect"] => {
            "qatq inspect FILE [--pin PIN] [--dictionary FILE]\nFor verified QD01 inspection supply both --pin and --dictionary. Without a pin only the untrusted header is identified. With a pin all payloads are verified."
        }
        _ if topics.len() > 1 => return Ok(false),
        _ => return Err("unknown topic. Try qatq --help".into()),
    };
    wrap(text);
    if matches!(topics, ["restore" | "verify" | "inspect"]) {
        wrap("PIN is the trusted 64-character lowercase SHA-256 from the producer.")
    }
    if matches!(topics, ["save" | "restore" | "compress" | "decompress"]) {
        wrap(
            "Use a new output path. --dry-run writes no files. Tensor dry runs check paths and size only.",
        )
    }
    if matches!(
        topics,
        ["compress" | "decompress" | "save" | "recommend" | "restore" | "verify" | "inspect"]
    ) {
        wrap("--progress prints stages on stderr. --explain describes the policy.");
        #[cfg(feature = "checkpoint")]
        wrap("--json emits one JSON result or an error on stderr.");
    }
    Ok(true)
}
