use std::{
    collections::{HashMap, VecDeque},
    fs,
    io::{self, Write},
    path::Path,
};

use super::{
    Block, DELTA_MANIFEST_OVERHEAD, Manifest, decode_object, encode_object, load_manifest,
    plan_verified_manifest, publish_manifest, read_file, read_independent, read_manifest,
    read_resolved, write_staged,
};

const MAX_BASES: usize = 4;
const HELP: &str = "qatq checkpoint plan-adaptive <manifest> <sha> <identity> <source-store> <receiver-store> <new-store> <output-manifest> <request-cost-bytes> <delta-cost-bytes> [<v1-base-manifest> <sha> ...]";

struct Target<'a> {
    block: &'a Block,
    cached: bool,
    choice: Option<&'a Block>,
}

struct Group<'a> {
    base: &'a Block,
    cost: u64,
    options: Vec<(usize, u64)>,
}

fn standalone(source: &Path, block: &Block) -> Result<(Vec<u8>, Vec<u8>), String> {
    let path = source.join(&block.digest);
    match read_file(&path, block.span.len + 1) {
        Ok(encoded) => {
            if let Ok(raw) = decode_object(&encoded, block) {
                return Ok((raw, encoded));
            }
        }
        Err(err)
            if matches!(
                err.kind(),
                io::ErrorKind::NotFound | io::ErrorKind::InvalidData
            ) => {}
        Err(err) => return Err(format!("{}: {err}", path.display())),
    }
    let raw = read_resolved(source, block)?;
    let encoded = encode_object(&raw, block.span.dtype)?;
    Ok((raw, encoded))
}

fn base_input(
    source: &Path,
    receiver: &Path,
    base: &Block,
) -> Result<(Vec<u8>, Option<Vec<u8>>), String> {
    if let Some(raw) = read_independent(receiver, base)? {
        return Ok((raw, None));
    }
    let (raw, encoded) = standalone(source, base)?;
    Ok((raw, Some(encoded)))
}

type BaseBytes = (Vec<u8>, Option<Vec<u8>>);

struct BaseCache<'a> {
    inputs: VecDeque<(&'a str, BaseBytes)>,
}

impl<'a> BaseCache<'a> {
    fn new() -> Self {
        Self {
            inputs: VecDeque::new(),
        }
    }

    fn get(
        &mut self,
        source: &Path,
        receiver: &Path,
        base: &'a Block,
    ) -> Result<&BaseBytes, String> {
        let item = if let Some(i) = self
            .inputs
            .iter()
            .position(|(digest, _)| *digest == base.digest)
        {
            self.inputs.remove(i).expect("matching cache entry")
        } else {
            let input = base_input(source, receiver, base)?;
            if self.inputs.len() == MAX_BASES {
                self.inputs.pop_front();
            }
            (base.digest.as_str(), input)
        };
        self.inputs.push_back(item);
        Ok(&self.inputs.back().expect("just inserted").1)
    }
}

fn delta(base: &[u8], target: &[u8], scratch: &mut Vec<u8>) -> Result<Vec<u8>, String> {
    scratch.clear();
    scratch.extend(base.iter().zip(target).map(|(a, b)| a ^ b));
    crate::fast_paths::zstd_compress(scratch, 1).map_err(|error| error.to_string())
}

fn write_object(store: &Path, name: &str, bytes: &[u8]) -> Result<(), String> {
    write_staged(&store.join(name), true, |file| {
        file.write_all(bytes).map_err(|err| err.to_string())
    })
}

pub(super) fn run(args: &[&str]) -> Result<(), String> {
    let [
        manifest,
        sha,
        identity,
        source,
        receiver,
        output_store,
        output_manifest,
        io_cost,
        decode_cost,
        bases @ ..,
    ] = args
    else {
        return Err(HELP.into());
    };
    if !bases.len().is_multiple_of(2) || bases.len() / 2 > MAX_BASES {
        return Err(HELP.into());
    }
    let parse_cost = |value: &str| {
        value
            .parse::<u32>()
            .map(u64::from)
            .map_err(|_| "invalid adaptive plan cost")
    };
    let io_cost = parse_cost(io_cost)?;
    let decode_cost = parse_cost(decode_cost)?;
    let source = Path::new(source);
    let receiver = Path::new(receiver);
    let output_store = Path::new(output_store);
    let output_manifest = Path::new(output_manifest);
    let target = load_manifest(Path::new(manifest), sha, Path::new(identity))?;
    let bases = bases
        .chunks_exact(2)
        .map(|record| read_manifest(Path::new(record[0]), record[1], &target.identity))
        .collect::<Result<Vec<_>, _>>()?;
    if bases.iter().any(|base| base.version != 1) {
        return Err("adaptive planning requires independent v1 base manifests".into());
    }
    let mut by_span = HashMap::<_, Vec<&Block>>::new();
    for base in &bases {
        for block in &base.blocks {
            let candidates = by_span.entry(&block.span).or_default();
            if !candidates
                .iter()
                .any(|candidate| candidate.digest == block.digest)
            {
                candidates.push(block);
            }
        }
    }
    let mut occurrences = HashMap::new();
    for block in &target.blocks {
        *occurrences.entry(block.digest.as_str()).or_insert(0_u64) += 1;
    }

    let mut targets = Vec::new();
    let mut cache = BaseCache::new();
    let mut scratch = Vec::new();
    let mut groups = HashMap::<&str, Group<'_>>::new();
    for block in target.unique_blocks() {
        let cached = super::have(receiver, block)?;
        let index = targets.len();
        targets.push(Target {
            block,
            cached,
            choice: None,
        });
        if cached {
            continue;
        }
        let overhead =
            DELTA_MANIFEST_OVERHEAD as u64 * occurrences[block.digest.as_str()] + decode_cost;
        if (block.span.len as u64 + 1) <= overhead || !by_span.contains_key(&block.span) {
            continue;
        }
        let (raw, encoded) = standalone(source, block)?;
        let direct_cost = encoded.len() as u64;
        if direct_cost <= overhead {
            continue;
        }
        for base in &by_span[&block.span] {
            if base.digest == block.digest {
                continue;
            }
            let Ok((base_raw, base_encoded)) = cache.get(source, receiver, base) else {
                // A candidate may no longer be available. The independent target still works.
                continue;
            };
            let delta = delta(base_raw, &raw, &mut scratch)?;
            let gain = direct_cost.saturating_sub(delta.len() as u64 + overhead);
            if gain == 0 {
                continue;
            }
            let cost = base_encoded
                .as_ref()
                .map_or(0, |bytes| bytes.len() as u64 + io_cost);
            let group = groups.entry(&base.digest).or_insert_with(|| Group {
                base,
                cost,
                options: Vec::new(),
            });
            if group
                .options
                .last()
                .is_none_or(|&(previous, _)| previous != index)
            {
                group.options.push((index, gain));
            }
        }
    }

    let mut groups: Vec<_> = groups.into_values().collect();
    let net = |group: &Group<'_>| {
        group
            .options
            .iter()
            .map(|&(_, gain)| gain)
            .sum::<u64>()
            .saturating_sub(group.cost)
    };
    groups.sort_by_cached_key(|group| (std::cmp::Reverse(net(group)), group.base.digest.as_str()));
    for group in &groups {
        let remaining: u64 = group
            .options
            .iter()
            .filter(|&&(i, _)| targets[i].choice.is_none())
            .map(|&(_, gain)| gain)
            .sum();
        if remaining > group.cost {
            for &(i, _) in &group.options {
                targets[i].choice = targets[i].choice.or(Some(group.base));
            }
        }
    }

    let mut directory = fs::DirBuilder::new();
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        directory.mode(0o700);
    }
    directory
        .create(output_store)
        .map_err(|e| format!("create new store {}: {e}", output_store.display()))?;
    let mut selected = HashMap::new();
    let mut cache = BaseCache::new();
    for item in targets {
        let block = item.block;
        if item.cached {
            selected.insert(block.digest.clone(), block.base.clone());
            continue;
        }
        let (raw, encoded) = standalone(source, block)?;
        if let Some(base) = item.choice {
            let (base_raw, base_encoded) = cache.get(source, receiver, base)?;
            if let Some(bytes) = base_encoded
                && !output_store.join(&base.digest).is_file()
            {
                write_object(output_store, &base.digest, bytes)?;
            }
            let delta = delta(base_raw, &raw, &mut scratch)?;
            write_object(output_store, &block.delta_name(base), &delta)?;
        } else {
            write_object(output_store, &block.digest, &encoded)?;
        }
        selected.insert(
            block.digest.clone(),
            item.choice.map(|base| base.digest.clone()),
        );
    }
    let mut manifest = Manifest {
        version: 1,
        identity: target.identity,
        blocks: target.blocks,
    };
    for block in &mut manifest.blocks {
        block.base.clone_from(&selected[&block.digest]);
        if block.base.is_some() {
            manifest.version = 2;
        }
    }
    let transfer =
        plan_verified_manifest(&manifest, output_store, receiver).map_err(|err| err.to_string())?;
    let sha = publish_manifest(output_manifest, &manifest)?;
    println!(
        "{}",
        serde_json::json!({"manifest_sha256": sha, "plan": transfer})
    );
    Ok(())
}
