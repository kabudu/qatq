use std::{
    collections::{HashMap, HashSet, VecDeque},
    fs,
    io::{self, Write},
    path::Path,
};

use super::{
    Block, DELTA_MANIFEST_OVERHEAD, Manifest, TransferObject, TransferPlan, decode_object,
    encode_object, load_manifest, publish_manifest, read_file, read_independent, read_manifest,
    read_resolved, write_staged,
};

const MAX_BASES: usize = 4;
const MAX_EVALUATED_BYTES: usize = 16 * 1024 * 1024;
const HELP: &str = "qatq checkpoint plan-adaptive <manifest> <sha> <identity> <source-store> <receiver-store> <new-store> <output-manifest> <request-cost-bytes> <delta-cost-bytes> [<v1-base-manifest> <sha> ...]";

struct Target<'a> {
    block: &'a Block,
    cached: bool,
    choice: Option<&'a Block>,
    gain: u64,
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

struct Evaluated<'a> {
    bytes: usize,
    encoded: HashMap<(&'a str, Option<&'a str>), Vec<u8>>,
}

impl<'a> Evaluated<'a> {
    fn retain(&mut self, target: &'a Block, base: Option<&'a Block>, encoded: Vec<u8>) {
        if self.bytes + encoded.len() <= MAX_EVALUATED_BYTES {
            self.bytes += encoded.len();
            self.encoded.insert(
                (
                    target.digest.as_str(),
                    base.map(|base| base.digest.as_str()),
                ),
                encoded,
            );
        }
    }

    fn take(&mut self, target: &'a Block, base: Option<&'a Block>) -> Option<Vec<u8>> {
        let size = self.encoded.remove(&(
            target.digest.as_str(),
            base.map(|base| base.digest.as_str()),
        ))?;
        self.bytes -= size.len();
        Some(size)
    }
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

struct OutputStore<'a> {
    path: &'a Path,
    objects: HashSet<String>,
    committed: bool,
}

impl OutputStore<'_> {
    fn write(&mut self, name: &str, bytes: &[u8]) -> Result<bool, String> {
        if self.objects.contains(name) {
            return Ok(false);
        }
        write_staged(&self.path.join(name), true, |file| {
            file.write_all(bytes).map_err(|err| err.to_string())
        })?;
        self.objects.insert(name.to_owned());
        Ok(true)
    }
}

impl Drop for OutputStore<'_> {
    fn drop(&mut self) {
        if !self.committed {
            for name in &self.objects {
                let _ = fs::remove_file(self.path.join(name));
            }
            let _ = fs::remove_dir(self.path);
        }
    }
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
    let mut candidates = HashMap::<&str, (u64, Vec<&Block>)>::new();
    for block in &target.blocks {
        let (occurrences, options) = candidates.entry(&block.digest).or_default();
        *occurrences += 1;
        for base in by_span.get(&block.span).into_iter().flatten() {
            if options.len() == MAX_BASES {
                break;
            }
            if base.digest != block.digest && !options.iter().any(|old| old.digest == base.digest) {
                options.push(base);
            }
        }
    }

    let mut targets = Vec::new();
    let mut evaluated = Evaluated {
        bytes: 0,
        encoded: HashMap::new(),
    };
    let mut cache = BaseCache::new();
    let mut scratch = Vec::new();
    let mut groups = HashMap::<&str, Group<'_>>::new();
    for block in target.unique_blocks() {
        let (occurrences, bases) = &candidates[block.digest.as_str()];
        let mut cached = super::have(receiver, block)?;
        let mut cached_base = None;
        if !cached {
            for &base in bases {
                if receiver.join(block.delta_name(base)).is_file()
                    && super::have(
                        receiver,
                        &Block {
                            span: block.span.clone(),
                            digest: block.digest.clone(),
                            base: Some(base.digest.clone()),
                        },
                    )?
                {
                    cached = true;
                    cached_base = Some(base);
                    break;
                }
            }
        }
        let index = targets.len();
        targets.push(Target {
            block,
            cached,
            choice: cached_base,
            gain: 0,
        });
        if cached {
            continue;
        }
        let overhead = DELTA_MANIFEST_OVERHEAD as u64 * occurrences + decode_cost;
        if (block.span.len as u64 + 1) <= overhead || bases.is_empty() {
            continue;
        }
        let (raw, encoded) = standalone(source, block)?;
        let direct_cost = encoded.len() as u64;
        evaluated.retain(block, None, encoded);
        if direct_cost <= overhead {
            continue;
        }
        for base in bases {
            let Ok((base_raw, base_encoded)) = cache.get(source, receiver, base) else {
                // A candidate may no longer be available. The independent target still works.
                continue;
            };
            let delta = delta(base_raw, &raw, &mut scratch)?;
            let gain = direct_cost.saturating_sub(delta.len() as u64 + overhead);
            if gain == 0 {
                continue;
            }
            evaluated.retain(block, Some(base), delta);
            let cost = base_encoded
                .as_ref()
                .map_or(0, |bytes| bytes.len() as u64 + io_cost);
            let group = groups.entry(&base.digest).or_insert_with(|| Group {
                base,
                cost,
                options: Vec::new(),
            });
            group.options.push((index, gain));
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
            .map(|&(i, gain)| gain.saturating_sub(targets[i].gain))
            .sum();
        if remaining > group.cost {
            for &(i, gain) in &group.options {
                if gain > targets[i].gain {
                    targets[i].choice = Some(group.base);
                    targets[i].gain = gain;
                }
            }
        }
    }
    // A target used as a one-hop base must be delivered in its standalone
    // representation. Never send its own delta in addition to that object.
    let used_bases: HashSet<_> = targets
        .iter()
        .filter(|item| !item.cached)
        .filter_map(|item| item.choice.map(|base| base.digest.as_str()))
        .collect();
    for item in &mut targets {
        if !item.cached && used_bases.contains(item.block.digest.as_str()) {
            item.choice = None;
        }
    }
    let mut selected_gain = HashMap::new();
    for item in &targets {
        if !item.cached
            && let Some(base) = item.choice
        {
            *selected_gain.entry(base.digest.as_str()).or_insert(0_u64) += item.gain;
        }
    }
    let close: HashSet<_> = groups
        .iter()
        .filter(|group| {
            selected_gain
                .get(group.base.digest.as_str())
                .is_some_and(|gain| *gain <= group.cost)
        })
        .map(|group| group.base.digest.as_str())
        .collect();
    for item in &mut targets {
        if !item.cached
            && item
                .choice
                .is_some_and(|base| close.contains(base.digest.as_str()))
        {
            item.choice = None;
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
    let mut transfer = TransferPlan {
        reusable_blocks: 0,
        objects: Vec::new(),
        encoded_bytes: 0,
    };
    let mut store = OutputStore {
        path: output_store,
        objects: HashSet::new(),
        committed: false,
    };
    let mut add_object = |name: &str, bytes: &[u8]| -> Result<(), String> {
        if store.write(name, bytes)? {
            let encoded_bytes = bytes.len() as u64;
            transfer.encoded_bytes += encoded_bytes;
            transfer.objects.push(TransferObject {
                name: name.to_owned(),
                encoded_bytes,
            });
        }
        Ok(())
    };
    let mut cache = BaseCache::new();
    for item in targets {
        let block = item.block;
        if item.cached {
            transfer.reusable_blocks += 1;
            selected.insert(
                block.digest.clone(),
                item.choice
                    .map(|base| base.digest.clone())
                    .or_else(|| block.base.clone()),
            );
            continue;
        }
        if let Some(base) = item.choice {
            let (base_raw, base_encoded) = cache.get(source, receiver, base)?;
            if let Some(bytes) = base_encoded {
                add_object(&base.digest, bytes)?;
            }
            let encoded = match evaluated.take(block, Some(base)) {
                Some(bytes) => bytes,
                None => delta(base_raw, &read_resolved(source, block)?, &mut scratch)?,
            };
            add_object(&block.delta_name(base), &encoded)?;
        } else {
            let encoded = match evaluated.take(block, None) {
                Some(bytes) => bytes,
                None => standalone(source, block)?.1,
            };
            add_object(&block.digest, &encoded)?;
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
    let sha = publish_manifest(output_manifest, &manifest)?;
    store.committed = true;
    println!(
        "{}",
        serde_json::json!({"manifest_sha256": sha, "plan": transfer})
    );
    Ok(())
}
