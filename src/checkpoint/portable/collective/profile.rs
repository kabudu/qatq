//! Channel-conditioned rANS on the high plane after optional bf16 rotation.
//! The archive embeds class assignments and normalised counts, never the training samples.
use super::*;
// Four interleaved states break the symbol dependency chain. The byte
// stream is shared, so renormalisation consumes bytes in output order.
const LANES: usize = 4;
const SCALE: u32 = 16384;
const LOW: u32 = 1 << 23;
struct Model {
    freq: [u32; 256],
    start: [u32; 256],
    symbol: Vec<u8>,
}
impl Model {
    fn new(freq: [u32; 256]) -> Result<Self, String> {
        let mut start = [0; 256];
        let mut symbol = vec![0; SCALE as usize];
        let mut cursor = 0u32;
        for (i, &n) in freq.iter().enumerate() {
            if n == 0 || n > SCALE - cursor {
                return Err("bad profile count".into());
            }
            start[i] = cursor;
            symbol[cursor as usize..(cursor + n) as usize].fill(i as u8);
            cursor += n;
        }
        if cursor != SCALE {
            return Err("incomplete profile".into());
        }
        Ok(Self {
            freq,
            start,
            symbol,
        })
    }
    fn train(counts: [u64; 256]) -> Result<Self, String> {
        let total = counts.iter().sum::<u64>();
        if total == 0 {
            return Self::new([SCALE / 256; 256]);
        }
        let mass = u64::from(SCALE - 256);
        let mut freq = counts.map(|n| 1 + (n * mass / total) as u32);
        let mut order = std::array::from_fn::<_, 256, _>(|i| i);
        order.sort_by_key(|&i| std::cmp::Reverse(counts[i] * mass % total));
        let extra = SCALE - freq.iter().sum::<u32>();
        for &i in &order[..extra as usize] {
            freq[i] += 1;
        }
        Self::new(freq)
    }
    pub(super) fn write(&self, out: &mut Vec<u8>) {
        for n in self.freq {
            out.extend_from_slice(&(n as u16).to_le_bytes())
        }
    }
}
const _: () = assert!(BLOCK.is_multiple_of(2 * CHANNELS) && (1usize << 20).is_multiple_of(BLOCK));
const CHANNELS: usize = 1024;
const GROUPS: usize = 4;
const CLASSES: usize = 8;
pub(super) const SIZE: usize = GROUPS * CHANNELS + CLASSES * 512;
pub(super) struct Table {
    classes: Vec<u8>,
    models: Vec<Model>,
    rot: u32,
}
fn word16(p: &[u8], rot: u32) -> u16 {
    u16::from_le_bytes([p[0], p[1]]).rotate_left(rot)
}
impl Table {
    pub(super) fn train(raw: &[u8], ty: TensorDType) -> Result<Self, String> {
        if raw.is_empty() || raw.len() > super::super::MAX_RAW || !raw.len().is_multiple_of(2) {
            return Err("invalid training sample".into());
        }
        let rot = u32::from(ty == TensorDType::BF16);
        // Learn channel scale in four repeating 1 MiB bands. Every tile starts
        // on a full channel cycle, so no decoder-side layout inference is needed.
        let bucket = |i: usize| (i / (1 << 19) % GROUPS) * CHANNELS + i % CHANNELS;
        let mut sums = vec![(0u64, 0u64); CHANNELS * GROUPS];
        for (i, p) in raw.chunks_exact(2).enumerate() {
            let (sum, n) = &mut sums[bucket(i)];
            *sum += u64::from(u16::from_le_bytes([p[0], p[1]]) & 0x7fff);
            *n += 1;
        }
        let mut order: Vec<_> = (0..sums.len()).collect();
        order.sort_by_key(|&i| sums[i].0 / sums[i].1.max(1));
        let mut classes = vec![0; sums.len()];
        for (rank, i) in order.into_iter().enumerate() {
            classes[i] = (rank * CLASSES / sums.len()) as u8;
        }
        let mut counts = vec![[0u64; 256]; CLASSES];
        for (i, p) in raw.chunks_exact(2).enumerate() {
            counts[classes[bucket(i)] as usize][usize::from(word16(p, rot) >> 8)] += 1;
        }
        let models = counts
            .into_iter()
            .map(Model::train)
            .collect::<Result<_, _>>()?;
        Ok(Self {
            models,
            classes,
            rot,
        })
    }
    pub(super) fn write(&self, out: &mut Vec<u8>) {
        out.extend(&self.classes);
        for model in &self.models {
            model.write(out);
        }
    }
    pub(super) fn read(h: &mut &[u8], ty: TensorDType) -> Result<Option<Self>, String> {
        match word(h)? {
            0 => Ok(None),
            SIZE => {
                let classes = take(h, CHANNELS * GROUPS)?.to_vec();
                if classes.iter().any(|&x| x as usize >= CLASSES) {
                    return Err("bad channel class".into());
                }
                let mut models = Vec::new();
                for _ in 0..CLASSES {
                    let b = take(h, 512)?;
                    models.push(Model::new(std::array::from_fn(|i| {
                        u16::from_le_bytes([b[2 * i], b[2 * i + 1]]) as u32
                    }))?);
                }
                Ok(Some(Self {
                    classes,
                    models,
                    rot: u32::from(ty == TensorDType::BF16),
                }))
            }
            _ => Err("invalid profile length".into()),
        }
    }
    fn model(&self, group: usize, j: usize) -> &Model {
        &self.models[self.classes[group * CHANNELS + j % CHANNELS] as usize]
    }
    pub(super) fn encode(&self, raw: &[u8], offset: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(raw.len());
        let mut states = [LOW; LANES];
        let group = (offset >> 20) % GROUPS;
        for (j, pair) in raw.chunks_exact(2).enumerate().rev() {
            let mut state = states[j % LANES];
            let m = self.model(group, j);
            let i = usize::from(word16(pair, self.rot) >> 8);
            let f = m.freq[i];
            while state >= f * (LOW / SCALE * 256) {
                out.push(state as u8);
                state >>= 8;
            }
            states[j % LANES] = state / f * SCALE + state % f + m.start[i];
        }
        out.push(group as u8);
        out.reverse();
        for state in states {
            out.extend(state.to_le_bytes());
        }
        out.extend(raw.chunks_exact(2).map(|p| word16(p, self.rot) as u8));
        out
    }
    pub(super) fn decode(&self, data: &[u8], n: usize) -> Result<Vec<u8>, String> {
        if n == 0 || n > BLOCK || !n.is_multiple_of(2) {
            return Err("invalid profile output length".into());
        }
        let (&g, data) = data.split_first().ok_or("missing group")?;
        if g as usize >= GROUPS {
            return Err("bad profile group".into());
        }
        let offset = data
            .len()
            .checked_sub(n / 2 + 4 * LANES)
            .ok_or("short profile payload")?;
        let (mut stream, tail) = data.split_at(offset);
        let mut states = [0; LANES];
        for (state, b) in states.iter_mut().zip(tail.chunks_exact(4)) {
            *state = u32::from_le_bytes(b.try_into().unwrap());
            if !(LOW..LOW * 256).contains(state) {
                return Err("invalid rANS state".into());
            }
        }
        let mut out = Vec::with_capacity(n);
        for (j, &lo) in tail[4 * LANES..].iter().enumerate() {
            let mut state = states[j % LANES];
            let m = self.model(g as usize, j);
            let slot = state % SCALE;
            let sym = m.symbol[slot as usize];
            let i = sym as usize;
            out.extend(
                u16::from_le_bytes([lo, sym])
                    .rotate_right(self.rot)
                    .to_le_bytes(),
            );
            state = m.freq[i] * (state / SCALE) + (slot - m.start[i]);
            while state < LOW {
                state = (state << 8) | u32::from(take(&mut stream, 1)?[0]);
            }
            states[j % LANES] = state;
        }
        if states != [LOW; LANES] || !stream.is_empty() {
            return Err("invalid rANS end".into());
        }
        Ok(out)
    }
}
