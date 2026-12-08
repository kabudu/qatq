//! Bounded workers for local checkpoint object operations.

use std::{
    io::{self, Read, Write},
    path::Path,
    sync::mpsc::{Receiver, SyncSender, sync_channel},
    thread,
};

use super::{
    Block, Manifest, Span, have, read_pack_block, read_resolved, store_new_block, write_staged,
};

pub(super) const MAX_JOBS: usize = 16;

struct Worker<T, U> {
    input: SyncSender<T>,
    output: Receiver<Result<U, String>>,
}

fn run<T: Send, U: Send, R>(
    jobs: usize,
    work: impl Fn(T) -> Result<U, String> + Sync,
    operation: impl FnOnce(&[Worker<T, U>]) -> Result<R, String>,
) -> Result<R, String> {
    thread::scope(|scope| {
        let mut workers = Vec::with_capacity(jobs);
        for _ in 0..jobs {
            let (input, tasks) = sync_channel(1);
            let (results, output) = sync_channel(1);
            let work = &work;
            thread::Builder::new()
                .spawn_scoped(scope, move || {
                    while let Ok(task) = tasks.recv() {
                        if results.send(work(task)).is_err() {
                            break;
                        }
                    }
                })
                .map_err(|err| format!("start checkpoint worker: {err}"))?;
            workers.push(Worker { input, output });
        }
        operation(&workers)
    })
}

fn batch<T, U>(
    workers: &[Worker<T, U>],
    tasks: impl IntoIterator<Item = T>,
    mut consume: impl FnMut(U) -> Result<(), String>,
) -> Result<(), String> {
    let mut count = 0;
    for task in tasks {
        let worker = workers.get(count).expect("one task per checkpoint worker");
        worker
            .input
            .send(task)
            .map_err(|_| "checkpoint worker stopped")?;
        count += 1;
    }
    for worker in &workers[..count] {
        let output = worker
            .output
            .recv()
            .map_err(|_| "checkpoint worker stopped")??;
        consume(output)?;
    }
    Ok(())
}

pub(super) fn pack(
    store: &Path,
    input: &mut impl Read,
    spans: Vec<Span>,
    jobs: usize,
) -> Result<Vec<Block>, String> {
    let jobs = jobs.min(spans.len());
    let mut seen = std::collections::HashSet::new();
    let mut blocks = Vec::with_capacity(spans.len());
    let mut spans = spans.into_iter();
    run(
        jobs,
        |(block, raw): (Block, Vec<u8>)| {
            if !have(store, &block)? {
                store_new_block(store, &block, &raw, None)?;
            }
            Ok(())
        },
        |workers| {
            while !spans.as_slice().is_empty() {
                let mut tasks = Vec::with_capacity(jobs);
                for span in spans.by_ref().take(jobs) {
                    let mut raw = Vec::new();
                    let block = read_pack_block(input, span, &mut raw)?;
                    if seen.insert(block.digest.clone()) {
                        tasks.push((block.clone(), raw));
                    }
                    blocks.push(block);
                }
                batch(workers, tasks, |()| Ok(()))?;
            }
            Ok(blocks)
        },
    )
}

pub(super) fn restore(
    manifest: &Manifest,
    store: &Path,
    output: &Path,
    jobs: usize,
) -> Result<(), String> {
    write_staged(output, false, |file| {
        let mut file = io::BufWriter::with_capacity(128 * 1024, file);
        let jobs = jobs.min(manifest.blocks.len());
        run(
            jobs,
            |block: &Block| read_resolved(store, block),
            |workers| {
                for blocks in manifest.blocks.chunks(jobs) {
                    batch(workers, blocks, |raw| {
                        file.write_all(&raw).map_err(|err| err.to_string())
                    })?;
                }
                file.flush().map_err(|err| err.to_string())
            },
        )
    })
}
