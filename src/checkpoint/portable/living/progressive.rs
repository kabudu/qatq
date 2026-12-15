use super::*;
use std::{
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc::sync_channel,
    },
    thread,
};

/// A layer becomes visible only after both K and V streams verify.
pub struct Layer {
    pub id: u32,
    pub k: Vec<u8>,
    pub v: Vec<u8>,
}
impl Snapshot<'_> {
    /// Consume layers in manifest order. Stage effects privately until this
    /// returns Ok. An early return cancels remaining work and joins the worker.
    /// The caller owns and must limit any retained layers.
    pub fn with_layers<T>(
        &self,
        ahead: usize,
        cancel: &AtomicBool,
        consume: impl FnOnce(&mut dyn Iterator<Item = Fallible<Layer>>) -> Fallible<T>,
    ) -> Fallible<T> {
        self.with_workers(1, ahead, cancel, consume)
    }
    /// Use one bounded queue per worker. Delivery remains in layer order.
    pub fn with_workers<T>(
        &self,
        jobs: usize,
        ahead: usize,
        cancel: &AtomicBool,
        consume: impl FnOnce(&mut dyn Iterator<Item = Fallible<Layer>>) -> Fallible<T>,
    ) -> Fallible<T> {
        let size = self
            .tokens()
            .checked_mul(self.stride)
            .ok_or("stream overflow")?;
        if !(1..=8).contains(&jobs) || ahead > 8 || size > (64 << 20) / (jobs * (ahead + 1) + 1) {
            return Err("layer pipeline exceeds budget".into());
        }

        let stopped = AtomicBool::new(false);
        let active = || !cancel.load(Ordering::Acquire) && !stopped.load(Ordering::Acquire);
        let read = |stream: usize| -> Fallible<Vec<u8>> {
            if self.m.streams[stream].len() == 1 && active() {
                return self.unpack(stream, 0);
            }
            let mut data = Vec::with_capacity(size);
            for i in 0..self.m.streams[stream].len() {
                if !active() {
                    return Err("cancelled".into());
                }
                data.extend(self.unpack(stream, i)?)
            }
            Ok(data)
        };
        thread::scope(|scope| {
            let mut queues = Vec::new();
            let mut workers = Vec::new();
            for j in 0..jobs {
                let (send, recv) = sync_channel(ahead);
                queues.push(recv);
                let worker = thread::Builder::new()
                    .name("qatq-layer".into())
                    .spawn_scoped(scope, move || {
                        for (i, &id) in self
                            .geometry()
                            .layers
                            .iter()
                            .enumerate()
                            .skip(j)
                            .step_by(jobs)
                        {
                            if !active() {
                                return Err("cancelled".to_owned());
                            }
                            let layer = read(2 * i).and_then(|k| {
                                Ok(Layer {
                                    id,
                                    k,
                                    v: read(2 * i + 1)?,
                                })
                            });
                            let failure = layer.is_err();
                            if send.send(layer).is_err() || failure {
                                return Err("layer delivery failed".to_owned());
                            }
                        }
                        Ok(())
                    })
                    .map_err(err)?;
                workers.push(worker);
            }
            let mut iter = (0..self.geometry().layers.len()).map_while(|i| {
                let v = queues[i % jobs].recv().ok()?;
                (!cancel.load(Ordering::Acquire)).then_some(v)
            });
            let mut delivered = 0;
            let result = consume(&mut iter.by_ref().inspect(|v| {
                if v.is_ok() {
                    delivered += 1
                }
            }));
            stopped.store(true, Ordering::Release);
            drop(queues);
            let mut status = Ok(());
            for worker in workers {
                status = status.and(worker.join().map_err(|_| "layer worker failed")?);
            }
            let value = result?;
            status?;
            if cancel.load(Ordering::Acquire) || delivered != self.geometry().layers.len() {
                return Err("incomplete layer consumption".into());
            }
            Ok(value)
        })
    }
}
