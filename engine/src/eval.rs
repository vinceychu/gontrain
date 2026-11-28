//! Position evaluators: CPU GTNN, uniform bootstrap, and the Unix eval server.
//!
//! Every evaluator speaks the engine's feature width (C = 12, G = 5). A batch is
//! `globals.len() / G` positions, planes packed sample-major.

use std::sync::Arc;

use crate::nn::{self, HeadOut, Net};
use crate::{GLOBALS, PLANES};

pub trait Evaluator: Send + Sync {
    fn evaluate(&self, n: usize, planes: &[f32], globals: &[f32]) -> Result<Vec<HeadOut>, String>;
    fn name(&self) -> &str;
}

pub struct UniformEvaluator;

impl Evaluator for UniformEvaluator {
    fn evaluate(&self, n: usize, planes: &[f32], globals: &[f32]) -> Result<Vec<HeadOut>, String> {
        let batch = batch_len(n, planes, globals)?;
        let n2 = n * n;
        let mut out = Vec::with_capacity(batch);
        for _ in 0..batch {
            out.push(HeadOut {
                policy_logits: vec![0.0; n2 + 1],
                win: 0.5,
                score: 0.0,
                ownership: vec![0.0; n2],
            });
        }
        Ok(out)
    }

    fn name(&self) -> &str {
        "uniform"
    }
}

pub struct CpuEvaluator {
    pub net: Arc<Net>,
    pub threads: usize,
}

impl CpuEvaluator {
    pub fn new(net: Net, threads: usize) -> Self {
        Self::from_shared(Arc::new(net), threads)
    }

    pub fn from_shared(net: Arc<Net>, threads: usize) -> Self {
        Self {
            net,
            threads: threads.max(1),
        }
    }
}

impl Evaluator for CpuEvaluator {
    fn evaluate(&self, n: usize, planes: &[f32], globals: &[f32]) -> Result<Vec<HeadOut>, String> {
        let cfg = self.net.config();
        if cfg.c != PLANES || cfg.g != GLOBALS {
            return Err(format!(
                "net C/G {}/{} does not match engine features {}/{}",
                cfg.c, cfg.g, PLANES, GLOBALS
            ));
        }
        let batch = batch_len(n, planes, globals)?;
        if batch == 0 {
            return Ok(Vec::new());
        }
        #[cfg(not(target_arch = "wasm32"))]
        if self.threads > 1 && batch > 1 {
            return eval_split(&self.net, n, planes, globals, batch, self.threads);
        }
        nn::forward(&self.net, planes, globals, batch, n)
    }

    fn name(&self) -> &str {
        &self.net.name
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn eval_split(
    net: &Net,
    n: usize,
    planes: &[f32],
    globals: &[f32],
    batch: usize,
    threads: usize,
) -> Result<Vec<HeadOut>, String> {
    let threads = threads.min(batch).max(1);
    let chunk = batch.div_ceil(threads);
    let per_p = PLANES * n * n;
    let per_g = GLOBALS;
    let mut parts: Vec<Result<Vec<HeadOut>, String>> = Vec::new();
    std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for t in 0..threads {
            let start = t * chunk;
            if start >= batch {
                break;
            }
            let end = (start + chunk).min(batch);
            let ps = &planes[start * per_p..end * per_p];
            let gs = &globals[start * per_g..end * per_g];
            handles.push(scope.spawn(move || nn::forward(net, ps, gs, end - start, n)));
        }
        for h in handles {
            parts.push(h.join().unwrap_or_else(|_| Err("eval thread panicked".into())));
        }
    });
    let mut out = Vec::with_capacity(batch);
    for p in parts {
        out.extend(p?);
    }
    Ok(out)
}

pub fn batch_len(n: usize, planes: &[f32], globals: &[f32]) -> Result<usize, String> {
    if n == 0 || n > crate::MAX_BOARD {
        return Err("bad board size".into());
    }
    if globals.len() % GLOBALS != 0 {
        return Err("globals len".into());
    }
    let batch = globals.len() / GLOBALS;
    let expect = batch * PLANES * n * n;
    if planes.len() != expect {
        return Err(format!("planes len {} != {}", planes.len(), expect));
    }
    Ok(batch)
}

/// `uniform`, `cpu:path.gtnn`, or `server:/path.sock`.
#[cfg(not(target_arch = "wasm32"))]
pub fn open_evaluator(spec: &str, threads: usize) -> Result<Arc<dyn Evaluator>, String> {
    if spec == "uniform" {
        return Ok(Arc::new(UniformEvaluator));
    }
    if let Some(path) = spec.strip_prefix("cpu:") {
        let net = Net::load(std::path::Path::new(path))?;
        return Ok(Arc::new(CpuEvaluator::new(net, threads)));
    }
    if let Some(path) = spec.strip_prefix("server:") {
        return Ok(Arc::new(ServerEvaluator::connect(path)?));
    }
    Err(format!("unknown evaluator '{spec}' (uniform | cpu:FILE | server:SOCK)"))
}

#[cfg(not(target_arch = "wasm32"))]
pub struct ServerEvaluator {
    // A small pool of connections so several batches can be in flight at once; the server
    // merges them into large GPU batches. One locked stream serialised every round trip.
    streams: Vec<std::sync::Mutex<std::os::unix::net::UnixStream>>,
    next: std::sync::atomic::AtomicUsize,
    name: String,
}

#[cfg(not(target_arch = "wasm32"))]
impl ServerEvaluator {
    pub fn connect(path: &str) -> Result<Self, String> {
        let pool = std::env::var("GONTRAIN_SERVER_CONNS").ok().and_then(|v| v.parse().ok()).unwrap_or(8usize);
        Self::connect_pool(path, pool)
    }

    /// `pool` connections (clamped to 1..=64), so that many batches can be in flight.
    pub fn connect_pool(path: &str, pool: usize) -> Result<Self, String> {
        let pool = pool.clamp(1, 64);
        let mut streams = Vec::with_capacity(pool);
        for _ in 0..pool {
            let stream = std::os::unix::net::UnixStream::connect(path)
                .map_err(|e| format!("connect {path}: {e}"))?;
            let _ = stream.set_read_timeout(Some(std::time::Duration::from_secs(120)));
            let _ = stream.set_write_timeout(Some(std::time::Duration::from_secs(30)));
            streams.push(std::sync::Mutex::new(stream));
        }
        Ok(Self {
            streams,
            next: std::sync::atomic::AtomicUsize::new(0),
            name: format!("server:{path}"),
        })
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl Evaluator for ServerEvaluator {
    fn evaluate(&self, n: usize, planes: &[f32], globals: &[f32]) -> Result<Vec<HeadOut>, String> {
        let batch = batch_len(n, planes, globals)?;
        let n2 = n * n;
        // Take a free connection if there is one, else wait on the round-robin pick.
        let k = self.next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let mut guard = None;
        for i in 0..self.streams.len() {
            if let Ok(g) = self.streams[(k + i) % self.streams.len()].try_lock() {
                guard = Some(g);
                break;
            }
        }
        let mut guard = match guard {
            Some(g) => g,
            None => self.streams[k % self.streams.len()].lock().map_err(|_| "eval server lock".to_string())?,
        };
        use std::io::Write;
        write_u32(&mut *guard, batch as u32)?;
        write_u32(&mut *guard, n as u32)?;
        // DESIGN.md protocol: n x (planes, globals) interleaved per position. Writing all planes
        // and then all globals scrambled every batch with n > 1 (both the GPU server and the
        // mock read interleaved records).
        let per_p = planes.len() / batch.max(1);
        let per_g = globals.len() / batch.max(1);
        let mut buf = Vec::with_capacity((planes.len() + globals.len()) * 4);
        for i in 0..batch {
            for x in &planes[i * per_p..(i + 1) * per_p] {
                buf.extend_from_slice(&x.to_le_bytes());
            }
            for x in &globals[i * per_g..(i + 1) * per_g] {
                buf.extend_from_slice(&x.to_le_bytes());
            }
        }
        guard.write_all(&buf).map_err(|e| e.to_string())?;
        guard.flush().map_err(|e| e.to_string())?;
        let per = 2 * n2 + 3;
        let all = read_f32s(&mut *guard, batch * per)?; // one read for the whole reply
        drop(guard);
        let mut out = Vec::with_capacity(batch);
        let fin = |x: f32, d: f32| if x.is_finite() { x } else { d };
        for r in all.chunks_exact(per) {
            // A non-finite reply must never reach the tree (it turns whole subtrees into NaN).
            out.push(HeadOut {
                policy_logits: r[..n2 + 1].iter().map(|&x| fin(x, 0.0)).collect(),
                win: fin(r[n2 + 1], 0.5).clamp(0.0, 1.0),
                score: fin(r[n2 + 2], 0.0),
                ownership: r[n2 + 3..].iter().map(|&x| fin(x, 0.0)).collect(),
            });
        }
        Ok(out)
    }

    fn name(&self) -> &str {
        &self.name
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn write_u32(w: &mut impl std::io::Write, v: u32) -> Result<(), String> {
    w.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())
}

#[cfg(not(target_arch = "wasm32"))]
fn write_f32s(w: &mut impl std::io::Write, xs: &[f32]) -> Result<(), String> {
    let mut buf = Vec::with_capacity(xs.len() * 4);
    for x in xs {
        buf.extend_from_slice(&x.to_le_bytes());
    }
    w.write_all(&buf).map_err(|e| e.to_string())
}

#[cfg(not(target_arch = "wasm32"))]
fn read_f32s(r: &mut impl std::io::Read, n: usize) -> Result<Vec<f32>, String> {
    let mut bytes = vec![0u8; n * 4];
    r.read_exact(&mut bytes).map_err(|e| format!("eval server read: {e}"))?;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let s = i * 4;
        out.push(f32::from_le_bytes([bytes[s], bytes[s + 1], bytes[s + 2], bytes[s + 3]]));
    }
    Ok(out)
}

/// A stand-in for `trainer/evalserver.py` that speaks the same Unix-socket protocol and
/// answers instantly with deterministic pseudo-random heads (a hash of each position's
/// planes). Used by tests and by `gontrain mock-evalserver` to measure the engine side of
/// GPU self-play / matches without a GPU. One thread per connection; runs until the
/// listener fails. `bias` shifts every win probability (lets two mock servers differ).
#[cfg(not(target_arch = "wasm32"))]
pub fn serve_mock(listener: std::os::unix::net::UnixListener, bias: f32) {
    serve_mock_counted(listener, bias, None)
}

/// [`serve_mock`] that adds every served position to `served`, if given.
#[cfg(not(target_arch = "wasm32"))]
pub fn serve_mock_counted(
    listener: std::os::unix::net::UnixListener,
    bias: f32,
    served: Option<Arc<std::sync::atomic::AtomicU64>>,
) {
    for conn in listener.incoming() {
        let Ok(sock) = conn else { break };
        let served = served.clone();
        std::thread::spawn(move || {
            let _ = mock_conn(sock, bias, served.as_deref());
        });
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn mock_conn(
    mut sock: std::os::unix::net::UnixStream,
    bias: f32,
    served: Option<&std::sync::atomic::AtomicU64>,
) -> std::io::Result<()> {
    use std::io::{Read, Write};
    let mut body = Vec::new();
    let mut reply = Vec::new();
    loop {
        let mut hdr = [0u8; 8];
        if sock.read_exact(&mut hdr).is_err() {
            return Ok(());
        }
        let npos = u32::from_le_bytes(hdr[0..4].try_into().unwrap()) as usize;
        let n = u32::from_le_bytes(hdr[4..8].try_into().unwrap()) as usize;
        if n == 0 || n > crate::MAX_BOARD {
            return Ok(());
        }
        let n2 = n * n;
        let per = (PLANES * n2 + GLOBALS) * 4;
        body.resize(npos * per, 0);
        sock.read_exact(&mut body)?;
        if let Some(c) = served {
            c.fetch_add(npos as u64, std::sync::atomic::Ordering::Relaxed);
        }
        reply.clear();
        for i in 0..npos {
            let rec = &body[i * per..(i + 1) * per];
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            for chunk in rec.chunks_exact(4) {
                h = (h ^ (chunk[0] as u64 | (chunk[3] as u64) << 8)).wrapping_mul(0x100_0000_01b3);
            }
            let mut x = h | 1;
            let mut next = || {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                ((x >> 40) as f32) / ((1u64 << 24) as f32)
            };
            for _ in 0..(n2 + 1) {
                reply.extend_from_slice(&(2.0 * next() - 1.0).to_le_bytes());
            }
            let win = (0.3 + 0.4 * next() + bias).clamp(0.0, 1.0);
            reply.extend_from_slice(&win.to_le_bytes());
            reply.extend_from_slice(&(4.0 * next() - 2.0).to_le_bytes());
            for _ in 0..n2 {
                reply.extend_from_slice(&0f32.to_le_bytes());
            }
        }
        sock.write_all(&reply)?;
    }
}

/// Merges `evaluate` calls from several search threads into larger forwards.
#[cfg(not(target_arch = "wasm32"))]
pub struct Batcher {
    inner: Arc<dyn Evaluator>,
    max_positions: usize,
    workers: usize,
    mu: std::sync::Mutex<BatchState>,
    cv: std::sync::Condvar,
}

#[cfg(not(target_arch = "wasm32"))]
struct BatchState {
    queue: Vec<Ticket>,
    next_id: u64,
    waiting: usize,
}

#[cfg(not(target_arch = "wasm32"))]
struct Ticket {
    id: u64,
    n: usize,
    planes: Vec<f32>,
    globals: Vec<f32>,
    /// 0 pending, 1 in flight, 2 ready.
    state: u8,
    result: Option<Result<Vec<HeadOut>, String>>,
}

#[cfg(not(target_arch = "wasm32"))]
impl Batcher {
    pub fn new(inner: Arc<dyn Evaluator>, workers: usize, max_positions: usize) -> Self {
        Self {
            inner,
            max_positions: max_positions.max(1),
            workers: workers.max(1),
            mu: std::sync::Mutex::new(BatchState {
                queue: Vec::new(),
                next_id: 1,
                waiting: 0,
            }),
            cv: std::sync::Condvar::new(),
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl Evaluator for Batcher {
    fn evaluate(&self, n: usize, planes: &[f32], globals: &[f32]) -> Result<Vec<HeadOut>, String> {
        if self.workers <= 1 {
            return self.inner.evaluate(n, planes, globals);
        }
        let batch = batch_len(n, planes, globals)?;
        if batch == 0 {
            return Ok(Vec::new());
        }
        let mut guard = self.mu.lock().map_err(|_| "batcher lock".to_string())?;
        let id = guard.next_id;
        guard.next_id += 1;
        guard.queue.push(Ticket {
            id,
            n,
            planes: planes.to_vec(),
            globals: globals.to_vec(),
            state: 0,
            result: None,
        });
        let mut timed_out = false;
        loop {
            if let Some(r) = take_ready(&mut guard, id) {
                return r;
            }
            let pending = pending_positions(&guard, n);
            let should = pending >= self.max_positions || timed_out || guard.waiting + 1 >= self.workers;
            if should && pending > 0 {
                if let Some(grabbed) = grab_pending(&mut guard, n, self.max_positions) {
                    drop(guard);
                    let merged = run_grabbed(self.inner.as_ref(), n, &grabbed);
                    guard = self.mu.lock().map_err(|_| "batcher lock".to_string())?;
                    store_grabbed(&mut guard, grabbed, merged);
                    self.cv.notify_all();
                    timed_out = false;
                    continue;
                }
            }
            guard.waiting += 1;
            let (g, wait) = self
                .cv
                .wait_timeout(guard, std::time::Duration::from_millis(2))
                .map_err(|_| "batcher wait".to_string())?;
            guard = g;
            guard.waiting = guard.waiting.saturating_sub(1);
            timed_out = wait.timed_out();
        }
    }

    fn name(&self) -> &str {
        self.inner.name()
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn pending_positions(state: &BatchState, n: usize) -> usize {
    state
        .queue
        .iter()
        .filter(|t| t.state == 0 && t.n == n)
        .map(|t| t.globals.len() / GLOBALS)
        .sum()
}

#[cfg(not(target_arch = "wasm32"))]
struct Grabbed {
    id: u64,
    batch: usize,
    planes: Vec<f32>,
    globals: Vec<f32>,
}

#[cfg(not(target_arch = "wasm32"))]
fn grab_pending(state: &mut BatchState, n: usize, max_positions: usize) -> Option<Vec<Grabbed>> {
    let mut out = Vec::new();
    let mut count = 0usize;
    for t in state.queue.iter_mut() {
        if t.state != 0 || t.n != n {
            continue;
        }
        let b = t.globals.len() / GLOBALS;
        if count > 0 && count + b > max_positions {
            break;
        }
        t.state = 1;
        out.push(Grabbed {
            id: t.id,
            batch: b,
            planes: std::mem::take(&mut t.planes),
            globals: std::mem::take(&mut t.globals),
        });
        count += b;
        if count >= max_positions {
            break;
        }
    }
    if out.is_empty() {
        None
    } else {
        Some(out)
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn run_grabbed(
    inner: &dyn Evaluator,
    n: usize,
    grabbed: &[Grabbed],
) -> Result<Vec<HeadOut>, String> {
    let mut planes = Vec::new();
    let mut globals = Vec::new();
    for g in grabbed {
        planes.extend_from_slice(&g.planes);
        globals.extend_from_slice(&g.globals);
    }
    inner.evaluate(n, &planes, &globals)
}

#[cfg(not(target_arch = "wasm32"))]
fn store_grabbed(state: &mut BatchState, grabbed: Vec<Grabbed>, merged: Result<Vec<HeadOut>, String>) {
    match merged {
        Err(e) => {
            for g in grabbed {
                if let Some(t) = state.queue.iter_mut().find(|t| t.id == g.id) {
                    t.state = 2;
                    t.result = Some(Err(e.clone()));
                }
            }
        }
        Ok(all) => {
            if all.len() != grabbed.iter().map(|g| g.batch).sum::<usize>() {
                let err = format!("batched eval returned {} heads", all.len());
                for g in grabbed {
                    if let Some(t) = state.queue.iter_mut().find(|t| t.id == g.id) {
                        t.state = 2;
                        t.result = Some(Err(err.clone()));
                    }
                }
                return;
            }
            let mut rest = all;
            let mut taken = Vec::with_capacity(grabbed.len());
            for g in &grabbed {
                let tail = rest.split_off(g.batch);
                taken.push((g.id, rest));
                rest = tail;
            }
            for (id, heads) in taken {
                if let Some(t) = state.queue.iter_mut().find(|t| t.id == id) {
                    t.state = 2;
                    t.result = Some(Ok(heads));
                }
            }
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn take_ready(state: &mut BatchState, id: u64) -> Option<Result<Vec<HeadOut>, String>> {
    let pos = state.queue.iter().position(|t| t.id == id && t.state == 2)?;
    state.queue.remove(pos).result
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::Board;
    use crate::features::encode;

    #[test]
    fn uniform_batch_shape() {
        let b = Board::new(5, 7.5);
        let f = encode(&b);
        let mut planes = f.planes.clone();
        let mut globals = f.globals.to_vec();
        planes.extend_from_slice(&f.planes);
        globals.extend_from_slice(&f.globals);
        let out = UniformEvaluator.evaluate(5, &planes, &globals).unwrap();
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].policy_logits.len(), 26);
        assert!((out[0].win - 0.5).abs() < 1e-6);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn server_batch_equals_singles() {
        // Regression: the client wrote all planes then all globals, the protocol (and every
        // server) is interleaved per position. A batch must give exactly the single answers.
        use std::os::unix::net::UnixListener;
        let path = std::env::temp_dir().join(format!("gontrain-batch-{}.sock", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let listener = UnixListener::bind(&path).unwrap();
        std::thread::spawn(move || serve_mock(listener, 0.0));
        let ev = ServerEvaluator::connect(path.to_str().unwrap()).unwrap();
        let mut boards = vec![Board::new(9, 7.5)];
        for mv in [40u16, 30, 50] {
            let mut b = boards.last().unwrap().clone();
            b.play(mv).unwrap();
            boards.push(b);
        }
        let (mut planes, mut globals) = (Vec::new(), Vec::new());
        let mut singles = Vec::new();
        for b in &boards {
            let f = encode(b);
            singles.push(ev.evaluate(9, &f.planes, &f.globals).unwrap().remove(0));
            planes.extend_from_slice(&f.planes);
            globals.extend_from_slice(&f.globals);
        }
        let batch = ev.evaluate(9, &planes, &globals).unwrap();
        let _ = std::fs::remove_file(&path);
        for (a, b) in batch.iter().zip(&singles) {
            assert_eq!(a.policy_logits, b.policy_logits);
            assert_eq!(a.win, b.win);
            assert_eq!(a.ownership, b.ownership);
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn server_roundtrip_endian() {
        use std::io::{Read, Write};
        use std::os::unix::net::UnixListener;
        let path = std::env::temp_dir().join(format!("gontrain-eval-{}.sock", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let listener = UnixListener::bind(&path).unwrap();
        let server = std::thread::spawn(move || {
            let (mut sock, _) = listener.accept().unwrap();
            let mut hdr = [0u8; 8];
            sock.read_exact(&mut hdr).unwrap();
            let npos = u32::from_le_bytes(hdr[0..4].try_into().unwrap());
            let n = u32::from_le_bytes(hdr[4..8].try_into().unwrap()) as usize;
            assert_eq!(npos, 1);
            let n2 = n * n;
            let mut body = vec![0u8; (PLANES * n2 + GLOBALS) * 4];
            sock.read_exact(&mut body).unwrap();
            let mut reply = Vec::new();
            for i in 0..(n2 + 1) {
                reply.extend_from_slice(&(i as f32).to_le_bytes());
            }
            reply.extend_from_slice(&0.25f32.to_le_bytes());
            reply.extend_from_slice(&1.5f32.to_le_bytes());
            for _ in 0..n2 {
                reply.extend_from_slice(&(-0.5f32).to_le_bytes());
            }
            sock.write_all(&reply).unwrap();
        });
        let ev = ServerEvaluator::connect(path.to_str().unwrap()).unwrap();
        let b = Board::new(5, 7.5);
        let f = encode(&b);
        let out = ev.evaluate(5, &f.planes, &f.globals).unwrap();
        server.join().unwrap();
        let _ = std::fs::remove_file(&path);
        assert!((out[0].policy_logits[3] - 3.0).abs() < 1e-6);
        assert!((out[0].win - 0.25).abs() < 1e-6);
        assert!((out[0].score - 1.5).abs() < 1e-6);
        assert!((out[0].ownership[0] + 0.5).abs() < 1e-6);
    }
}
