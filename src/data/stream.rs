//! Overlap decompression and CSV parsing with a fixed pool. Reader drop also
//! closes both channels, so a parse error never leaves a blocked worker.
use anyhow::{Context, Result};
use flate2::bufread::MultiGzDecoder;
use std::{
    fs::File,
    io::{self, BufReader, Read},
    path::Path,
    sync::mpsc::{Receiver, SyncSender, sync_channel},
    thread,
};

// The discriminants are part of the input-cache keys.
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum Compression {
    Plain = 0,
    Gzip = 1,
    Zstd = 2,
}

pub(crate) fn compression(path: &Path) -> Compression {
    match path.extension().and_then(|x| x.to_str()) {
        Some("gz") => Compression::Gzip,
        Some("zst") => Compression::Zstd,
        _ => Compression::Plain,
    }
}

pub(crate) fn open(path: &Path) -> Result<Box<dyn Read + Send>> {
    let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
    Ok(match compression(path) {
        Compression::Plain => Box::new(file),
        Compression::Gzip => Box::new(MultiGzDecoder::new(BufReader::with_capacity(CHUNK, file))),
        Compression::Zstd => Box::new(zstd::Decoder::new(file)?),
    })
}

pub(crate) fn table<T>(
    path: &Path,
    threads: usize,
    mut parse: impl FnMut(&mut dyn Read) -> Result<T>,
) -> Result<T> {
    let mut reader = open(path)?;
    if threads >= 2 && compression(path) != Compression::Plain {
        parallel(reader, parse)
    } else {
        parse(&mut reader)
    }
}

const BUFFERS: usize = 3;
pub(crate) const CHUNK: usize = 1024 * 1024;
type Block = (Box<[u8]>, usize);

struct Pipe {
    ready: Receiver<io::Result<Block>>,
    free: SyncSender<Box<[u8]>>,
    current: Option<Block>,
    offset: usize,
}

impl Read for Pipe {
    fn read(&mut self, dst: &mut [u8]) -> io::Result<usize> {
        if dst.is_empty() {
            return Ok(0);
        }
        if self.current.is_none() {
            let Ok(block) = self.ready.recv() else {
                return Ok(0);
            };
            self.current = Some(block?);
            self.offset = 0;
        }
        let (block, len) = self.current.as_ref().unwrap();
        let n = (len - self.offset).min(dst.len());
        dst[..n].copy_from_slice(&block[self.offset..self.offset + n]);
        self.offset += n;
        if self.offset == *len {
            let (block, _) = self.current.take().unwrap();
            let _ = self.free.send(block);
        }
        Ok(n)
    }
}

fn fill(src: &mut impl Read, buf: &mut [u8]) -> io::Result<usize> {
    let mut len = 0;
    while len < buf.len() {
        match src.read(&mut buf[len..]) {
            Ok(0) => break,
            Ok(n) => len += n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(len)
}

pub(crate) fn parallel<T>(
    mut src: impl Read + Send,
    parse: impl FnOnce(&mut dyn Read) -> Result<T>,
) -> Result<T> {
    thread::scope(|scope| {
        let (send, ready) = sync_channel(BUFFERS);
        let (free, receive) = sync_channel(BUFFERS);
        for _ in 0..BUFFERS {
            free.send(vec![0; CHUNK].into_boxed_slice()).unwrap();
        }
        thread::Builder::new()
            .name("tpm-decompress".into())
            .spawn_scoped(scope, move || {
                while let Ok(mut buf) = receive.recv() {
                    match fill(&mut src, &mut buf) {
                        Ok(0) => break,
                        Ok(n) => {
                            if send.send(Ok((buf, n))).is_err() || n < CHUNK {
                                break;
                            }
                        }
                        Err(e) => {
                            let _ = send.send(Err(e));
                            break;
                        }
                    }
                }
            })?;
        parse(&mut Pipe {
            ready,
            free,
            current: None,
            offset: 0,
        })
    })
}
