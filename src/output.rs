//! All tabular reports use the same TSV serialization and optional compression.
use crate::config::OutputCompression;
use rayon::prelude::*;
use std::{
    fs::File,
    io::{self, Write},
    path::Path,
};

#[derive(Clone, Copy)]
pub(crate) struct Reports<'a> {
    pub path: &'a Path,
    pub compression: OutputCompression,
}

pub(crate) type Table = csv::Writer<Sink>;

impl Reports<'_> {
    pub fn stream(self, name: &str) -> io::Result<Sink> {
        match self.compression {
            OutputCompression::None => Ok(Sink::Plain(File::create(self.path.join(name))?)),
            OutputCompression::Zstd => Ok(Sink::Zstd {
                file: File::create(self.path.join(format!("{name}.zst")))?,
                buffer: Vec::new(),
                started: false,
            }),
        }
    }

    pub fn writer(self, name: &str) -> csv::Result<Table> {
        Ok(csv::WriterBuilder::new()
            .delimiter(b'\t')
            .from_writer(self.stream(name)?))
    }
}

// Independent frames allow bounded parallel compression. Keep the frame size
// and write order fixed across worker counts. Outside a configured pool (e.g.
// standalone predict), never start a global worker pool just to write a file.
const FRAME: usize = 1 << 20;
fn width() -> usize {
    if rayon::current_thread_index().is_some() {
        rayon::current_num_threads().min(4)
    } else {
        1
    }
}

pub(crate) enum Sink {
    Plain(File),
    Zstd {
        file: File,
        buffer: Vec<u8>,
        started: bool,
    },
}

fn encode(file: &mut File, data: &[u8]) -> io::Result<()> {
    if data.len() <= FRAME {
        return file.write_all(&zstd::bulk::compress(data, 1)?);
    }
    let compress = |s: &[u8]| zstd::bulk::compress(s, 1);
    if width() == 1 {
        for part in data.chunks(FRAME) {
            file.write_all(&compress(part)?)?;
        }
    } else {
        let frames = data
            .par_chunks(FRAME)
            .map(compress)
            .collect::<io::Result<Vec<_>>>()?;
        for frame in frames {
            file.write_all(&frame)?;
        }
    }
    Ok(())
}

impl Write for Sink {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        match self {
            Self::Plain(f) => f.write(bytes),
            Self::Zstd {
                file,
                buffer,
                started,
            } => {
                let mut rest = bytes;
                let limit = width() * FRAME;
                while !rest.is_empty() {
                    if buffer.len() >= limit {
                        encode(file, buffer)?;
                        *started = true;
                        buffer.clear();
                    }
                    let (chunk, tail) = rest.split_at(rest.len().min(limit - buffer.len()));
                    buffer.extend_from_slice(chunk);
                    rest = tail;
                }
                Ok(bytes.len())
            }
        }
    }
    fn flush(&mut self) -> io::Result<()> {
        match self {
            Self::Plain(f) => f.flush(),
            Self::Zstd {
                file,
                buffer,
                started,
            } => {
                if !buffer.is_empty() || !*started {
                    encode(file, buffer)?;
                    *started = true;
                    buffer.clear();
                }
                file.flush()
            }
        }
    }
}

// Stream selected columns from a saved TSV report.
pub(crate) fn read<T: serde::de::DeserializeOwned>(
    root: &Path,
    stem: &str,
    mut visit: impl FnMut(T) -> anyhow::Result<()>,
) -> anyhow::Result<bool> {
    use anyhow::Context;
    let Some(mut r) = reader(root, stem)? else {
        return Ok(false);
    };
    for row in r.deserialize() {
        visit(row.with_context(|| format!("read {stem}"))?)?;
    }
    Ok(true)
}

pub(crate) fn reader(
    root: &Path,
    stem: &str,
) -> anyhow::Result<Option<csv::Reader<Box<dyn std::io::Read>>>> {
    for suffix in ["tsv", "tsv.zst"] {
        let path = root.join(format!("{stem}.{suffix}"));
        if path.try_exists()? {
            return Ok(Some(open_table(&path)?));
        }
    }
    Ok(None)
}

pub(crate) fn open_table(path: &Path) -> anyhow::Result<csv::Reader<Box<dyn io::Read>>> {
    let file = File::open(path)?;
    let stream: Box<dyn io::Read> = if path.extension().is_some_and(|s| s == "zst") {
        Box::new(zstd::stream::read::Decoder::new(file)?)
    } else {
        Box::new(file)
    };
    Ok(csv::ReaderBuilder::new()
        .delimiter(b'\t')
        .from_reader(stream))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn frames_preserve_bytes_and_order_across_threads() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let out = Reports {
            path: dir.path(),
            compression: OutputCompression::Zstd,
        };
        let input: Vec<_> = (0..5 * FRAME + 137)
            .map(|i| ((i + i / FRAME) % 251) as u8)
            .collect();
        let mut previous = None;
        for threads in [1, 4] {
            let mut sink = out.stream("x.tsv")?;
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()?
                .install(|| -> io::Result<()> {
                    for part in input.chunks(30333) {
                        sink.write_all(part)?;
                    }
                    sink.flush()?;
                    sink.flush()?;
                    sink.write_all(b"end\n")?;
                    sink.flush()
                })?;
            let bytes = std::fs::read(dir.path().join("x.tsv.zst"))?;
            let decoded = zstd::stream::decode_all(bytes.as_slice())?;
            assert_eq!(&decoded[..input.len()], input.as_slice());
            assert_eq!(&decoded[input.len()..], b"end\n");
            if let Some(prev) = previous {
                assert_eq!(bytes, prev);
            }
            previous = Some(bytes);
        }
        let mut empty = out.stream("empty.tsv")?;
        empty.flush()?;
        assert!(
            zstd::stream::decode_all(File::open(dir.path().join("empty.tsv.zst"))?)?.is_empty()
        );
        Ok(())
    }
}
