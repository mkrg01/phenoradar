//! Keep progress independent of the scientific outputs and restart state.
use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
    sync::Mutex,
    time::Instant,
};

pub(crate) fn control(stage: &Path) -> Option<PathBuf> {
    let dir = stage.parent()?.join(".phenoradar");
    (matches!(stage.file_name()?.to_str()?, "cv" | "model")
        && dir.symlink_metadata().ok()?.is_dir()
        && dir.join("lock").is_file())
    .then_some(dir)
}

pub(super) fn cleanup(root: &Path) {
    let dir = root.join(".phenoradar");
    let _ = fs::remove_file(dir.join("progress"));
    for name in ["cv-scores", "model-scores"] {
        let path = dir.join(name);
        if path.symlink_metadata().is_ok_and(|m| m.is_dir())
            && let Ok(entries) = fs::read_dir(&path)
        {
            for entry in entries.flatten() {
                if entry
                    .file_name()
                    .to_str()
                    .is_some_and(|s| s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit()))
                {
                    let _ = fs::remove_file(entry.path());
                }
            }
            let _ = fs::remove_dir(path);
        }
    }
}

pub(super) fn read(root: &Path, step: &str) -> Option<String> {
    let msg = fs::read_to_string(root.join(".phenoradar/progress")).ok()?;
    let (scope, text) = msg.split_once('\t')?;
    (scope == step).then(|| text.trim().into())
}

pub(crate) struct Progress {
    output: Option<(PathBuf, String)>,
    label: String,
    total: usize,
    state: Mutex<(usize, Instant)>,
}

impl Progress {
    pub fn new(stage: &Path, label: impl Into<String>, total: usize) -> Self {
        let output = control(stage).map(|dir| {
            (
                dir,
                stage.file_name().unwrap().to_string_lossy().into_owned(),
            )
        });
        let tracker = Self {
            output,
            label: label.into(),
            total,
            state: Mutex::new((0, Instant::now())),
        };
        if total > 0 {
            tracker.show(0);
        }
        tracker
    }

    pub fn advance(&self) {
        let mut state = self.state.lock().unwrap();
        state.0 += 1;
        if state.0 == self.total
            || state.0.is_multiple_of(self.total.div_ceil(20))
            || state.1.elapsed().as_secs() >= 30
        {
            state.1 = Instant::now();
            self.show(state.0);
        }
    }

    fn show(&self, done: usize) {
        let Some((dir, step)) = &self.output else {
            return;
        };
        let text = format!("{}  {done}/{}", self.label, self.total);
        eprintln!("[phenoradar] {step}  {text}");
        if let Ok(mut f) = tempfile::NamedTempFile::new_in(dir)
            && writeln!(f, "{step}\t{text}").is_ok()
        {
            let _ = f.persist(dir.join("progress"));
        }
    }
}
