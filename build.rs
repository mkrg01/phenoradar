//! Release archives supply an explicit label. For a Git checkout, record
//! the exact commit even when the crate version is still a placeholder.
use std::{path::Path, process::Command};

fn git(args: &[&str]) -> Option<String> {
    let out = Command::new("git").args(args).output().ok()?;
    out.status
        .success()
        .then(|| String::from_utf8_lossy(&out.stdout).trim().to_owned())
}
fn main() {
    println!("cargo:rerun-if-env-changed=PHENORADAR_BUILD_REVISION");
    if std::env::var_os("PHENORADAR_BUILD_REVISION").is_some() || !Path::new(".git").exists() {
        return;
    }
    let Some(rev) = git(&["rev-parse", "--verify", "HEAD"]) else {
        return;
    };
    for name in ["HEAD", "packed-refs", "index"]
        .into_iter()
        .map(str::to_owned)
        .chain(git(&["symbolic-ref", "-q", "HEAD"]))
    {
        if let Some(path) = git(&["rev-parse", "--git-path", &name])
            && Path::new(&path).exists()
        {
            println!("cargo:rerun-if-changed={path}");
        }
    }
    for path in ["Cargo.toml", "Cargo.lock", "src", "build.rs"] {
        println!("cargo:rerun-if-changed={path}");
    }
    let dirty = git(&[
        "status",
        "--porcelain",
        "--",
        "Cargo.toml",
        "Cargo.lock",
        "src",
        "build.rs",
    ])
    .is_some_and(|s| !s.is_empty());
    println!(
        "cargo:rustc-env=PHENORADAR_BUILD_REVISION={}{}",
        rev,
        if dirty { "-dirty" } else { "" }
    );
}
