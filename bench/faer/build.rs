//! Bakes the versions this library is built with into `PBFAER_BUILD_INFO`, so a measurement can
//! record what it timed: the faer version resolved in Cargo.lock and the rustc that compiled it.
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=Cargo.lock");
    let lock = std::fs::read_to_string("Cargo.lock").expect("Cargo.lock is committed next to Cargo.toml");
    let mut lines = lock.lines();
    let faer = loop {
        let l = lines.next().expect("Cargo.lock has no faer package");
        if l == "name = \"faer\"" {
            let v = lines.next().expect("version line follows the name line");
            break v.trim_start_matches("version = ").trim_matches('"').to_string();
        }
    };
    let rustc = std::env::var("RUSTC").expect("cargo sets RUSTC for build scripts");
    let out = Command::new(rustc).arg("--version").output().expect("rustc --version runs");
    let ver = String::from_utf8(out.stdout).expect("rustc --version prints UTF-8");
    let rustc_ver = ver.split_whitespace().nth(1).expect("`rustc <version> (...)`");
    println!("cargo:rustc-env=PBFAER_BUILD_INFO=faer-{faer}/rustc-{rustc_ver}");
}
