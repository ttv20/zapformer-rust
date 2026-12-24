#!/bin/bash
# build.sh [x86|wasm|arm|android|test|calibrate]...: builds into build/, the first four by default.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build
# What .toolchain/ has comes before the system's: zipformer-rattle/README.md says what may be there.
T=$PWD/.toolchain
NDK=${ANDROID_NDK:-$T/ndk}
[ ! -d "$T/cargo" ] || export RUSTUP_HOME=$T/rustup CARGO_HOME=$T/cargo PATH=$T/cargo/bin:$PATH

rust() { # OUT TARGET FEATURES ROOT [FLAG]...
    local out=$1 target=$2 features=$3 root=$4
    shift 4
    # The portable vectors of std are still unstable in rustc.
    RUSTC_BOOTSTRAP=1 rustc -Zcrate-attr='feature(portable_simd)' \
        --edition 2024 --target "$target" -C target-feature="$features" -C opt-level=3 -C codegen-units=1 -C panic=abort -C strip=symbols \
        "$@" -o "build/$out" "$root"
}

one() {
    local kind pids=()
    case $1 in
    x86) rust zap-x86 x86_64-unknown-linux-gnu +avx2,+fma,+bmi2 src/main.rs
         rust zap-x86-vnni x86_64-unknown-linux-gnu +avx2,+fma,+bmi2,+avxvnni src/main.rs
         rust libzap-x86.so x86_64-unknown-linux-gnu +avx2,+fma,+bmi2 src/lib.rs --crate-type cdylib ;;
    wasm) for kind in "" -relaxed; do
              rust zap$kind.wasm wasm32-unknown-unknown +simd128${kind:+,+relaxed-simd} src/lib.rs --crate-type cdylib & pids+=($!)
              # With threads. The target is WASI's only for its std, and zipformer-rattle/web/zfr.js gives what that imports.
              rust zap$kind-threads.wasm wasm32-wasip1-threads +simd128${kind:+,+relaxed-simd},+atomics,+bulk-memory src/lib.rs --crate-type cdylib \
                  -C link-arg=--max-memory=4294967296 -A warnings & pids+=($!)
          done
          for kind in "${pids[@]}"; do wait "$kind"; done ;;
    arm) rust zap-arm aarch64-unknown-linux-musl +neon,+dotprod,+fp16 src/main.rs -C linker=rust-lld ;;
    android) rust libzap.so aarch64-linux-android +neon,+dotprod,+fp16 src/lib.rs --crate-type cdylib \
          -C linker="$NDK/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android29-clang" -C link-arg=-Wl,-z,max-page-size=16384 ;;
    test) rust zap-test x86_64-unknown-linux-gnu +avx2,+fma,+bmi2 src/main.rs --test -C panic=unwind -A warnings
         build/zap-test ;;
    calibrate) rust zap-calibrate x86_64-unknown-linux-gnu +avx2,+fma,+bmi2,+avxvnni src/main.rs --cfg 'feature="calibrate"' ;;
    *) echo "unknown target $1" >&2; exit 1 ;;
    esac
}

[ $# -gt 0 ] || set -- x86 wasm arm android
jobs=()
for t in "$@"; do one "$t" & jobs+=($!); done
for j in "${jobs[@]}"; do wait "$j"; done
