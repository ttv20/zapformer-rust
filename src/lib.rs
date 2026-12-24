//! The interface for other languages, which zap.h describes.
#![cfg_attr(target_feature = "fp16", feature(f16, stdarch_neon_f16))]

mod encoder;
mod engine;
mod search;
#[path = "../zipformer-rattle/src/coder.rs"]
#[allow(dead_code)]
mod coder;
#[path = "../zipformer-rattle/src/fbank.rs"]
mod fbank;
#[path = "../zipformer-rattle/src/kern.rs"]
#[allow(dead_code)]
mod kern;
#[path = "../zipformer-rattle/src/linear.rs"]
#[allow(dead_code)]
mod linear;
#[path = "../zipformer-rattle/src/model.rs"]
#[allow(dead_code)]
mod model;
#[path = "../zipformer-rattle/src/team.rs"]
#[allow(dead_code)]
mod team;
#[path = "../zipformer-rattle/src/unpack.rs"]
mod unpack;

use engine::{Engine, Stream};

pub struct Handle {
    stream: Stream,
    text: Vec<u8>,
}

/// Whether this file's INT8 product is exact on this computer. If not, zap.wasm is.
#[cfg(target_arch = "wasm32")]
#[unsafe(no_mangle)]
pub extern "C" fn zap_fits() -> bool {
    linear::fits()
}

/// Room for `size` bytes at a multiple of 4. `zap_free` takes it back, or `zap_load`.
#[unsafe(no_mangle)]
pub extern "C" fn zap_alloc(size: usize) -> *mut u8 {
    Box::into_raw(vec![0u32; size.div_ceil(4)].into_boxed_slice()).cast()
}

/// # Safety
/// `at` is from `zap_alloc(size)`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zap_free(at: *mut u8, size: usize) {
    drop(unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(at.cast::<u32>(), size.div_ceil(4))) });
}

fn handle(engine: Result<Engine, String>) -> *mut Engine {
    engine.map_or(std::ptr::null_mut(), |e| Box::into_raw(Box::new(e)))
}

/// # Safety
/// `at` is from `zap_alloc(size)`, and is the engine's from now on.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zap_load(at: *mut u8, size: usize, threads: usize) -> *mut Engine {
    unsafe fn free(at: *mut u8, size: usize) {
        unsafe { zap_free(at, size) }
    }
    handle(Engine::new(unsafe { model::Bytes::new(at, size, free) }, threads))
}

/// # Safety
/// `path` ends in 0, and nobody changes the file until the engine's end.
#[cfg(unix)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zap_open(path: *const std::ffi::c_char, threads: usize) -> *mut Engine {
    let path = unsafe { std::ffi::CStr::from_ptr(path) }.to_string_lossy();
    handle(model::Bytes::open(&path).and_then(|m| Engine::new(m, threads)))
}

/// # Safety
/// The paths end in 0.
#[cfg(unix)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zap_unpack(from: *const std::ffi::c_char, to: *const std::ffi::c_char) -> bool {
    let path = |p| unsafe { std::ffi::CStr::from_ptr(p) }.to_string_lossy();
    model::unpacked(&path(from), None, &path(to)).is_ok()
}

/// # Safety
/// `engine` is from `zap_load` or `zap_open`, and nothing uses it any more.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zap_unload(engine: *mut Engine) {
    drop(unsafe { Box::from_raw(engine) });
}

#[unsafe(no_mangle)]
pub extern "C" fn zap_stream(engine: &Engine, beam: usize, threads: usize, live: bool) -> *mut Handle {
    Box::into_raw(Box::new(Handle { stream: engine.stream(beam, threads, live), text: Vec::new() }))
}

/// # Safety
/// `samples` has `n` numbers, and `stream` is of this engine, with one call at a time, here and below.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zap_push(engine: &Engine, stream: &mut Handle, samples: *const f32, n: usize) {
    engine.push(&mut stream.stream, unsafe { std::slice::from_raw_parts(samples, n) });
}

#[unsafe(no_mangle)]
pub extern "C" fn zap_finish(engine: &Engine, stream: &mut Handle) {
    engine.finish(&mut stream.stream);
}

#[unsafe(no_mangle)]
pub extern "C" fn zap_text(engine: &Engine, stream: &mut Handle) -> *const u8 {
    stream.text = engine.text(&stream.stream).into_bytes();
    stream.text.push(0);
    stream.text.as_ptr()
}

#[unsafe(no_mangle)]
pub extern "C" fn zap_times(engine: &Engine, stream: &mut Handle) -> *const u8 {
    stream.text = engine.tokens(&stream.stream).iter().flat_map(|(token, at)| format!("{:.2}\t{}\n", at, token).into_bytes()).collect();
    stream.text.push(0);
    stream.text.as_ptr()
}

/// # Safety
/// `stream` is from `zap_stream`, and nothing uses it any more.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zap_end(stream: *mut Handle) {
    drop(unsafe { Box::from_raw(stream) });
}
