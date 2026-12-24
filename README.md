# zapformer-rust

A small, fast engine for the Zapformer models of [TinyASR](https://github.com/dkaraush/tinyasr): sound in, text out, whole recordings or live. It needs no library, and compiles for Linux, Android and browsers. The kernels, the threads and the file formats are those of [zipformer-rattle](https://github.com/ttv20/zipformer-rattle), which is a submodule here.

```sh
git clone --recursive https://github.com/ttv20/zapformer-rust && cd zapformer-rust
./build.sh                                     # programs for x86 and ARM, libzap.so for Android, and WebAssembly; or only `./build.sh x86`
python tools/convert.py he.tzf build/he.zap    # needs numpy
build/zap-x86-vnni build/he.zap [--live] [--beam 4] [--threads 1] [--times] SOUND.wav        # 16 kHz
```

- **C and Android:** `zap.h`. **Browser:** `web/zap.js`, in a worker. It imports `zipformer-rattle/web/zfr.js`, so keep both where they are.
- **Models:** `.tzf` files of versions 3 to 7 with one language, with weights in 4 or 8 bits or in floats. The engine computes in INT8 whatever the file had. Tested with TinyASR's Hebrew model and with an 8-bit one that was trained further, which also has an LSTM.
- **Live:** the state of a stream is what the model was trained with, so that each chunk costs the same however long the recording is. It makes more mistakes than reading the whole recording at its end: 16.58% of the words in place of 13.29%, on the dictations below.
- The text is the same with any number of threads, and however the sound is cut into pieces.

## Speed

Milliseconds for 21.0 seconds of sound on a Snapdragon 888, with a beam of 4:

| | Load | 1 thread | 2 | 4 | Memory |
|---|---|---|---|---|---|
| **This** | 12 | 448 | 310 | 227 | 105 MB, of which 31 aren't the file's |
| **This, live** | 12 | 578 | 514 | 453 | 92 MB, of which 17 aren't the file's |
| TinyASR | 190 | 950 | 795 | 667 | 153 MB, of which 100 aren't the file's |

On a Core Ultra 5 325 it takes 332 with one thread and AVX-VNNI, where TinyASR takes 1082, and as WebAssembly in node 724 with one thread and 475 with two.

Both get 13.29% of the words wrong in 68 Hebrew dictations (15 minutes), with an 8-bit model.

## A small file to download

```sh
./build.sh calibrate && python tools/compress.py build/he.zap he.zfp calibration/*.wav      # needs numpy, scipy and AVX-VNNI
```

It takes some 40 minutes of speech, without texts. [zipformer-rattle](https://github.com/ttv20/zipformer-rattle#model-files) has the same step and says how it works. The engine opens a `.zfp` as it loads, or once to a file with `zap-x86 --unpack he.zfp he.zap` (`zap_unpack` in C), and is as fast as before. Of an 8-bit model that was trained further from TinyASR's Hebrew one, this gives:

| | File | 396 recordings of FLEURS (an hour) | 68 dictations (15 minutes) |
|---|---|---|---|
| INT8 | 75.6 MB | 27.11 | 13.29 |
| **`--step 0.07`, the default** | **34.9 MB** | 27.20 | 14.21 |
| `--step 0.10` | 30.9 MB | 27.83 | 14.52 |

These are percents of the words.

Don't round such a model to TinyASR's 4 bits instead. The training moved the weights by about a tenth of a 4-bit step, so that rounding takes most of it back: dictations went from 13.29 to 19.21, near the 21.89 of the model from before the training.

## Tests

```sh
./build.sh test                                      # the parts against their definitions
gcc tests/abi.c -Lbuild -lzap-x86 -Wl,-rpath,$PWD/build -lpthread -o build/abi && build/abi build/he.zap SOUND.f32 [live]
node tests/web.mjs build/he.zap SOUND.f32 [THREADS] [live]
```

## Building

It takes Rust (1.100.1 here) with the targets `aarch64-unknown-linux-musl`, `aarch64-linux-android`, `wasm32-unknown-unknown` and `wasm32-wasip1-threads`, or fewer for fewer builds, and the Android NDK in `ANDROID_NDK`. The phone needs `dotprod` and `fp16`, which most have since 2018.

## License

GPL-3.0-or-later, like TinyASR, whose code was the reference for how the model runs. Its models have the same license. The submodule is under the MIT license.
