// The engine for a browser's worker, or node.
//
//   const engine = await Zap.load(await fetch('model.zfp'), wasm => fetch(wasm))
//   const stream = engine.stream(4, true); stream.push(samples); stream.text; stream.finish(); stream.end()
//
// Several threads need a page with crossOriginIsolated, and a worker, since a page's main thread may not wait.

import { start } from '../zipformer-rattle/web/zfr.js'

export class Zap {
  /** `model` is a Response, a Blob or an ArrayBuffer. `get` fetches one of the .wasm files by its name. */
  static load(model, get, threads) {
    return start('zap', get, threads, async ({ x, memory, threads, ready, place, close }) => {
      const file = await place(model)
      await ready
      const engine = x.zap_load(...file, threads)
      if (!engine) throw new Error('not a .zap model of this version, or a damaged one')
      // `close` ends the helpers. The rest goes when nothing holds the engine.
      return Object.assign(new Zap(), { x, memory, engine, threads, close })
    })
  }

  /** `beam` is how many texts the search keeps. `live` gives text while the sound arrives. */
  stream(beam = 4, live = false) { return new Stream(this, beam, live) }
}

class Stream {
  constructor(engine, beam, live) { Object.assign(this, engine, { at: engine.x.zap_stream(engine.engine, beam, engine.threads, live) }) }

  /** Takes samples at 16 kHz, in [-1, 1]. */
  push(samples) {
    const { x } = this, size = samples.length * 4, at = x.zap_alloc(size)
    new Float32Array(this.memory.buffer, at, samples.length).set(samples)
    x.zap_push(this.engine, this.at, at, samples.length)
    x.zap_free(at, size)
  }

  finish() { this.x.zap_finish(this.engine, this.at) }

  get text() { return this.read(this.x.zap_text(this.engine, this.at)) }

  /** Each token with the time, in seconds, at which it was said. */
  get tokens() { return this.read(this.x.zap_times(this.engine, this.at)).split('\n').slice(0, -1).map(line => line.split('\t')).map(([at, token]) => ({ at: +at, token })) }

  read(at) {
    const all = new Uint8Array(this.memory.buffer)
    return new TextDecoder().decode(all.slice(at, all.indexOf(0, at))) // a copy, as it takes no shared memory
  }

  end() { this.x.zap_end(this.at) }
}
