// node web.mjs MODEL SOUND.f32 [THREADS] [live]: the text of a sound, with the .wasm files in build/, and how long it took
import { readFile } from 'node:fs/promises'
import '../zipformer-rattle/tools/worker.mjs'
import { Zap } from '../web/zap.js'
const [model, sound, threads, live] = process.argv.slice(2), bytes = async path => new Uint8Array(await readFile(path)).buffer
const engine = await Zap.load(await bytes(model), name => readFile(new URL('../build/' + name, import.meta.url)), +(threads ?? 1))
const samples = new Float32Array(await bytes(sound))
let text, best = Infinity
for (let i = 0; i < 4; i++) {
  const stream = engine.stream(4, !!live), from = performance.now()
  for (let at = 0; at < samples.length; at += 1600) stream.push(samples.subarray(at, at + 1600))
  stream.finish()
  text = stream.text
  best = Math.min(best, performance.now() - from)
  stream.end()
}
engine.close()
console.log(text)
console.error(`${(samples.length / 16000).toFixed(1)} s in ${best.toFixed(0)} ms`)
