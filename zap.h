/* Speech to text with TinyASR's Zapformer models: sound in, text out. */
#pragma once
#include <stdbool.h>
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct zap_engine zap_engine;  /* the model; any number of streams may use it at once */
typedef struct zap_text_stream zap_text_stream;  /* one recording, with one call at a time */

/* From a .zap file, or a small .zfp one, which `threads` help to unpack. NULL if it is neither, or damaged, though of a
   .zap file only the table is checked, as reading it all would take longer than loading it. Its pages stay the system's: they
   count as its cache, not as memory of the app. Nobody may change the file meanwhile. */
zap_engine *zap_open(const char *path, size_t threads);
/* Writes the .zap file of a small one, for zap_open to load in no time. Says whether it could. */
bool zap_unpack(const char *from, const char *to);
void zap_unload(zap_engine *);

/* `beam` is how many texts the search keeps: 4 is good, and 1 is somewhat faster. `live` gives text while the sound
   arrives. Without it the whole recording is read at its end, which makes fewer mistakes. */
zap_text_stream *zap_stream(const zap_engine *, size_t beam, size_t threads, bool live);
void zap_push(const zap_engine *, zap_text_stream *, const float *samples, size_t n);  /* 16 kHz, in [-1, 1] */
void zap_finish(const zap_engine *, zap_text_stream *);
void zap_end(zap_text_stream *);

/* UTF-8, until the stream's next call of one of these. zap_times gives a line for each token: seconds, tab, token. */
const char *zap_text(const zap_engine *, zap_text_stream *);
const char *zap_times(const zap_engine *, zap_text_stream *);

/* For WebAssembly, whose caller has no files: a model in memory of zap_alloc, which is the engine's from then on. */
void *zap_alloc(size_t size);
void zap_free(void *, size_t size);
zap_engine *zap_load(void *file, size_t size, size_t threads);
#ifdef __cplusplus
}
#endif
