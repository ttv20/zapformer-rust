// abi MODEL SOUND.f32 LIVE: two threads share one engine from zap_open and must give the text of a third from zap_load, however
// the sound is cut. A damaged model mustn't load.
#include "../zap.h"
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static bool live;
static float *sound;
static size_t count;
typedef struct { zap_engine *engine; size_t part, threads; char *text; } job;

static uint8_t *slurp(const char *path, size_t *size) {
    FILE *f = fopen(path, "rb");
    if (!f) exit(2);
    fseek(f, 0, SEEK_END); *size = ftell(f); rewind(f);
    uint8_t *at = zap_alloc(*size);
    if (fread(at, 1, *size, f) != *size) exit(2);
    fclose(f);
    return at;
}

static void *run(void *at) {
    job *j = at;
    zap_text_stream *s = zap_stream(j->engine, 4, j->threads, live);
    for (size_t i = 0; i < count; i += j->part) zap_push(j->engine, s, sound + i, j->part < count - i ? j->part : count - i);
    zap_finish(j->engine, s);
    j->text = strdup(zap_text(j->engine, s));
    if (!strchr(zap_times(j->engine, s), '\t')) exit(3);
    zap_end(s);
    return NULL;
}

int main(int argc, char **argv) {
    size_t size, bytes;
    live = argc > 3;
    sound = (float *)slurp(argv[2], &bytes);
    count = bytes / 4;
    uint8_t *model = slurp(argv[1], &size);
    zap_engine *open = zap_open(argv[1], 2), *load = zap_load(model, size, 2);
    if (!open || !load) return 4;
    job jobs[3] = {{open, 1600, 1}, {open, count, 2}, {load, 777, 1}};
    pthread_t threads[2];
    for (int i = 0; i < 2; i++) pthread_create(&threads[i], NULL, run, &jobs[i]);
    for (int i = 0; i < 2; i++) pthread_join(threads[i], NULL);
    run(&jobs[2]);
    puts(jobs[0].text);
    zap_unload(open); zap_unload(load);
    if (strcmp(jobs[0].text, jobs[1].text) || strcmp(jobs[0].text, jobs[2].text)) return puts(jobs[1].text), puts(jobs[2].text), 5;
    for (int i = 0; i < 6; i++) { // a changed byte, or a file cut short. Of a .zap file only the table is checked
        uint8_t *file = slurp(argv[1], &size);
        if (i < 5) file[(memcmp(file, "ZFP1", 4) ? 4000 : size / 5) * i + 13] ^= 64;
        zap_engine *bad = zap_load(file, i < 5 ? size : size / 8 * 4, 1);
        if (bad) return printf("damage %d wasn't seen\n", i), 6;
    }
    puts("ok");
    return 0;
}
