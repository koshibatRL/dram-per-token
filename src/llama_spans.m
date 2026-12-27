// Reports when an unmodified llama.cpp program computes something, and when the GPU runs it.
//
// Load it with DYLD_INSERT_LIBRARIES and give it an open file descriptor in LLAMA_SPANS_FD. It
// writes one record of six int64 for every call of llama_process and for every Metal command
// buffer. It changes nothing about the work except for one more completion handler per buffer.
#import "commits.h"
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <time.h>
#include <unistd.h>

enum { kCall = 1, kBuffer = 2 };

typedef struct {
  int64_t kind;    // kCall or kBuffer
  int64_t number;  // of the call; a buffer has that of the call that sent it, or 0
  // kCall: context, entries in the batch (negative if they are rows of another context), begin, end
  // kBuffer: 0, committed, start, end
  int64_t values[4];
} Record;
_Static_assert(sizeof(Record) == 48, "read by llama_load.py");

static int out = -1;
static int64_t calls;
static _Atomic int64_t current;  // the call that is running, or 0

static int64_t now_ns(void) { return (int64_t)clock_gettime_nsec_np(CLOCK_UPTIME_RAW); }

// Records are shorter than PIPE_BUF, so they arrive whole even from several threads.
static void send(Record record) {
  if (write(out, &record, sizeof record) != (ssize_t)sizeof record) abort();
}

static void before_commit(id<MTLCommandBuffer> buffer) {
  const int64_t committed = now_ns(), number = atomic_load(&current);
  [buffer addCompletedHandler:^(id<MTLCommandBuffer> done) {
    send((Record){kBuffer, number, {0, committed, (int64_t)(done.GPUStartTime * 1e9),
                                    (int64_t)(done.GPUEndTime * 1e9)}});
  }];
}

__attribute__((constructor)) static void start(void) {
  const char *descriptor = getenv("LLAMA_SPANS_FD");
  if (descriptor == NULL) return;
  out = atoi(descriptor);
  if (watch_commits() != 0) abort();
}

// The parts of llama.h (v1.2.0) that are needed here.
struct llama_context;
struct llama_batch_ext;
extern int32_t llama_process(struct llama_context *, int type, struct llama_batch_ext *);
extern int32_t llama_batch_ext_add_token(struct llama_batch_ext *, int32_t seq, int32_t token);
extern int32_t llama_batch_ext_add_embd_row(struct llama_batch_ext *, int32_t seq, int32_t row);

// The server fills a batch and hands it over before it fills the next one.
static int64_t entries;

static int32_t add_token(struct llama_batch_ext *batch, int32_t seq, int32_t token) {
  const int32_t at = llama_batch_ext_add_token(batch, seq, token);
  entries = at + 1;
  return at;
}

static int32_t add_row(struct llama_batch_ext *batch, int32_t seq, int32_t row) {
  const int32_t at = llama_batch_ext_add_embd_row(batch, seq, row);
  entries = -(at + 1);
  return at;
}

static int32_t process(struct llama_context *context, int type, struct llama_batch_ext *batch) {
  if (out < 0) return llama_process(context, type, batch);
  Record record = {kCall, ++calls, {(int64_t)context, entries, now_ns(), 0}};
  atomic_store(&current, record.number);
  const int32_t status = llama_process(context, type, batch);
  atomic_store(&current, 0);
  record.values[3] = now_ns();
  send(record);
  return status;
}

#define INTERPOSE(ours, theirs)                                                            \
  __attribute__((used, section("__DATA,__interpose"))) static const void *const pair_##ours[] = { \
      (const void *)ours, (const void *)theirs}
INTERPOSE(process, llama_process);
INTERPOSE(add_token, llama_batch_ext_add_token);
INTERPOSE(add_row, llama_batch_ext_add_embd_row);
