// Lets a model read random tokens, first a few at once and then one at a time, as if it had written
// them. That works for models whose weights mean nothing, too.
//
// Arguments: the model, how many of its layers go to the GPU (0: the CPU does everything), the
// number of tokens to read at once, the number to read one at a time, and a file for the logits
// after each step, or - for none. Then, if wanted, how the memory is used:
//   moved   afterwards some of the first tokens are forgotten, the others move up, and as many
//           tokens follow again; models that cannot do so stop before that
//   shared  two texts take turns, in one cache for both
//   split   two texts take turns, each in a cache of its own
// Prints how long the single tokens took, except for the first quarter of them, and nothing for
// models that do not work one token at a time.
#include <time.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "llama.h"

namespace {

constexpr uint32_t kContext = 256, kBatch = 64;  // tokens
constexpr llama_pos kForgotten = 6;

int64_t now_ns() { return static_cast<int64_t>(clock_gettime_nsec_np(CLOCK_UPTIME_RAW)); }

[[noreturn]] void leave(int code, const char *what) {
  if (what != nullptr) std::fprintf(stderr, "%s\n", what);
  std::fflush(stdout);
  std::_Exit(code);  // without the destructors of ggml, which would complain
}

}  // namespace

int main(int argc, char **argv) {
  if (argc != 6 && argc != 7) {
    leave(1, "usage: random_steps MODEL LAYERS PROMPT TOKENS FILE|- [moved|shared|split]");
  }
  const std::string how = argc == 7 ? argv[6] : "";
  if (!how.empty() && how != "moved" && how != "shared" && how != "split") leave(1, "how?");
  const int texts = how == "shared" || how == "split" ? 2 : 1;
  const int layers = std::atoi(argv[2]), prompt = std::atoi(argv[3]), steps = std::atoi(argv[4]);
  if (prompt < 1 || steps < 1 || static_cast<uint32_t>(prompt) > kBatch ||
      static_cast<uint32_t>(2 * prompt + 2 * steps) > 2 * kContext) {
    leave(1, "too many tokens");
  }
  llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr);
  llama_backend_init();
  llama_model_params model_params = llama_model_default_params();
  model_params.n_gpu_layers = layers;
  ggml_backend_dev_t none[] = {nullptr};
  if (layers == 0) model_params.devices = none;
  llama_model *model = llama_model_load_from_file(argv[1], model_params);
  if (model == nullptr) leave(1, "cannot load the model");
  llama_context_params params = llama_context_default_params();
  params.n_ctx = static_cast<uint32_t>(how.empty() ? 1 : 2) * kContext;
  params.n_seq_max = static_cast<uint32_t>(texts);
  params.kv_unified = how == "shared";
  params.n_batch = params.n_ubatch = kBatch;
  params.offload_kqv = params.op_offload = layers > 0;
  params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
  llama_context *context = llama_init_from_model(model, params);
  if (context == nullptr) leave(1, "cannot make a context");
  if (llama_get_memory(context) == nullptr) leave(0, nullptr);

  const int words = llama_vocab_n_tokens(llama_model_get_vocab(model));
  std::FILE *file = std::string(argv[5]) == "-" ? nullptr : std::fopen(argv[5], "wb");
  uint32_t state = 12345;
  const auto next = [&] {
    state = state * 1103515245u + 12345u;
    return static_cast<llama_token>((state >> 8) % static_cast<uint32_t>(words));
  };
  llama_batch_ext *batch = llama_batch_ext_init(context);
  llama_pos ends[2] = {0, 0};
  const auto read = [&](const std::vector<llama_token> &tokens, int text) {
    llama_pos &at = ends[text];
    llama_batch_ext_clear(batch);
    for (const llama_token &token : tokens) {
      const int row = llama_batch_ext_add_token(batch, text, token);
      if (row < 0 || !llama_batch_ext_set_pos(batch, row, &at)) leave(1, "cannot fill the batch");
      if (&token == &tokens.back() && !llama_batch_ext_set_output_logits(batch, row, true)) {
        leave(1, "cannot ask for logits");
      }
      at++;
    }
    if (llama_process(context, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) leave(1, "a step failed");
    const float *logits = llama_get_logits_ith(context, -1);  // waits for the GPU
    if (logits == nullptr) leave(1, "no logits");
    if (file != nullptr) std::fwrite(logits, sizeof(float), static_cast<size_t>(words), file);
  };

  std::vector<llama_token> first(static_cast<size_t>(prompt));
  for (int text = 0; text < texts; text++) {
    std::generate(first.begin(), first.end(), next);
    read(first, text);
  }
  int64_t start = now_ns();
  for (int i = 0; i < steps; i++) {
    if (i == steps / 4) start = now_ns();
    read({next()}, i % texts);
  }
  const double ms = static_cast<double>(now_ns() - start) / 1e6;
  bool moved = false;
  if (how == "moved") {
    llama_memory_t memory = llama_get_memory(context);
    moved = llama_memory_can_shift(memory) && llama_memory_seq_rm(memory, 0, 2, 2 + kForgotten);
    if (moved) {
      llama_memory_seq_add(memory, 0, 2 + kForgotten, -1, -kForgotten);
      ends[0] -= kForgotten;
      for (int i = 0; i < steps; i++) read({next()}, 0);
    }
  }
  if (file != nullptr) std::fclose(file);
  std::printf("{\"ms\": %.4f, \"made\": %d, \"moved\": %s}\n", ms, steps - steps / 4,
              moved ? "true" : "false");
  leave(0, nullptr);
}
