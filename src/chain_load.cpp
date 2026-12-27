// Lets a model write answers in llama.cpp, one step at a time or in chains of steps that the GPU does
// without the CPU, and reports how long each answer took. Always takes the most likely token.
//
// Arguments: the model, a file with one prompt per line, each a list of token ids, the number of
// steps in a chain, and a small table for the chain if it shall use one. With 1 step, the CPU picks
// every token. Chains need the program to be compiled with -DCHAINS and our patch.
// Commands on stdin: "KIND NUMBER N", where KIND is
//   answer  writes N tokens after prompt NUMBER, even if the model wants to stop earlier
//   idle    nothing runs for N ms
// Whatever follows a slash in KIND is a label for the caller.
// The clock starts at the first token, so reading the prompt is not part of the measurement.
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iterator>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "ggml-backend.h"
#include "llama.h"

namespace {

constexpr int kContext = 2048, kBatch = 512, kWarmup = 48;  // tokens

int64_t now_ns() { return static_cast<int64_t>(clock_gettime_nsec_np(CLOCK_UPTIME_RAW)); }

[[noreturn]] void fail(const std::string &what) {
  std::fprintf(stderr, "%s\n", what.c_str());
  std::_Exit(1);  // without the destructors of ggml, which would complain
}

class Writer {
 public:
  Writer(const char *model, int steps, const char *table) : steps_(steps) {
    llama_log_set(
        [](ggml_log_level level, const char *text, void *) {
          if (level >= GGML_LOG_LEVEL_ERROR) std::fputs(text, stderr);
        },
        nullptr);
    llama_backend_init();
    llama_model_params model_params = llama_model_default_params();
    model_params.n_gpu_layers = 99;
    // The GPU has to find the embedding of the token that it picked itself.
    ggml_backend_dev_t gpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (gpu == nullptr) gpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU);
    if (gpu == nullptr) fail("no GPU");
    const llama_model_tensor_buft_override on_gpu[] = {
        {"token_embd\\.weight", ggml_backend_dev_buffer_type(gpu)}, {nullptr, nullptr}};
    if (steps > 1) model_params.tensor_buft_overrides = on_gpu;
    model_ = llama_model_load_from_file(model, model_params);
    if (model_ == nullptr) fail("cannot load the model");
    words_ = llama_vocab_n_tokens(llama_model_get_vocab(model_));

    llama_context_params params = llama_context_default_params();
    params.n_ctx = kContext;
    params.n_batch = params.n_ubatch = kBatch;
    context_ = llama_init_from_model(model_, params);
    if (context_ == nullptr) fail("cannot make a context");
    batch_ = llama_batch_ext_init(context_);
#ifdef CHAINS
    if (steps > 1) {
      chain_ = llama_chain_init(context_, steps, table);
      if (chain_ == nullptr) fail("cannot make a chain");
    }
#else
    if (steps > 1 || table != nullptr) fail("compiled without chains");
#endif
  }

  ~Writer() {
#ifdef CHAINS
    llama_chain_free(chain_);
#endif
    llama_batch_ext_free(batch_);
    llama_free(context_);
    llama_model_free(model_);
  }
  Writer(const Writer &) = delete;
  Writer &operator=(const Writer &) = delete;

  void answer(const std::vector<llama_token> &prompt, int count) {
    if (prompt.empty() || count < 1 || static_cast<int>(prompt.size()) + count + steps_ > kContext)
      fail("the answer does not fit");
    llama_memory_clear(llama_get_memory(context_), true);
    for (size_t from = 0; from < prompt.size(); from += kBatch) {
      const size_t to = std::min(prompt.size(), from + kBatch);
      decode(prompt.data() + from, static_cast<int>(to - from), static_cast<llama_pos>(from));
    }
    // One more than asked for: the first token belongs to the prompt.
    std::vector<llama_token> made = {best()};
    int chains = 0, missed = -all_missed();
    const int64_t begin = now_ns();
    while (static_cast<int>(made.size()) <= count) {
      const llama_pos position = static_cast<llama_pos>(prompt.size() + made.size()) - 1;
      if (steps_ == 1) {
        decode(&made.back(), 1, position);
        made.push_back(best());
        continue;
      }
#ifdef CHAINS
      std::vector<llama_token> found(static_cast<size_t>(steps_));
      const int right = llama_chain_decode(chain_, made.back(), position, found.data());
      if (right < 1) fail("a chain failed");
      made.insert(made.end(), found.begin(), found.begin() + right);
      chains++;
#endif
    }
    const int64_t end = now_ns();
    missed += all_missed();

    const size_t steps = made.size() - 1;
    std::printf("{\"t0_ns\": %lld, \"t1_ns\": %lld, \"warm\": true, \"bytes\": 0, \"sweeps\": %zu, "
                "\"sweep_ms\": %.4f, \"chains\": %d, \"missed\": %d, \"tokens\": [",
                begin, end, steps, static_cast<double>(end - begin) / 1e6 / static_cast<double>(steps),
                chains, missed);
    for (int i = 0; i <= count; i++) std::printf(i > 0 ? ", %d" : "%d", made[static_cast<size_t>(i)]);
    std::printf("]}");
  }

 private:
  // Tokens that the table has missed so far.
  int all_missed() const {
#ifdef CHAINS
    return chain_ != nullptr ? llama_chain_n_missed(chain_) : 0;
#else
    return 0;
#endif
  }

  // Only the last token gets logits.
  void decode(const llama_token *tokens, int count, llama_pos position) {
    llama_batch_ext_clear(batch_);
    for (int i = 0; i < count; i++) {
      const llama_pos at = position + i;
      const int row = llama_batch_ext_add_token(batch_, 0, tokens[i]);
      if (row < 0 || !llama_batch_ext_set_pos(batch_, row, &at) ||
          !llama_batch_ext_set_output_logits(batch_, row, i + 1 == count))
        fail("cannot fill the batch");
    }
    if (llama_process(context_, LLAMA_PROCESS_TYPE_DECODE, batch_) != 0) fail("a step failed");
  }

  llama_token best() {
    const float *logits = llama_get_logits_ith(context_, -1);
    return static_cast<llama_token>(std::max_element(logits, logits + words_) - logits);
  }

  int steps_, words_ = 0;
  llama_model *model_ = nullptr;
  llama_context *context_ = nullptr;
  llama_batch_ext *batch_ = nullptr;
#ifdef CHAINS
  llama_chain *chain_ = nullptr;
#endif
};

std::vector<std::vector<llama_token>> read_prompts(const char *path) {
  std::vector<std::vector<llama_token>> prompts;
  std::ifstream file(path);
  for (std::string line; std::getline(file, line);) {
    std::istringstream words(line);
    prompts.emplace_back(std::istream_iterator<llama_token>(words), std::istream_iterator<llama_token>());
  }
  if (prompts.empty()) fail("no prompts");
  return prompts;
}

}  // namespace

int main(int argc, char **argv) {
  if (argc < 4 || argc > 5) fail("usage: chain_load MODEL PROMPTS STEPS [TABLE]");
  const std::vector<std::vector<llama_token>> prompts = read_prompts(argv[2]);
  const int steps = std::atoi(argv[3]);
  if (steps < 1) fail("a chain needs at least one step");
  Writer writer(argv[1], steps, argc == 5 ? argv[4] : nullptr);
  std::printf("{\"program\": \"chain_load\", \"warmup\": ");
  writer.answer(prompts[0], kWarmup);  // the first use of a kernel includes building it
  std::printf("}\n");
  std::fflush(stdout);
  std::string kind;
  size_t number = 0;
  int count = 0;
  for (std::string line; std::getline(std::cin, line); std::fflush(stdout)) {
    std::istringstream words(line);
    if (!(words >> kind >> number >> count)) fail("unknown command: " + line);
    if (kind == "idle") {
      const int64_t begin = now_ns();
      usleep(static_cast<useconds_t>(count) * 1000);
      std::printf("{\"t0_ns\": %lld, \"t1_ns\": %lld, \"bytes\": 0}\n", begin, now_ns());
    } else if (kind.rfind("answer", 0) == 0 && number < prompts.size()) {
      writer.answer(prompts[number], count);
      std::printf("\n");
    } else {
      fail("unknown command: " + line);
    }
  }
}
