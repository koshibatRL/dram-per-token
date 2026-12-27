// Compares what two builds of llama.cpp, or two ways to run one, make of the same texts. The first
// writes the logits after every token into a file, the others compare theirs with the file.
//
// Arguments: the model, a file with one text per line, each a list of token ids, how to read them
// (step: one token at a time, batch: a whole text at once), what to do (write or compare), and the
// file for the logits. Prints one line for each text, with a number for each of its tokens:
//   surprise  -log of the probability of the token that follows, in this build; 0 after the last
//   kl        how far its probabilities are from those in the file: the sum of p*log(p/q), in nats
//   other     1 if another token is the most likely one
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <sstream>
#include <string>
#include <vector>

#include "llama.h"

namespace {

constexpr int kContext = 1024, kBatch = 512;  // tokens

[[noreturn]] void fail(const std::string &what) {
  std::fprintf(stderr, "%s\n", what.c_str());
  std::_Exit(1);  // without the destructors of ggml, which would complain
}

// The logarithms of the probabilities.
std::vector<double> logs(const float *logits, size_t words) {
  const double top = *std::max_element(logits, logits + words);
  double sum = 0;
  for (size_t i = 0; i < words; i++) sum += std::exp(logits[i] - top);
  std::vector<double> found(words);
  for (size_t i = 0; i < words; i++) found[i] = logits[i] - top - std::log(sum);
  return found;
}

size_t best(const std::vector<double> &p) {
  return static_cast<size_t>(std::max_element(p.begin(), p.end()) - p.begin());
}

void print(const char *name, const std::vector<double> &numbers, const char *end) {
  std::printf("\"%s\": [", name);
  for (size_t i = 0; i < numbers.size(); i++) std::printf(i > 0 ? ", %.4g" : "%.4g", numbers[i]);
  std::printf("]%s", end);
}

}  // namespace

int main(int argc, char **argv) {
  if (argc != 6) fail("usage: logits MODEL TEXTS step|batch write|compare FILE");
  const bool whole = std::string(argv[3]) == "batch", writes = std::string(argv[4]) == "write";
  llama_log_set(
      [](ggml_log_level level, const char *text, void *) {
        if (level >= GGML_LOG_LEVEL_ERROR) std::fputs(text, stderr);
      },
      nullptr);
  llama_backend_init();
  llama_model_params model_params = llama_model_default_params();
  model_params.n_gpu_layers = 99;
  llama_model *model = llama_model_load_from_file(argv[1], model_params);
  if (model == nullptr) fail("cannot load the model");
  const size_t words = static_cast<size_t>(llama_vocab_n_tokens(llama_model_get_vocab(model)));
  llama_context_params params = llama_context_default_params();
  params.n_ctx = kContext;
  params.n_batch = params.n_ubatch = kBatch;
  llama_context *context = llama_init_from_model(model, params);
  if (context == nullptr) fail("cannot make a context");
  llama_batch_ext *batch = llama_batch_ext_init(context);
  std::FILE *file = std::fopen(argv[5], writes ? "wb" : "rb");
  if (file == nullptr) fail("cannot open the file");

  std::ifstream texts(argv[2]);
  std::vector<float> theirs(words);
  for (std::string line; std::getline(texts, line);) {
    std::istringstream ids(line);
    const std::vector<llama_token> text((std::istream_iterator<llama_token>(ids)),
                                        std::istream_iterator<llama_token>());
    if (text.empty() || text.size() > kBatch) fail("a text is empty or too long");
    llama_memory_clear(llama_get_memory(context), true);
    std::vector<double> surprise, kl, other;
    for (size_t from = 0; from < text.size();) {
      const size_t to = whole ? text.size() : from + 1;
      llama_batch_ext_clear(batch);
      for (size_t i = from; i < to; i++) {
        const llama_pos at = static_cast<llama_pos>(i);
        const int row = llama_batch_ext_add_token(batch, 0, text[i]);
        if (row < 0 || !llama_batch_ext_set_pos(batch, row, &at) ||
            !llama_batch_ext_set_output_logits(batch, row, true))
          fail("cannot fill the batch");
      }
      if (llama_process(context, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) fail("a step failed");
      for (size_t i = from; i < to; i++) {
        const float *ours = llama_get_logits_ith(context, static_cast<int32_t>(i - from));
        const std::vector<double> q = logs(ours, words);
        surprise.push_back(i + 1 < text.size() ? -q[static_cast<size_t>(text[i + 1])] : 0.0);
        if (writes) {
          if (std::fwrite(ours, sizeof(float), words, file) != words) fail("cannot write");
          continue;
        }
        if (std::fread(theirs.data(), sizeof(float), words, file) != words) fail("cannot read");
        const std::vector<double> p = logs(theirs.data(), words);
        double sum = 0;
        for (size_t w = 0; w < words; w++) sum += std::exp(p[w]) * (p[w] - q[w]);
        kl.push_back(sum);
        other.push_back(best(p) != best(q) ? 1 : 0);
      }
      from = to;
    }
    std::printf("{");
    print("surprise", surprise, writes ? "}\n" : ", ");
    if (writes) continue;
    print("kl", kl, ", ");
    print("other", other, "}\n");
  }
  if (std::fclose(file) != 0) fail("cannot close the file");
  std::fflush(stdout);
  std::_Exit(0);
}
