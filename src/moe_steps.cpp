// Runs single steps of a mixture-of-experts model in llama.cpp, with tokens that choose the same or
// different experts.
//
// Arguments: the model, and a file with one text per line, each a list of token ids. Every text is
// a history of HISTORY tokens, followed by the tokens to compute.
// Commands on stdin: "KIND TOKENS CASE MS", where KIND is
//   same      TOKENS sequences with the same history compute the same token: the same experts
//   different TOKENS sequences with different histories compute different tokens
//   next      one sequence computes the next TOKENS tokens at once, as a check of drafts does
// With "-parts" behind KIND, the GPU stops around the experts of every layer, so that their time can
// be told from the rest. The whole step then takes longer.
//   idle N 0 MS   nothing runs
// Case C uses text C, and for the other sequences the texts C + STRIDE, C + 2 * STRIDE, ...
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iterator>
#include <map>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "ggml-backend.h"
#include "ggml.h"
#include "llama.h"

extern "C" int gpu_spans_install(void);
extern "C" int64_t gpu_spans_take(int64_t *out, int64_t capacity);

namespace {

constexpr int kSequences = 8, kHistory = 28, kStride = 5;
constexpr llama_state_seq_flags kPartial = LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY;
constexpr int kWarmupMs = 40;  // the GPU clock settles within 20 ms on mains power

int64_t now_ns() { return static_cast<int64_t>(clock_gettime_nsec_np(CLOCK_UPTIME_RAW)); }

[[noreturn]] void fail(const std::string &what) {
  std::fprintf(stderr, "%s\n", what.c_str());
  std::_Exit(1);  // without the destructors of ggml, which would complain
}

struct Span {
  int64_t committed, start, end;
};

std::vector<Span> take_spans() {
  std::vector<Span> found(1 << 16);
  const int64_t count = gpu_spans_take(&found[0].committed, static_cast<int64_t>(found.size()));
  if (count > static_cast<int64_t>(found.size())) fail("too many command buffers");
  found.resize(static_cast<size_t>(count));
  std::sort(found.begin(), found.end(), [](Span a, Span b) { return a.start < b.start; });
  return found;
}

// Time in the window during which at least one command buffer ran.
int64_t busy(const std::vector<Span> &spans, int64_t from, int64_t to) {
  int64_t total = 0, reached = from;
  for (const Span &span : spans) {
    if (span.start >= to) break;  // they are sorted by their start
    const int64_t end = std::min(span.end, to);
    if (end <= reached) continue;
    total += end - std::max(span.start, reached);
    reached = end;
  }
  return total;
}

// What the scheduler asks before and after it computes a node.
struct Watch {
  enum { kOff, kList, kParts } mode = kOff;
  std::vector<bool> is_expert;     // by position in the graph; filled by kList
  int64_t shared[kSequences + 1] = {};  // experts that so many tokens chose, over all products
  size_t at = 0;                   // position of the node that the scheduler asks about
  struct Part {
    bool experts;
    int64_t end;
  };
  std::vector<Part> parts;
};

bool is_expert_product(const ggml_tensor *node) { return node->op == GGML_OP_MUL_MAT_ID; }

void count_experts(Watch &watch, const ggml_tensor *product) {
  const ggml_tensor *ids = product->src[2];
  std::map<int32_t, int> tokens_of;
  std::vector<int32_t> row(static_cast<size_t>(ids->ne[0]));
  for (int64_t token = 0; token < ids->ne[1]; token++) {
    ggml_backend_tensor_get(ids, row.data(), static_cast<size_t>(token) * ids->nb[1],
                            row.size() * sizeof(int32_t));
    for (const int32_t expert : row) tokens_of[expert]++;
  }
  for (const auto &[expert, tokens] : tokens_of) watch.shared[tokens]++;
}

// kList stops at every product of experts and looks at the ids. kParts stops before the first and
// behind the last product of every layer.
bool on_node(ggml_tensor *node, bool ask, void *user) {
  Watch &watch = *static_cast<Watch *>(user);
  if (watch.mode == Watch::kOff) return !ask;
  if (watch.mode == Watch::kList) {
    if (ask) {
      watch.is_expert.push_back(is_expert_product(node));
      return watch.is_expert.back();
    }
    count_experts(watch, node);
    return true;
  }
  if (!ask) {
    watch.parts.push_back({static_cast<bool>(watch.is_expert[watch.at - 1]), now_ns()});
    return true;
  }
  const size_t at = watch.at++;
  return at + 1 == watch.is_expert.size() || watch.is_expert[at] != watch.is_expert[at + 1];
}

// Within a layer, the nodes between the first and the last product belong to the experts, too.
void fill_layers(std::vector<bool> &is_expert, size_t products_per_layer) {
  size_t seen = 0;
  bool inside = false;
  for (size_t at = 0; at < is_expert.size(); at++) {
    if (is_expert[at]) inside = ++seen % products_per_layer != 0;
    else is_expert[at] = inside;
  }
}

class Steps {
 public:
  Steps(const char *path, std::vector<std::vector<llama_token>> texts) : texts_(std::move(texts)) {
    llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr);
    llama_backend_init();
    llama_model_params model_params = llama_model_default_params();
    model_params.n_gpu_layers = 99;
    model_ = llama_model_load_from_file(path, model_params);
    if (model_ == nullptr) fail("cannot load the model");
    llama_context_params params = llama_context_default_params();
    params.n_ctx = 2048;
    params.n_seq_max = kSequences;
    params.kv_unified = true;
    params.cb_eval = on_node;
    params.cb_eval_user_data = &watch_;
    context_ = llama_init_from_model(model_, params);
    if (context_ == nullptr) fail("cannot make a context");
    batch_ = llama_batch_ext_init(context_);
  }

  ~Steps() {
    llama_batch_ext_free(batch_);
    llama_free(context_);
    llama_model_free(model_);
  }
  Steps(const Steps &) = delete;
  Steps &operator=(const Steps &) = delete;

  void run(const std::string &command, int tokens, int text, double milliseconds) {
    const bool parts = command.size() > 6 && command.substr(command.size() - 6) == "-parts";
    const std::string kind = parts ? command.substr(0, command.size() - 6) : command;
    prepare(kind == "same", text);
    fill(kind, tokens, text);

    watch_ = {};
    watch_.mode = Watch::kList;
    step(kind, tokens);
    std::string shared;
    for (int i = 1; i <= tokens; i++)
      shared += (i > 1 ? ", " : "") + std::to_string(watch_.shared[i]);
    fill_layers(watch_.is_expert, 3);
    watch_.mode = parts ? Watch::kParts : Watch::kOff;

    usleep(10000);
    take_spans();
    const int64_t begin = now_ns();
    std::vector<std::pair<int64_t, int64_t>> steps;
    std::vector<std::vector<Watch::Part>> stops;
    while (static_cast<double>(now_ns() - begin) < (kWarmupMs + milliseconds) * 1e6) {
      watch_.at = 0;
      watch_.parts.clear();
      steps.push_back(step(kind, tokens));
      stops.push_back(watch_.parts);
    }
    const int64_t end = now_ns();
    usleep(10000);
    const std::vector<Span> spans = take_spans();
    std::vector<double> whole, gpu, experts;
    for (size_t i = 0; i < steps.size(); i++) {
      if (steps[i].first - begin < kWarmupMs * 1000000LL) continue;
      whole.push_back(static_cast<double>(steps[i].second - steps[i].first) / 1e6);
      gpu.push_back(static_cast<double>(busy(spans, steps[i].first, steps[i].second)) / 1e6);
      int64_t from = steps[i].first, sum = 0;
      for (const Watch::Part &part : stops[i]) {
        if (part.experts) sum += busy(spans, from, part.end);
        from = part.end;
      }
      experts.push_back(static_cast<double>(sum) / 1e6);
    }
    std::printf("{\"t0_ns\": %lld, \"t1_ns\": %lld, \"bytes\": 0, \"sweeps\": %zu, "
                "\"sweep_ms\": %.4f, \"gpu_ms\": %.4f, \"experts_ms\": %.4f, \"shared\": [%s]}\n",
                begin, end, steps.size(), median(whole), median(gpu),
                median(experts), shared.c_str());
  }

 private:
  static double median(std::vector<double> values) {
    if (values.empty()) fail("no settled step");
    std::sort(values.begin(), values.end());
    const size_t half = values.size() / 2;
    return values.size() % 2 ? values[half] : (values[half - 1] + values[half]) / 2;
  }

  const std::vector<llama_token> &text_of(int text, int sequence) const {
    return texts_[static_cast<size_t>(text + sequence * kStride) % texts_.size()];
  }

  void add(llama_token token, llama_pos position, int sequence) {
    const int at = llama_batch_ext_add_token(batch_, sequence, token);
    if (at < 0 || !llama_batch_ext_set_pos(batch_, at, &position) ||
        !llama_batch_ext_set_output_logits(batch_, at, true))
      fail("cannot fill the batch");
  }

  void decode() {
    if (llama_process(context_, LLAMA_PROCESS_TYPE_DECODE, batch_) != 0) fail("a step failed");
    llama_synchronize(context_);
  }

  // Every sequence holds a history of the same length; all of them fill the same number of cells.
  void prepare(bool same, int text) {
    if (prepared_ == std::make_pair(same, text)) return;
    watch_ = {};
    llama_memory_clear(llama_get_memory(context_), true);
    llama_batch_ext_clear(batch_);
    for (int sequence = 0; sequence < kSequences; sequence++)
      for (int i = 0; i < kHistory; i++)
        add(text_of(text, same ? 0 : sequence)[static_cast<size_t>(i)], i, sequence);
    decode();
    for (int sequence = 0; sequence < kSequences; sequence++) {
      std::vector<uint8_t> &state = states_[sequence];
      state.resize(llama_state_seq_get_size_ext(context_, sequence, kPartial));
      if (llama_state_seq_get_data_ext(context_, state.data(), state.size(), sequence, kPartial) !=
          state.size())
        fail("cannot save a state");
    }
    prepared_ = {same, text};
  }

  void fill(const std::string &kind, int tokens, int text) {
    if (tokens < 1 || tokens > kSequences) fail("too many tokens");
    llama_batch_ext_clear(batch_);
    for (int i = 0; i < tokens; i++) {
      if (kind == "next") add(text_of(text, 0)[static_cast<size_t>(kHistory + i)], kHistory + i, 0);
      else if (kind == "same") add(text_of(text, 0)[kHistory], kHistory, i);
      else if (kind == "different") add(text_of(text, i)[kHistory], kHistory, i);
      else fail("unknown command: " + kind);
    }
  }

  // Computes the batch and forgets it again. Returns when the computation began and ended.
  std::pair<int64_t, int64_t> step(const std::string &kind, int tokens) {
    const int64_t begin = now_ns();
    decode();
    const int64_t end = now_ns();
    for (int sequence = 0; sequence < (kind == "next" ? 1 : tokens); sequence++) {
      const std::vector<uint8_t> &state = states_[sequence];
      if (llama_state_seq_set_data_ext(context_, state.data(), state.size(), sequence, kPartial) !=
              state.size() ||
          !llama_memory_seq_rm(llama_get_memory(context_), sequence, kHistory, -1))
        fail("cannot take a step back");
    }
    return {begin, end};
  }

  std::vector<std::vector<llama_token>> texts_;
  llama_model *model_ = nullptr;
  llama_context *context_ = nullptr;
  llama_batch_ext *batch_ = nullptr;
  std::vector<uint8_t> states_[kSequences];  // recurrent states behind the histories
  Watch watch_;
  std::pair<bool, int> prepared_ = {false, -1};
};

std::vector<std::vector<llama_token>> read_texts(const char *path) {
  std::vector<std::vector<llama_token>> texts;
  std::ifstream file(path);
  for (std::string line; std::getline(file, line);) {
    std::istringstream words(line);
    texts.emplace_back(std::istream_iterator<llama_token>(words), std::istream_iterator<llama_token>());
    if (texts.back().size() < kHistory + kSequences) fail("a text is too short");
  }
  if (texts.size() < kSequences) fail("too few texts");
  return texts;
}

}  // namespace

int main(int argc, char **argv) {
  if (argc != 3) fail("usage: moe_steps MODEL TEXTS");
  if (gpu_spans_install() != 0) fail("cannot watch the command buffers of this process");
  Steps steps(argv[1], read_texts(argv[2]));
  std::printf("{\"program\": \"moe_steps\"}\n");
  std::fflush(stdout);
  std::string kind;
  int tokens = 0, text = 0;
  double milliseconds = 0;
  for (std::string line; std::getline(std::cin, line); std::fflush(stdout)) {
    std::istringstream words(line);
    if (line.rfind("idle", 0) == 0) {
      words >> kind >> tokens >> milliseconds;
      const int64_t begin = now_ns();
      usleep(static_cast<useconds_t>(milliseconds * 1e3));
      std::printf("{\"t0_ns\": %lld, \"t1_ns\": %lld, \"bytes\": 0}\n", begin, now_ns());
    } else {
      if (!(words >> kind >> tokens >> text >> milliseconds)) fail("unknown command: " + line);
      steps.run(kind, tokens, text, milliseconds);
    }
  }
}
