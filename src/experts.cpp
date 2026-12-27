// Runs only the products of a mixture-of-experts model with its experts, on the GPU through ggml.
//
// Arguments: the model file, and how many of its layers to load; all if missing. Its real experts
// are used, layer after layer, as llama.cpp does. With a number of layers, a step goes through
// them several times, and the experts are loaded a second time in another order.
// Commands on stdin: "KIND TOKENS 0 MS", where KIND is
//   same      every token uses the same experts
//   different every token uses other experts, as long as there are enough
//   once      as "same", but each expert is multiplied once with all tokens, by the products that
//             llama.cpp uses for ordinary matrices
//   near      as "different", but the chosen experts lie next to each other
//   packed    as "different", but the three matrices of an expert lie next to each other
//   TYPE      as "different", but with all matrices in this type of ggml, such as q4_0
//   cached    as many products as "different", with matrices of the same types, but only one expert
//             of each type, so that nearly nothing has to come from DRAM
//   idle N 0 MS   nothing runs
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"

extern "C" int gpu_spans_install(void);
extern "C" int64_t gpu_spans_take(int64_t *out, int64_t capacity);

namespace {

constexpr int kWarmupMs = 40;  // the GPU clock settles within 20 ms on mains power
constexpr size_t kLayers = 16;  // in a step, with a number of layers
constexpr size_t kAlignment = 16384;  // a page

int64_t now_ns() { return static_cast<int64_t>(clock_gettime_nsec_np(CLOCK_UPTIME_RAW)); }

[[noreturn]] void fail(const std::string &what) {
  std::fprintf(stderr, "%s\n", what.c_str());
  std::_Exit(1);  // without the destructors of ggml, which would complain
}

struct Layer {
  ggml_tensor *matrices[3];  // gate, up, down; all experts of the layer in each
};

class Experts {
 public:
  Experts(const char *path, int most_layers) : file_(path, std::ios::binary) {
    ggml_log_set([](ggml_log_level, const char *, void *) {}, nullptr);
    ggml_backend_load_all();
    backend_ = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);
    if (backend_ == nullptr) fail("no GPU");
    ggml_context *infos = nullptr;
    gguf_context *header = gguf_init_from_file(path, {/*no_alloc=*/true, &infos});
    if (header == nullptr) fail("cannot read the model");
    ggml_context *context = ggml_init({ggml_tensor_overhead() * 1024, nullptr, true});
    size_t bytes = 0;
    for (int block = 0; block < 1000; block++) {
      const std::string name = "blk." + std::to_string(block) + ".ffn_";
      if (ggml_get_tensor(infos, (name + "gate_exps.weight").c_str()) == nullptr) continue;
      if (most_layers > 0 && static_cast<int>(as_in_file_.size()) == most_layers) break;
      Layer layer = {}, packed = {};
      const char *names[] = {"gate", "up", "down"};
      for (int i = 0; i < 3; i++) {
        const std::string full = name + names[i] + "_exps.weight";
        const ggml_tensor *info = ggml_get_tensor(infos, full.c_str());
        layer.matrices[i] = ggml_dup_tensor(context, info);
        packed.matrices[i] = ggml_dup_tensor(context, info);
        ggml_set_name(layer.matrices[i], full.c_str());
        bytes += ggml_nbytes(info) + kAlignment;
      }
      as_in_file_.push_back(layer);
      if (most_layers > 0) packed_.push_back(packed);
    }
    if (as_in_file_.empty()) fail("the model has no experts");

    ggml_backend_buffer_t buffer = ggml_backend_alloc_buffer(backend_, bytes * (packed_.empty() ? 1 : 2));
    if (buffer == nullptr) fail("not enough memory for the experts");
    ggml_backend_buffer_set_usage(buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    char *next = static_cast<char *>(ggml_backend_buffer_get_base(buffer));
    const auto take = [&](size_t size) {
      char *at = next;
      next += (size + kAlignment - 1) / kAlignment * kAlignment;
      return at;
    };
    for (const Layer &layer : as_in_file_)
      for (ggml_tensor *to : layer.matrices)
        ggml_backend_tensor_alloc(buffer, to, take(ggml_nbytes(to)));
    for (const Layer &layer : packed_) {
      size_t stride = 0;
      for (const ggml_tensor *to : layer.matrices) stride += to->nb[2];
      char *at = take(stride * static_cast<size_t>(layer.matrices[0]->ne[2]));
      for (ggml_tensor *to : layer.matrices) {
        const size_t size = to->nb[2];
        to->nb[2] = stride;
        to->nb[3] = stride * static_cast<size_t>(to->ne[2]);
        ggml_backend_tensor_alloc(buffer, to, at);
        at += size;
      }
    }
    for (size_t layer = 0; layer < as_in_file_.size(); layer++) {
      for (int i = 0; i < 3; i++) {
        const ggml_tensor *info = as_in_file_[layer].matrices[i];
        const size_t from = gguf_get_data_offset(header) +
                            gguf_get_tensor_offset(header, gguf_find_tensor(header, info->name));
        load(as_in_file_[layer].matrices[i], from);
        if (!packed_.empty()) load(packed_[layer].matrices[i], from);
      }
    }
    const std::string arch = gguf_get_val_str(header, gguf_find_key(header, "general.architecture"));
    used_ = static_cast<int>(
        gguf_get_val_u32(header, gguf_find_key(header, (arch + ".expert_used_count").c_str())));
    gguf_free(header);
    ggml_free(infos);
  }

  void run(const std::string &kind, int tokens, double milliseconds) {
    const ggml_type type = type_of(kind);
    const std::vector<Layer> &layers = kind == "packed"         ? packed_
                                       : type != GGML_TYPE_COUNT ? converted(type)
                                                                 : as_in_file_;
    if (layers.empty()) fail("no other layout without a number of layers");
    ggml_context *context = ggml_init(
        {ggml_tensor_overhead() * 8192 + ggml_graph_overhead_custom(8192, false), nullptr, true});
    ggml_cgraph *graph = ggml_new_graph_custom(context, 8192, false);
    const int64_t width = layers[0].matrices[0]->ne[0], experts = layers[0].matrices[0]->ne[2];
    ggml_tensor *input = ggml_new_tensor_3d(context, GGML_TYPE_F32, width, 1, tokens);
    ggml_tensor *ids = ggml_new_tensor_2d(context, GGML_TYPE_I32, used_, tokens);
    ggml_tensor *now = input;
    // One pass uses over 100 MB, so nothing is left of it in the cache of the chip for the next.
    const size_t passes = packed_.empty() ? 1 : std::max<size_t>(1, kLayers / layers.size());
    for (size_t at = 0; at < passes * layers.size(); at++) {
      const size_t which = at % layers.size();
      const Layer &layer = layers[kind == "cached" ? first_alike(layers, which) : which];
      now = kind == "once" ? all_tokens(context, layer, now) : each_token(context, layer, now, ids);
    }
    ggml_build_forward_expand(graph, now);
    ggml_gallocr_t allocator = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend_));
    if (!ggml_gallocr_alloc_graph(allocator, graph)) fail("not enough memory for the products");
    if (kind != "once") {  // whose graph contains no ids
      std::vector<int32_t> chosen(static_cast<size_t>(used_ * tokens));
      for (int at = 0; at < used_ * tokens; at++)
        chosen[static_cast<size_t>(at)] = static_cast<int32_t>(choose(kind, at) % experts);
      ggml_backend_tensor_set(ids, chosen.data(), 0, ggml_nbytes(ids));
    }
    const std::vector<float> values(static_cast<size_t>(width * tokens), 1e-3f);
    ggml_backend_tensor_set(input, values.data(), 0, ggml_nbytes(input));

    // The first step after loading moves the weights to the GPU and can take a second.
    if (ggml_backend_graph_compute(backend_, graph) != GGML_STATUS_SUCCESS) fail("a step failed");
    usleep(10000);
    std::vector<int64_t> spans(3 << 16);
    gpu_spans_take(spans.data(), 1 << 16);
    std::vector<int64_t> marks = {now_ns()};
    while (static_cast<double>(marks.back() - marks[0]) < (kWarmupMs + milliseconds) * 1e6) {
      if (ggml_backend_graph_compute(backend_, graph) != GGML_STATUS_SUCCESS) fail("a step failed");
      marks.push_back(now_ns());
    }
    usleep(10000);
    const int64_t count = gpu_spans_take(spans.data(), 1 << 16);
    if (count > 1 << 16) fail("too many command buffers");
    std::vector<double> whole, gpu;
    for (size_t i = 0; i + 1 < marks.size(); i++) {
      if (marks[i] - marks[0] < kWarmupMs * 1000000LL) continue;
      whole.push_back(static_cast<double>(marks[i + 1] - marks[i]) / 1e6);
      int64_t start = INT64_MAX, end = 0;  // the buffers of a step follow each other without gaps
      for (int64_t at = 0; at < count; at++) {
        const int64_t *span = &spans[static_cast<size_t>(3 * at)];
        if (span[0] < marks[i] || span[0] >= marks[i + 1]) continue;
        start = std::min(start, span[1]);
        end = std::max(end, span[2]);
      }
      gpu.push_back(static_cast<double>(end - start) / 1e6);
    }
    std::printf("{\"t0_ns\": %lld, \"t1_ns\": %lld, \"bytes\": 0, \"sweeps\": %zu, "
                "\"sweep_ms\": %.4f, \"gpu_ms\": %.4f}\n",
                marks.front(), marks.back(), marks.size() - 1, median(whole), median(gpu));
    ggml_gallocr_free(allocator);
    ggml_free(context);
  }

 private:
  // Seven is no divisor of the numbers of experts, so the experts are spread and do not repeat.
  int choose(const std::string &kind, int at) const {
    if (kind == "different" || kind == "packed" || type_of(kind) != GGML_TYPE_COUNT) return at * 7;
    if (kind == "same") return at % used_ * 7;
    if (kind == "near") return at;
    if (kind == "cached") return 0;
    fail("unknown command: " + kind);
  }

  // The formats of the matrices differ between layers, and with them the arithmetic.
  static size_t first_alike(const std::vector<Layer> &layers, size_t which) {
    const auto alike = [&](const Layer &other) {
      for (int i = 0; i < 3; i++)
        if (other.matrices[i]->type != layers[which].matrices[i]->type) return false;
      return true;
    };
    return static_cast<size_t>(std::find_if(layers.begin(), layers.end(), alike) - layers.begin());
  }

  static ggml_type type_of(const std::string &name) {
    for (const ggml_type type : {GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_Q6_K, GGML_TYPE_Q5_K,
                                 GGML_TYPE_Q4_K, GGML_TYPE_Q4_0})
      if (name == ggml_type_name(type)) return type;
    return GGML_TYPE_COUNT;
  }

  // Only the time matters, so all experts of a matrix get the converted weights of the first one.
  const std::vector<Layer> &converted(ggml_type type) {
    std::vector<Layer> &made = converted_[type];
    if (!made.empty() || packed_.empty()) return made;
    ggml_context *context = ggml_init({ggml_tensor_overhead() * 1024, nullptr, true});
    for (const Layer &layer : as_in_file_) {
      Layer other = {};
      for (int i = 0; i < 3; i++)
        other.matrices[i] = ggml_new_tensor(context, type, 3, layer.matrices[i]->ne);
      made.push_back(other);
    }
    if (ggml_backend_alloc_ctx_tensors(context, backend_) == nullptr)
      fail("not enough memory for the converted experts");
    for (size_t layer = 0; layer < made.size(); layer++) {
      for (int i = 0; i < 3; i++) {
        const ggml_tensor *from = as_in_file_[layer].matrices[i];
        ggml_tensor *to = made[layer].matrices[i];
        const int64_t rows = from->ne[1], width = from->ne[0];
        std::vector<char> old(from->nb[1] * static_cast<size_t>(rows)), converted(to->nb[2]);
        std::vector<float> plain(static_cast<size_t>(rows * width));
        ggml_backend_tensor_get(from, old.data(), 0, old.size());
        ggml_get_type_traits(from->type)->to_float(old.data(), plain.data(), rows * width);
        ggml_quantize_chunk(type, plain.data(), converted.data(), 0, rows, width, nullptr);
        for (int64_t expert = 0; expert < to->ne[2]; expert++)
          ggml_backend_tensor_set(to, converted.data(), static_cast<size_t>(expert) * to->nb[2],
                                  converted.size());
      }
    }
    return made;
  }

  // The experts of `to` may lie further apart than in the file.
  void load(ggml_tensor *to, size_t from) {
    std::vector<char> expert(ggml_row_size(to->type, to->ne[0]) * static_cast<size_t>(to->ne[1]));
    file_.seekg(static_cast<std::streamoff>(from));
    for (int64_t i = 0; i < to->ne[2]; i++) {
      if (!file_.read(expert.data(), static_cast<std::streamsize>(expert.size())))
        fail("the file is too short");
      ggml_backend_tensor_set(to, expert.data(), static_cast<size_t>(i) * to->nb[2], expert.size());
    }
  }

  static double median(std::vector<double> values) {
    if (values.empty()) fail("no settled step");
    std::sort(values.begin(), values.end());
    const size_t half = values.size() / 2;
    return values.size() % 2 ? values[half] : (values[half - 1] + values[half]) / 2;
  }

  // As build_moe_ffn() of llama.cpp: one product for every pair of a token and an expert.
  ggml_tensor *each_token(ggml_context *context, const Layer &layer, ggml_tensor *input,
                          ggml_tensor *ids) const {
    ggml_tensor *gate = ggml_mul_mat_id(context, layer.matrices[0], input, ids);
    ggml_tensor *up = ggml_mul_mat_id(context, layer.matrices[1], input, ids);
    ggml_tensor *both = ggml_swiglu_split(context, gate, up);
    ggml_tensor *down = ggml_mul_mat_id(context, layer.matrices[2], both, ids);
    // Only the first expert feeds the next layer; the sum belongs to the rest of the model.
    return ggml_cont(context, ggml_view_3d(context, down, down->ne[0], 1, down->ne[2], down->nb[1],
                                           down->nb[2], 0));
  }

  ggml_tensor *all_tokens(ggml_context *context, const Layer &layer, ggml_tensor *input) const {
    ggml_tensor *flat = ggml_reshape_2d(context, input, input->ne[0], input->ne[1] * input->ne[2]);
    ggml_tensor *sum = nullptr;
    for (int i = 0; i < used_; i++) {
      const auto expert = [&](ggml_tensor *all) {
        const int64_t which = i * 7 % all->ne[2];
        return ggml_view_2d(context, all, all->ne[0], all->ne[1], all->nb[1],
                            static_cast<size_t>(which) * all->nb[2]);
      };
      ggml_tensor *gate = ggml_mul_mat(context, expert(layer.matrices[0]), flat);
      ggml_tensor *up = ggml_mul_mat(context, expert(layer.matrices[1]), flat);
      ggml_tensor *down =
          ggml_mul_mat(context, expert(layer.matrices[2]), ggml_swiglu_split(context, gate, up));
      sum = sum == nullptr ? down : ggml_add(context, sum, down);
    }
    return sum;
  }

  std::ifstream file_;
  ggml_backend_t backend_ = nullptr;
  std::vector<Layer> as_in_file_, packed_;
  std::map<ggml_type, std::vector<Layer>> converted_;
  int used_ = 0;
};

}  // namespace

int main(int argc, char **argv) {
  if (argc != 2 && argc != 3) fail("usage: experts MODEL [LAYERS]");
  if (gpu_spans_install() != 0) fail("cannot watch the command buffers of this process");
  Experts experts(argv[1], argc == 3 ? std::atoi(argv[2]) : 0);
  std::printf("{\"program\": \"experts\"}\n");
  std::fflush(stdout);
  for (std::string line; std::getline(std::cin, line); std::fflush(stdout)) {
    std::istringstream words(line);
    std::string kind;
    int tokens = 0, text = 0;
    double milliseconds = 0;
    if (line.rfind("idle", 0) == 0) {
      words >> kind >> tokens >> milliseconds;
      const int64_t begin = now_ns();
      usleep(static_cast<useconds_t>(milliseconds * 1e3));
      std::printf("{\"t0_ns\": %lld, \"t1_ns\": %lld, \"bytes\": 0}\n", begin, now_ns());
    } else {
      if (!(words >> kind >> tokens >> text >> milliseconds)) fail("unknown command: " + line);
      experts.run(kind, tokens, milliseconds);
    }
  }
  std::fflush(stdout);
  std::_Exit(0);  // the system frees the memory of the GPU
}
