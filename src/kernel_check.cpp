// Compares matrix products of the GPU with exact ones, element by element.
//
// Prints, for every type and group of shapes, the largest error of a single element, relative to
// the typical size of such an element: the length of a matrix row times that of a token, divided by
// the root of the width. (The elements themselves would not do. A product of a single row can be
// close to zero by chance.) One wrong row cannot hide in an average this way. The groups:
//   mv   llama.cpp computes these with the kernels that src/llama_kernels.patch replaces
//   mma  plain products of a few tokens, for which it has other kernels, the same with the patch
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"

struct Shape {
    int rows, width, experts, used, tokens;  // experts 0: a plain product
    // Only for plain products: every matrix is multiplied with `inputs` sets of tokens.
    int matrices = 1, inputs = 1;
    // Floats between the tokens. If the distance is no multiple of 16 bytes, llama.cpp does not use
    // its kernels for a few tokens.
    int gap = 0;
};

static double check(ggml_backend_t gpu, ggml_type type, Shape s, std::mt19937 & random) {
    const int matrices = std::max(s.matrices, s.experts), used = std::max(1, s.used);
    const int sets = s.matrices * s.inputs, stride = s.width + s.gap;
    std::normal_distribution<float> normal;
    std::vector<float> plain((size_t) matrices * s.rows * s.width), x((size_t) stride * s.tokens * sets);
    for (float & v : plain) v = normal(random) * 0.02f + 0.003f;  // not centred, so that offsets matter
    for (float & v : x) v = normal(random) + 0.1f;
    std::vector<char> packed(ggml_row_size(type, s.width) * s.rows * matrices);
    ggml_quantize_chunk(type, plain.data(), packed.data(), 0, (int64_t) matrices * s.rows, s.width, nullptr);
    ggml_get_type_traits(type)->to_float(packed.data(), plain.data(), (int64_t) plain.size());

    std::vector<int32_t> ids;
    for (int t = 0; t < s.tokens; t++) {
        std::vector<int32_t> all(matrices);
        for (int e = 0; e < matrices; e++) all[e] = e;
        std::shuffle(all.begin(), all.end(), random);
        ids.insert(ids.end(), all.begin(), all.begin() + used);
    }

    ggml_context * ctx = ggml_init({ggml_tensor_overhead() * 8 + ggml_graph_overhead(), nullptr, true});
    ggml_tensor * w = ggml_new_tensor_3d(ctx, type, s.width, s.rows, matrices);
    ggml_tensor * i = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, used, s.tokens);
    ggml_tensor * in = s.experts ? ggml_new_tensor_3d(ctx, GGML_TYPE_F32, stride, 1, s.tokens)
                                 : ggml_new_tensor_3d(ctx, GGML_TYPE_F32, stride, s.tokens, sets);
    ggml_tensor * read = ggml_view_3d(ctx, in, s.width, in->ne[1], in->ne[2], in->nb[1], in->nb[2], 0);
    ggml_tensor * out = s.experts ? ggml_mul_mat_id(ctx, w, read, i) : ggml_mul_mat(ctx, w, read);
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, gpu);
    ggml_backend_tensor_set(w, packed.data(), 0, packed.size());
    ggml_backend_tensor_set(in, x.data(), 0, x.size() * sizeof(float));
    if (s.experts) ggml_backend_tensor_set(i, ids.data(), 0, ids.size() * sizeof(int32_t));
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    ggml_backend_graph_compute(gpu, graph);
    std::vector<float> got((size_t) s.rows * used * s.tokens * sets);
    ggml_backend_tensor_get(out, got.data(), 0, got.size() * sizeof(float));

    double worst = 0, sizes = 0;
    size_t at = 0;
    for (int set = 0; set < sets; set++)
        for (int t = 0; t < s.tokens; t++)
            for (int u = 0; u < used; u++)
                for (int r = 0; r < s.rows; r++) {
                    const int matrix = s.experts ? ids[t * used + u] : set / s.inputs;
                    const float * row = &plain[((size_t) matrix * s.rows + r) * s.width];
                    const float * token = &x[((size_t) set * s.tokens + t) * stride];
                    double sum = 0, rows = 0, tokens = 0;
                    for (int c = 0; c < s.width; c++) {
                        sum += (double) row[c] * token[c];
                        rows += (double) row[c] * row[c];
                        tokens += (double) token[c] * token[c];
                    }
                    const double error = std::abs(got[at++] - sum);
                    worst = std::isfinite(error) ? std::max(worst, error) : 1e30;  // JSON has no infinity
                    sizes += rows * tokens / s.width;
                }
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return worst / std::sqrt(sizes / got.size());
}

int main() {
    ggml_backend_load_all();
    ggml_backend_t gpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);
    std::vector<Shape> single = {
        {1792, 2048, 5, 4, 1}, {1792, 2048, 5, 4, 4}, {2048, 1792, 5, 4, 4},   // LFM2.5
        {512, 2048, 10, 8, 1}, {512, 2048, 10, 8, 4}, {2048, 512, 10, 8, 4},  // MiniCPM5
    };
    std::vector<Shape> few;
    for (int width : {256, 512, 768, 1024, 1280, 2048, 4096})
        for (int rows : {1, 3, 4, 7, 8, 9, 15, 16, 17, 31, 250}) {
            single.push_back({rows, width, 0, 0, 1});
            single.push_back({rows, width, 0, 0, 2, 2, 2, 1});
            single.push_back({rows, width, 6, 3, 2});
            for (int tokens : {3, 4, 8}) few.push_back({rows, width, 0, 0, tokens});
        }
    for (ggml_type type : {GGML_TYPE_Q4_K, GGML_TYPE_Q6_K})
        for (const auto & [name, shapes] : {std::pair{"mv", &single}, std::pair{"mma", &few}}) {
            double worst = 0;
            for (unsigned seed : {0, 1, 2}) {
                std::mt19937 random(seed);
                for (const Shape & s : *shapes) worst = std::max(worst, check(gpu, type, s, random));
            }
            printf("{\"type\": \"%s\", \"kernels\": \"%s\", \"shapes\": %zu, \"worst\": %.3g}\n",
                   ggml_type_name(type), name, shapes->size(), worst);
        }
    ggml_backend_free(gpu);
}
