// Compares matrix products of the GPU with exact ones, element by element.
//
// Prints, for every type and group of shapes, the largest error of a single element, relative to
// the typical size of such an element: the length of a matrix row times that of a token, divided by
// the root of the width. (The elements themselves would not do. A product of a single row can be
// close to zero by chance.) One wrong row cannot hide in an average this way. The groups, all of them
// if none is named:
//   mv   llama.cpp computes these with the kernels that src/llama_kernels.patch replaces
//   mma  plain products of a few tokens, for which it has other kernels, the same with the patch
//   ids  experts of several tokens, with everything that can go wrong when tokens share the weights:
//        slots without an expert, a token with the same expert twice, an input for every slot, inputs
//        that are not aligned to 16 bytes
#include <dispatch/dispatch.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <numeric>
#include <random>
#include <string>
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
    // Only for experts: draw every slot on its own, also -1 for no expert, and give it its own input.
    bool any = false, own = false;
};

static void in_parallel(size_t n, const std::function<void(size_t)> & run) {
    dispatch_apply(n, DISPATCH_APPLY_AUTO, ^(size_t i) {
        run(i);
    });
}

static double check(ggml_backend_t gpu, ggml_type type, Shape s, std::mt19937 & random) {
    const int matrices = std::max(s.matrices, s.experts), used = std::max(1, s.used);
    const int sets = s.matrices * s.inputs, stride = s.width + s.gap, slots = s.own ? used : 1;
    // Real experts have two products in a row with the same tokens. The second may use work of the first.
    const int products = s.experts ? 2 : 1;
    std::normal_distribution<float> normal;
    std::vector<float> x((size_t) stride * s.tokens * sets * slots);
    for (float & v : x) v = normal(random) + 0.1f;

    const size_t cells = (size_t) s.rows * s.width, bytes = ggml_row_size(type, s.width) * s.rows;
    std::vector<float> plain(cells * matrices * products);
    std::vector<char> packed(bytes * matrices * products);
    std::vector<unsigned> seeds(matrices * products);
    for (unsigned & seed : seeds) seed = random();
    in_parallel(seeds.size(), [&](size_t m) {
        std::mt19937 own(seeds[m]);
        std::normal_distribution<float> weight(0.003f, 0.02f);  // not centred, so that offsets matter
        float * cell = &plain[cells * m];
        for (size_t c = 0; c < cells; c++) cell[c] = weight(own);
        ggml_quantize_chunk(type, cell, &packed[bytes * m], 0, s.rows, s.width, nullptr);
        ggml_get_type_traits(type)->to_float(&packed[bytes * m], cell, (int64_t) cells);
    });

    std::vector<int32_t> ids;
    for (int t = 0; t < s.tokens; t++) {
        if (s.any) {
            for (int u = 0; u < used; u++) ids.push_back((int) (random() % (matrices + 1)) - 1);
            continue;
        }
        std::vector<int32_t> all(matrices);
        for (int e = 0; e < matrices; e++) all[e] = e;
        std::shuffle(all.begin(), all.end(), random);
        ids.insert(ids.end(), all.begin(), all.begin() + used);
    }

    ggml_context * ctx = ggml_init({ggml_tensor_overhead() * 9 + ggml_graph_overhead(), nullptr, true});
    ggml_tensor * w = ggml_new_tensor_3d(ctx, type, s.width, s.rows, matrices * products);
    ggml_tensor * i = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, used, s.tokens);
    ggml_tensor * in = s.experts ? ggml_new_tensor_3d(ctx, GGML_TYPE_F32, stride, slots, s.tokens)
                                 : ggml_new_tensor_3d(ctx, GGML_TYPE_F32, stride, s.tokens, sets);
    ggml_tensor * read = ggml_view_3d(ctx, in, s.width, in->ne[1], in->ne[2], in->nb[1], in->nb[2], 0);
    ggml_tensor * out[2] = {s.experts ? nullptr : ggml_mul_mat(ctx, w, read)};
    for (int p = 0; p < products && s.experts; p++) {
        ggml_tensor * part = ggml_view_3d(ctx, w, s.width, s.rows, matrices, w->nb[1], w->nb[2],
                                          p * matrices * w->nb[2]);
        out[p] = ggml_mul_mat_id(ctx, part, read, i);
    }
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, gpu);
    ggml_backend_tensor_set(w, packed.data(), 0, packed.size());
    ggml_backend_tensor_set(in, x.data(), 0, x.size() * sizeof(float));
    if (s.experts) ggml_backend_tensor_set(i, ids.data(), 0, ids.size() * sizeof(int32_t));
    ggml_cgraph * graph = ggml_new_graph(ctx);
    for (int p = 0; p < products; p++) ggml_build_forward_expand(graph, out[p]);
    ggml_backend_graph_compute(gpu, graph);
    const size_t size = (size_t) s.rows * used * s.tokens * sets;
    std::vector<float> got(size * products);
    for (int p = 0; p < products; p++)
        ggml_backend_tensor_get(out[p], got.data() + p * size, 0, size * sizeof(float));

    // Each part is what one token gets from one matrix. For experts, sets is 1 and set is the product.
    const size_t parts = got.size() / s.rows;
    std::vector<double> worst(parts), sizes(parts);
    in_parallel(parts, [&](size_t part) {
        const int u = part % used, t = part / used % s.tokens, set = part / used / s.tokens;
        const int expert = s.experts ? ids[t * used + u] : 0;
        const int matrix = s.experts ? set * matrices + expert : set / s.inputs;
        const size_t input = (size_t) (s.experts ? 0 : set) * s.tokens + t;
        const float * token = &x[(input * slots + u % slots) * stride];
        for (int r = 0; r < s.rows; r++) {
            const float result = got[part * s.rows + r];
            if (expert < 0) {  // zeros
                if (result != 0) worst[part] = 1e30;
                continue;
            }
            const float * row = &plain[cells * matrix + (size_t) r * s.width];
            double sum = 0, rows = 0, tokens = 0;
            for (int c = 0; c < s.width; c++) {
                sum += (double) row[c] * token[c];
                rows += (double) row[c] * row[c];
                tokens += (double) token[c] * token[c];
            }
            const double error = std::abs(result - sum);
            // JSON has no infinity
            worst[part] = std::isfinite(error) ? std::max(worst[part], error) : 1e30;
            sizes[part] += rows * tokens / s.width;
        }
    });
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    const double typical = std::accumulate(sizes.begin(), sizes.end(), 0.0) / got.size();
    const double most = *std::max_element(worst.begin(), worst.end());
    return typical > 0 ? most / std::sqrt(typical) : most;  // without any expert, only zeros are right
}

int main(int argc, char ** argv) {
    const std::vector<std::string> wanted(argv + 1, argv + argc);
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
    std::vector<Shape> ids;
    for (int width : {256, 512, 768, 1792, 2048, 2304})
        for (int tokens : {2, 3, 4, 5, 7, 8, 9})
            for (int used : {1, 3, 4, 8, 16, 17})
                for (bool any : {false, true})
                    for (bool own : {false, true}) {
                        Shape s = {tokens % 2 ? 33 : 70, width, used + 2, used, tokens};
                        s.any = any;
                        s.own = own;
                        s.gap = own;
                        ids.push_back(s);
                    }
    for (ggml_type type : {GGML_TYPE_Q4_K, GGML_TYPE_Q6_K})
        for (const auto & [name, shapes] :
             {std::pair{"mv", &single}, std::pair{"mma", &few}, std::pair{"ids", &ids}}) {
            if (argc > 1 && std::find(wanted.begin(), wanted.end(), name) == wanted.end()) continue;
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
