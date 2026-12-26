CC = clang
CFLAGS = -std=c17 -O2 -Wall -Wextra -Wpedantic -Werror

.PHONY: all test lint accuracy interval gpu-peak kv-bandwidth read-gap skip-check speculative decoding timeline limits dram-share bits rows profile-example clean

all: build/sampler build/known_load build/gpu_load build/mv_load build/rival build/libgpu_spans.dylib

build/sampler: src/sampler.c src/dcs.c src/dcs.h
	@mkdir -p build
	$(CC) $(CFLAGS) -o $@ src/sampler.c src/dcs.c -framework CoreFoundation

build/known_load: src/known_load.c
	@mkdir -p build
	$(CC) $(CFLAGS) -o $@ src/known_load.c

build/gpu_load: src/gpu_load.m
	@mkdir -p build
	$(CC) -fobjc-arc -O2 -Wall -Wextra -Werror -o $@ src/gpu_load.m -framework Foundation -framework Metal

build/mv_load: src/mv_load.m
	@mkdir -p build
	$(CC) -fobjc-arc -O2 -Wall -Wextra -Werror -o $@ src/mv_load.m -framework Foundation -framework Metal

build/rival: src/rival.c
	@mkdir -p build
	$(CC) $(CFLAGS) -o $@ src/rival.c

build/libgpu_spans.dylib: src/gpu_spans.m
	@mkdir -p build
	$(CC) -fobjc-arc -O2 -Wall -Wextra -Werror -dynamiclib -o $@ src/gpu_spans.m -framework Foundation -framework Metal

test: all
	uv run --quiet pytest -q

lint:
	uv run --quiet ruff check .
	uv run --quiet ruff format --check .
	uv run --quiet mypy

accuracy: all
	uv run --quiet python -m dram_per_token.accuracy

interval: all
	uv run --quiet python -m dram_per_token.interval_check

gpu-peak: all
	uv run --quiet python -m dram_per_token.gpu_peak

# Compares against results/gpu_peak.json, so run gpu-peak first.
kv-bandwidth: all
	uv run --quiet python -m dram_per_token.kv_bandwidth

read-gap: all
	uv run --quiet python -m dram_per_token.read_gap

# A public kernel, fetched at a fixed version and run in its own environment without network access.
TEAL = https://raw.githubusercontent.com/renwei0/mlx-teal-quant-sparse/07575998ad07518afdc5b07a2e66fe2352868ba5
TEAL_SHA256 = 57f453f830c020bbe6f305217de2c981c4ddcad34a98df6e8dc57a20cd3d0320

build/teal/metal_quant_sparse_gemv.py:
	@mkdir -p build/teal
	curl -sSf -o $@.new $(TEAL)/kernels/metal_quant_sparse_gemv.py
	echo "$(TEAL_SHA256)  $@.new" | shasum -a 256 -c -
	mv $@.new $@

build/mlx-env/ready:
	uv venv --quiet --clear --python 3.12 build/mlx-env
	uv pip install --quiet --python build/mlx-env/bin/python mlx==0.32.5 numpy==2.5.5
	touch $@

skip-check: all build/teal/metal_quant_sparse_gemv.py build/mlx-env/ready
	uv run --quiet python -m dram_per_token.skip_check

# mlx-lm as it was when the paper's code appeared, and a later one with a new kernel for few tokens.
build/mlx-lm-paper-env/ready: MLX_LM = mlx-lm==0.31.1 mlx==0.31.1
build/mlx-lm-env/ready: MLX_LM = mlx-lm==0.32.2 mlx==0.32.5

build/mlx-lm-paper-env/ready build/mlx-lm-env/ready:
	uv venv --quiet --clear --python 3.12 $(@D)
	uv pip install --quiet --python $(@D)/bin/python $(MLX_LM) numpy==2.5.5 transformers==5.27.1
	touch $@

# The 3B model is licensed for research and evaluation only; read its license before fetching it.
HF = https://huggingface.co/mlx-community
LARGE = build/models/Qwen2.5-3B-Instruct-8bit/model.safetensors
SMALL = build/models/Qwen2.5-0.5B-Instruct-4bit/model.safetensors
$(LARGE): REVISION = 439033055dac10b43ab77228a2331b833af40a8b
$(LARGE): SHA256 = 00ecff5feee7e995fa6552d8bc1a21fe3bbab64bdcdd46e4696440b23f7661c9
$(SMALL): REVISION = a5339a4131f135d0fdc6a5c8b5bbed2753bbe0f3
$(SMALL): SHA256 = ddffab9cbc7bf6dde941c6724841eeca8981fcfa81ca20ff8efff1396326d153

build/models/%/model.safetensors:
	@mkdir -p $(@D)
	for file in config.json tokenizer.json tokenizer_config.json; do \
		curl -sSfL -o $(@D)/$$file $(HF)/$*/resolve/$(REVISION)/$$file || exit 1; done
	curl -sSfL -o $@.new $(HF)/$*/resolve/$(REVISION)/model.safetensors
	echo "$(SHA256)  $@.new" | shasum -a 256 -c -
	mv $@.new $@

FETCHED = build/mlx-lm-paper-env/ready build/mlx-lm-env/ready $(LARGE) $(SMALL)

speculative: all $(FETCHED)
	uv run --quiet python -m dram_per_token.speculative

# Compares against results/speculative.json, so run speculative first.
decoding: all $(FETCHED)
	uv run --quiet python -m dram_per_token.decoding

# Open results/timeline.json in https://ui.perfetto.dev.
timeline: all $(FETCHED)
	uv run --quiet python -m dram_per_token.trace

limits: all build/mlx-lm-env/ready $(LARGE) $(SMALL)
	uv run --quiet python -m dram_per_token.limits

dram-share: all build/mlx-lm-env/ready $(LARGE) $(SMALL)
	uv run --quiet python -m dram_per_token.dram_share

bits: all build/mlx-lm-env/ready $(LARGE) $(SMALL)
	uv run --quiet python -m dram_per_token.bits

rows: all build/mlx-lm-env/ready $(LARGE) $(SMALL)
	uv run --quiet python -m dram_per_token.rows

# Measures the steps of your own script; see examples/.
profile-example: all build/mlx-lm-env/ready
	uv run --quiet python -m dram_per_token.profile examples/quantized_matmul.py

clean:
	rm -rf build
