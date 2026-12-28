CC = clang
CFLAGS = -std=c17 -O2 -Wall -Wextra -Wpedantic -Werror

.PHONY: all test lint accuracy dram-share bits rows moe moe-share moe-time expert-format kernels kernels-new kernels-shared kernels-few draft-models draft-texts awake chain stages merged server draws reads asleep serve gpu-costs trace energy scatter units blocks banks page \
	row-mates whole-rows channels page-table page-units neighbours sensor \
	locality race profile-example clean

all: build/sampler build/known_load build/mv_load build/scatter build/bank_pairs build/row_mates build/rival build/power \
	build/gpu_costs build/libgpu_spans.dylib build/libllama_spans.dylib

build/sampler: src/sampler.c src/dcs.c src/dcs.h
	@mkdir -p build
	$(CC) $(CFLAGS) -o $@ src/sampler.c src/dcs.c -framework CoreFoundation

build/known_load: src/known_load.c
	@mkdir -p build
	$(CC) $(CFLAGS) -o $@ src/known_load.c

build/mv_load: src/mv_load.m
	@mkdir -p build
	$(CC) -fobjc-arc -O2 -Wall -Wextra -Werror -o $@ src/mv_load.m -framework Foundation -framework Metal

build/scatter: src/scatter.m
	@mkdir -p build
	$(CC) -fobjc-arc -O2 -Wall -Wextra -Werror -o $@ src/scatter.m -framework Foundation -framework Metal

build/gpu_costs: src/gpu_costs.m
	@mkdir -p build
	$(CC) -fobjc-arc -O2 -Wall -Wextra -Werror -o $@ $< -framework Foundation -framework Metal

build/bank_pairs build/row_mates: build/%: src/%.m src/pairs.h
	@mkdir -p build
	$(CC) -fobjc-arc -O2 -Wall -Wextra -Werror -o $@ $< -framework Foundation -framework Metal

build/rival: src/rival.c
	@mkdir -p build
	$(CC) $(CFLAGS) -o $@ src/rival.c

build/power: src/power.c
	@mkdir -p build
	$(CC) $(CFLAGS) -o $@ src/power.c -framework CoreFoundation -framework IOKit

build/libgpu_spans.dylib: src/gpu_spans.m src/commits.h
	@mkdir -p build
	$(CC) -fobjc-arc -O2 -Wall -Wextra -Werror -dynamiclib -install_name @rpath/$(@F) -o $@ src/gpu_spans.m \
		-framework Foundation -framework Metal

# Its missing symbols are those of the llama.cpp program that loads it.
build/libllama_spans.dylib: src/llama_spans.m src/commits.h
	@mkdir -p build
	$(CC) -fobjc-arc -O2 -Wall -Wextra -Werror -dynamiclib -undefined dynamic_lookup -o $@ src/llama_spans.m \
		-framework Foundation -framework Metal

test: all
	uv run --quiet pytest -q

lint:
	uv run --quiet ruff check .
	uv run --quiet ruff format --check .
	uv run --quiet mypy

accuracy: all
	uv run --quiet python -m dram_per_token.accuracy

build/mlx-lm-env/ready:
	uv venv --quiet --clear --python 3.12 build/mlx-lm-env
	uv pip install --quiet --python build/mlx-lm-env/bin/python \
		mlx-lm==0.32.2 mlx==0.32.5 numpy==2.5.5 transformers==5.27.1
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

dram-share: all build/mlx-lm-env/ready $(LARGE) $(SMALL)
	uv run --quiet python -m dram_per_token.dram_share

bits: all build/mlx-lm-env/ready $(LARGE) $(SMALL)
	uv run --quiet python -m dram_per_token.bits

rows: all build/mlx-lm-env/ready $(LARGE) $(SMALL)
	uv run --quiet python -m dram_per_token.rows

# Real mixture-of-experts models with their official drafts, 15.5 GB. LFM2.5 has its own license.
MOE = build/models/LFM2.5-8B-A1B/LFM2.5-8B-A1B-Q4_K_M.gguf \
	build/models/LFM2.5-8B-A1B/LFM2.5-8B-A1B-DSpark-Q8_0.gguf \
	build/models/MiniCPM5-15B-A2.5B/MiniCPM5-15B-A2.5B-Q4_K_M.gguf \
	build/models/MiniCPM5-15B-A2.5B/MiniCPM5-15B-A2.5B-DSpark.gguf
$(word 1,$(MOE)): FROM = LiquidAI/LFM2.5-8B-A1B-GGUF/resolve/49c14831707011e64d70b2ebd8462ba08d608434
$(word 1,$(MOE)): SHA256 = 4923ec14f06b968b74d663e5949867d2d9c3bf13a20b8be1a9f9af39989b2bb0
$(word 2,$(MOE)): FROM = LiquidAI/LFM2.5-8B-A1B-DSpark-GGUF/resolve/7ba04ee5ff05a4baf2681fe5ddda6d736581ccdf
$(word 2,$(MOE)): SHA256 = 78c6edb3ec97d54fa2e6ec1ba44c394db0a1ae62fcd854d2193389c1295e0a6d
$(word 3,$(MOE)): FROM = openbmb/MiniCPM5-15B-A2.5B-GGUF/resolve/b88a7997e986940c7c55bb6f584ff73d2322ae66
$(word 3,$(MOE)): SHA256 = 658e7b698a9ad0a7bd061b9a676a48c5c6acc0cf8bb98e327d6b3c8b306cf523
$(word 4,$(MOE)): FROM = openbmb/MiniCPM5-15B-A2.5B-DSpark-GGUF/resolve/fbb7871fae0a29ca526185497e6aafe15e024e99
$(word 4,$(MOE)): SHA256 = 13841d58795d722acfe260b30f8ef2bcd7dfa83709309287d399bb7ecd46df9e

$(MOE):
	@mkdir -p $(@D)
	curl -fL --progress-bar --retry 5 -C - -o $@.new https://huggingface.co/$(FROM)/$(@F)
	echo "$(SHA256)  $@.new" | shasum -a 256 -c -
	mv $@.new $@

CMAKE = build/cmake-env/bin/cmake
$(CMAKE):
	uv venv --quiet --clear --python 3.12 build/cmake-env
	uv pip install --quiet --python build/cmake-env/bin/python cmake==4.5.1

LLAMA = build/llama.cpp/build/bin/llama-server
$(LLAMA): | $(CMAKE)
	git clone --quiet --depth 1 --branch v1.2.0 https://github.com/ggml-org/llama.cpp build/llama.cpp
	test "$$(git -C build/llama.cpp rev-parse HEAD)" = 7b923e60af99239b876f33c192b736623ab573cf
	build/cmake-env/bin/cmake -S build/llama.cpp -B build/llama.cpp/build -DCMAKE_BUILD_TYPE=Release
	build/cmake-env/bin/cmake --build build/llama.cpp/build -j 6 --target llama-server

moe: all $(LLAMA) $(MOE)
	uv run --quiet python -m dram_per_token.moe

moe-share: all $(LLAMA) $(MOE)
	uv run --quiet python -m dram_per_token.moe_share

GGML = -Ibuild/llama.cpp/include -Ibuild/llama.cpp/ggml/include -Lbuild/llama.cpp/build/bin -Lbuild \
	-lggml -lggml-base -lgpu_spans -Wl,-rpath,@executable_path/llama.cpp/build/bin -Wl,-rpath,@executable_path
build/moe_steps: GGML += -lllama
build/moe_steps build/experts: build/%: src/%.cpp build/libgpu_spans.dylib $(LLAMA)
	clang++ -std=c++17 -O2 -Wall -Wextra -Werror -o $@ $< $(GGML)

moe-time: all $(LLAMA) $(MOE) build/moe_steps build/experts
	uv run --quiet python -m dram_per_token.moe_time

expert-format: all $(LLAMA) $(MOE) build/experts
	uv run --quiet python -m dram_per_token.expert_format

# The same version of llama.cpp with our kernels, as a second copy.
OURS = build/llama.cpp-kernels/build/bin/llama-server
$(OURS): src/llama_kernels.patch | $(LLAMA)
	rm -rf build/llama.cpp-kernels
	git clone --quiet build/llama.cpp build/llama.cpp-kernels
	git -C build/llama.cpp-kernels apply --index ../../src/llama_kernels.patch
	build/cmake-env/bin/cmake -S build/llama.cpp-kernels -B build/llama.cpp-kernels/build -DCMAKE_BUILD_TYPE=Release
	build/cmake-env/bin/cmake --build build/llama.cpp-kernels/build -j 6 --target llama-server

build/kernel_check: src/kernel_check.cpp $(LLAMA)
	clang++ -std=c++17 -O2 -Wall -Wextra -Werror -o $@ $< $(GGML)

kernels: all $(LLAMA) $(OURS) $(MOE) build/moe_steps build/experts build/kernel_check
	uv run --quiet python -m dram_per_token.kernels

# A newer version of llama.cpp, without our kernels and with them.
NEW = build/llama.cpp-b13728
$(NEW)/build/bin/llama-server: | $(CMAKE)
	rm -rf $(NEW)
	git clone --quiet --depth 1 --branch b13728 https://github.com/ggml-org/llama.cpp $(NEW)
	test "$$(git -C $(NEW) rev-parse HEAD)" = 3aac6b7107c80316abaf2920ec48f579485fca27
	build/cmake-env/bin/cmake -S $(NEW) -B $(NEW)/build -DCMAKE_BUILD_TYPE=Release
	build/cmake-env/bin/cmake --build $(NEW)/build -j 6 --target llama-server

$(NEW)-kernels/build/bin/llama-server: src/llama_kernels_b13728.patch | $(NEW)/build/bin/llama-server
	rm -rf $(NEW)-kernels
	git clone --quiet $(NEW) $(NEW)-kernels
	git -C $(NEW)-kernels apply --index ../../src/llama_kernels_b13728.patch
	build/cmake-env/bin/cmake -S $(NEW)-kernels -B $(NEW)-kernels/build -DCMAKE_BUILD_TYPE=Release
	build/cmake-env/bin/cmake --build $(NEW)-kernels/build -j 6 --target llama-server

# The same with weights that are shared by the tokens that chose the same expert.
$(NEW)-shared/build/bin/llama-server: src/llama_kernels_b13728.patch src/llama_shared_b13728.patch \
		| $(NEW)/build/bin/llama-server
	rm -rf $(NEW)-shared
	git clone --quiet $(NEW) $(NEW)-shared
	git -C $(NEW)-shared apply --index ../../src/llama_kernels_b13728.patch ../../src/llama_shared_b13728.patch
	build/cmake-env/bin/cmake -S $(NEW)-shared -B $(NEW)-shared/build -DCMAKE_BUILD_TYPE=Release
	build/cmake-env/bin/cmake --build $(NEW)-shared/build -j 6 --target llama-server

# The same with kernels for 2 to 4 tokens, and weights that become halves as they are.
$(NEW)-few/build/bin/llama-server: src/llama_kernels_b13728.patch src/llama_shared_b13728.patch \
		src/llama_few_b13728.patch | $(NEW)/build/bin/llama-server
	rm -rf $(NEW)-few
	git clone --quiet $(NEW) $(NEW)-few
	git -C $(NEW)-few apply --index ../../src/llama_kernels_b13728.patch ../../src/llama_shared_b13728.patch \
		../../src/llama_few_b13728.patch
	build/cmake-env/bin/cmake -S $(NEW)-few -B $(NEW)-few/build -DCMAKE_BUILD_TYPE=Release
	build/cmake-env/bin/cmake --build $(NEW)-few/build -j 6 --target llama-server llama-quantize

# The same without work of the draft model that nothing reads.
$(NEW)-draft/build/bin/llama-server: src/llama_kernels_b13728.patch src/llama_shared_b13728.patch \
		src/llama_few_b13728.patch src/llama_draft_b13728.patch | $(NEW)/build/bin/llama-server
	rm -rf $(NEW)-draft
	git clone --quiet $(NEW) $(NEW)-draft
	git -C $(NEW)-draft apply --index ../../src/llama_kernels_b13728.patch ../../src/llama_shared_b13728.patch \
		../../src/llama_few_b13728.patch ../../src/llama_draft_b13728.patch
	build/cmake-env/bin/cmake -S $(NEW)-draft -B $(NEW)-draft/build -DCMAKE_BUILD_TYPE=Release
	build/cmake-env/bin/cmake --build $(NEW)-draft/build -j 6 --target llama-server

# Two copies that can also keep the CPU awake while the GPU works, the published one and all of ours, one that also takes
# several steps without the CPU, one that also does a step in fewer stages, one whose server can use all of it, one that can also draw tokens at random,
# one that finds the stages itself in the graph of any model, and one for an experiment.
OUR_PATCHES = $(patsubst %,src/llama_%_b13728.patch,kernels shared few draft)
$(NEW)-awake/build/bin/llama-server: PATCHES = src/llama_awake_b13728.patch
$(NEW)-awake/build/bin/llama-server: src/llama_awake_b13728.patch
$(NEW)-all/build/bin/llama-server: PATCHES = $(OUR_PATCHES) src/llama_awake_b13728.patch
$(NEW)-all/build/bin/llama-server: $(OUR_PATCHES) src/llama_awake_b13728.patch
$(NEW)-chain/build/bin/llama-server: PATCHES = $(OUR_PATCHES) src/llama_awake_b13728.patch src/llama_chain_b13728.patch
$(NEW)-chain/build/bin/llama-server: $(OUR_PATCHES) src/llama_awake_b13728.patch src/llama_chain_b13728.patch
$(NEW)-stages/build/bin/llama-server: PATCHES = $(OUR_PATCHES) $(patsubst %,src/llama_%_b13728.patch,awake chain stages)
$(NEW)-stages/build/bin/llama-server: $(OUR_PATCHES) $(patsubst %,src/llama_%_b13728.patch,awake chain stages)
$(NEW)-server/build/bin/llama-server: PATCHES = $(OUR_PATCHES) $(patsubst %,src/llama_%_b13728.patch,awake chain stages server)
$(NEW)-server/build/bin/llama-server: $(OUR_PATCHES) $(patsubst %,src/llama_%_b13728.patch,awake chain stages server)
$(NEW)-draw/build/bin/llama-server: PATCHES = $(OUR_PATCHES) $(patsubst %,src/llama_%_b13728.patch,awake chain stages server draw)
$(NEW)-draw/build/bin/llama-server: $(OUR_PATCHES) $(patsubst %,src/llama_%_b13728.patch,awake chain stages server draw)
$(NEW)-merge/build/bin/llama-server: PATCHES = $(OUR_PATCHES) $(patsubst %,src/llama_%_b13728.patch,awake chain stages server draw merge)
$(NEW)-merge/build/bin/llama-server: $(OUR_PATCHES) $(patsubst %,src/llama_%_b13728.patch,awake chain stages server draw merge)
$(NEW)-asleep/build/bin/llama-server: PATCHES = $(OUR_PATCHES) $(patsubst %,src/llama_%_b13728.patch,awake chain stages server draw asleep)
$(NEW)-asleep/build/bin/llama-server: $(OUR_PATCHES) $(patsubst %,src/llama_%_b13728.patch,awake chain stages server draw asleep)
$(addprefix $(NEW)-,$(addsuffix /build/bin/llama-server,awake all chain stages server draw merge asleep)): $(NEW)-%/build/bin/llama-server: \
		| $(NEW)/build/bin/llama-server
	rm -rf $(NEW)-$*
	git clone --quiet $(NEW) $(NEW)-$*
	git -C $(NEW)-$* apply --index $(addprefix ../../,$(PATCHES))
	build/cmake-env/bin/cmake -S $(NEW)-$* -B $(NEW)-$*/build -DCMAKE_BUILD_TYPE=Release
	build/cmake-env/bin/cmake --build $(NEW)-$*/build -j 6 --target llama-server

build/b13728/%: src/%.cpp build/libgpu_spans.dylib $(NEW)/build/bin/llama-server
	@mkdir -p build/b13728
	clang++ -std=c++17 -O2 -Wall -Wextra -Werror -o $@ $< -I$(NEW)/include -I$(NEW)/ggml/include \
		-L$(NEW)/build/bin -Lbuild -lllama -lggml -lggml-base -lgpu_spans \
		-Wl,-rpath,@executable_path/../llama.cpp-b13728/build/bin -Wl,-rpath,@executable_path/..

kernels-new: all $(LLAMA) $(NEW)/build/bin/llama-server $(NEW)-kernels/build/bin/llama-server $(MOE) \
		build/moe_steps build/kernel_check build/b13728/moe_steps build/b13728/kernel_check
	uv run --quiet python -m dram_per_token.kernels_new

kernels-shared: all $(LLAMA) $(NEW)/build/bin/llama-server $(NEW)-kernels/build/bin/llama-server \
		$(NEW)-shared/build/bin/llama-server $(MOE) build/moe_steps build/b13728/moe_steps \
		build/b13728/kernel_check
	uv run --quiet python -m dram_per_token.kernels_shared

kernels-few: all $(LLAMA) $(NEW)/build/bin/llama-server $(NEW)-shared/build/bin/llama-server \
		$(NEW)-few/build/bin/llama-server $(MOE) build/moe_steps build/b13728/moe_steps \
		build/b13728/kernel_check
	uv run --quiet python -m dram_per_token.kernels_few

# Draft models in fewer bits, made from the published files.
SMALLER = $(addprefix build/drafts/,LFM2.5-8B-A1B-DSpark-Q4_K_S.gguf \
	MiniCPM5-15B-A2.5B-DSpark-Q8_0.gguf MiniCPM5-15B-A2.5B-DSpark-Q4_K_S.gguf)
QUANTIZE = $(NEW)-few/build/bin/llama-quantize --allow-requantize
$(SMALLER): | $(MOE) $(NEW)-few/build/bin/llama-server
	@mkdir -p build/drafts
	$(QUANTIZE) $(firstword $(wildcard build/models/$(word 1,$(subst -DSpark-, ,$(notdir $@)))/*-DSpark*.gguf)) \
		$@.part $(word 2,$(subst -DSpark-, ,$(basename $(notdir $@)))) 8
	mv $@.part $@

draft-models: all $(LLAMA) $(MOE) $(SMALLER)
	uv run --quiet python -m dram_per_token.draft_models

draft-texts: all $(MOE) $(SMALLER) $(NEW)-few/build/bin/llama-server $(NEW)-draft/build/bin/llama-server
	uv run --quiet python -m dram_per_token.draft_texts

awake: all $(MOE) $(SMALLER) $(NEW)-awake/build/bin/llama-server $(NEW)-all/build/bin/llama-server \
		build/b13728/moe_steps
	uv run --quiet python -m dram_per_token.awake

# A program that takes chains of steps, and the small tables for them.
build/chain/chain_load: src/chain_load.cpp $(NEW)-chain/build/bin/llama-server
	@mkdir -p build/chain
	clang++ -std=c++17 -O2 -Wall -Wextra -Werror -DCHAINS -o $@ $< -I$(NEW)-chain/include -I$(NEW)-chain/ggml/include \
		-L$(NEW)-chain/build/bin -lllama -lggml -lggml-base -Wl,-rpath,@executable_path/../llama.cpp-b13728-chain/build/bin

TABLES = build/chain/LFM2.5-8B-A1B.gguf build/chain/MiniCPM5-15B-A2.5B.gguf
$(word 1,$(TABLES)): | $(word 1,$(MOE))
$(word 2,$(TABLES)): | $(word 3,$(MOE))
$(TABLES): build/chain/%.gguf: src/word_table.py $(NEW)/build/bin/llama-server build/mlx-lm-env/ready
	@mkdir -p build/chain
	build/mlx-lm-env/bin/python src/word_table.py $(NEW)/build/bin/llama-server build/models/$*/$*-Q4_K_M.gguf $@.part
	mv $@.part $@

chain: all $(MOE) $(SMALLER) $(NEW)-awake/build/bin/llama-server build/b13728/chain_load build/chain/chain_load $(TABLES)
	uv run --quiet python -m dram_per_token.chain

# The same program with fewer stages in a step, and one that compares the probabilities of two versions.
STAGES = $(NEW)-stages/build/bin
build/stages/%: src/%.cpp $(STAGES)/llama-server
	@mkdir -p build/stages
	clang++ -std=c++17 -O2 -Wall -Wextra -Werror -DCHAINS -o $@ $< -I$(NEW)-stages/include -I$(NEW)-stages/ggml/include \
		-L$(STAGES) -lllama -lggml -lggml-base -Wl,-rpath,@executable_path/../llama.cpp-b13728-stages/build/bin

stages: all $(MOE) $(SMALLER) $(NEW)-awake/build/bin/llama-server build/b13728/chain_load build/b13728/logits \
		build/chain/chain_load $(TABLES) build/stages/chain_load build/stages/logits
	uv run --quiet python -m dram_per_token.stages

# The same programs for the version that finds the stages itself, a small model of every kind that llama.cpp knows, in two
# formats, and models with the shape of well-known ones. Some of the small ones do not exist in the second format.
MERGE = $(NEW)-merge
MERGED = $(addprefix build/merged/,chain_load logits random_steps)
$(MERGED): build/merged/%: src/%.cpp $(MERGE)/build/bin/llama-server
	@mkdir -p build/merged
	clang++ -std=c++17 -O2 -Wall -Wextra -Werror -DCHAINS -o $@ $< -I$(MERGE)/include -I$(MERGE)/ggml/include \
		-L$(MERGE)/build/bin -lllama -lggml -lggml-base -Wl,-rpath,@executable_path/../llama.cpp-b13728-merge/build/bin

TINY = build/merged/small
$(TINY)/tools: | $(MERGE)/build/bin/llama-server
	@mkdir -p $(TINY)
	build/cmake-env/bin/cmake --build $(MERGE)/build -j 6 --target test-llama-archs llama-quantize
	touch $@

# one for each seed
$(TINY)/ready-%: | $(TINY)/tools
	mkdir -p $(TINY)/F32-$* $(TINY)/Q4_K_M-$*
	$(MERGE)/build/bin/test-llama-archs -s $* -o $(TINY)/F32-$* > $(TINY)/log-$*.txt 2>&1; true
	for m in $(TINY)/F32-$*/*.gguf; do n=$(TINY)/Q4_K_M-$*/$${m##*/}; \
		$(MERGE)/build/bin/llama-quantize $$m $$n.part Q4_K_M >> $(TINY)/log-$*.txt 2>&1 && mv $$n.part $$n; done; true
	touch $@

SHAPES = $(patsubst %,build/merged/shapes/%.gguf,Llama-3.2-3B Qwen3-4B OLMoE-1B-7B Qwen3-30B-A3B-8-layers)
$(SHAPES): src/shapes.py $(TINY)/ready-1 | $(NEW)/build/bin/llama-server build/mlx-lm-env/ready $(MOE)
	@mkdir -p $(@D)
	build/mlx-lm-env/bin/python src/shapes.py $(NEW) $(TINY)/F32-1 $(firstword $(MOE)) $@.part
	mv $@.part $@

merged: all $(MOE) $(SMALLER) $(NEW)-awake/build/bin/llama-server $(NEW)-draw/build/bin/llama-server build/b13728/chain_load \
		build/b13728/logits build/b13728/random_steps $(TABLES) $(MERGED) $(SHAPES) \
		$(addprefix $(TINY)/ready-,1 3 101 103)
	uv run --quiet python -m dram_per_token.merged

server: all $(MOE) $(NEW)/build/bin/llama-server $(NEW)-server/build/bin/llama-server $(TABLES)
	uv run --quiet python -m dram_per_token.server

draws: all $(MOE) $(NEW)/build/bin/llama-server $(NEW)-draw/build/bin/llama-server $(TABLES)
	uv run --quiet python -m dram_per_token.draws

asleep: all $(MOE) $(NEW)-asleep/build/bin/llama-server $(TABLES)
	uv run --quiet python -m dram_per_token.asleep

reads: all $(MOE) $(NEW)/build/bin/llama-server $(NEW)-draw/build/bin/llama-server $(TABLES)
	uv run --quiet python -m dram_per_token.reads

# The fastest server, with the settings from the model card. Its API is the one of llama-server.
MODEL = LFM2.5-8B-A1B
CONTEXT = 8192
PORT = 8080
SAMPLING_LFM2.5-8B-A1B = --temp 0.2 --top-k 80 --repeat-penalty 1.05
SAMPLING_MiniCPM5-15B-A2.5B = --temp 1.0 --top-p 0.95 --min-p 0
serve: $(MERGE)/build/bin/llama-server build/models/$(MODEL)/$(MODEL)-Q4_K_M.gguf build/chain/$(MODEL).gguf
	GGML_METAL_WAIT_AWAKE=1 GGML_METAL_STAGES=1 $< -m $(word 2,$^) --chain 8 --chain-table $(word 3,$^) \
		-ngl 99 -c $(CONTEXT) --port $(PORT) $(SAMPLING_$(MODEL))

gpu-costs: all
	uv run --quiet python -m dram_per_token.gpu_costs

trace: all $(LLAMA) $(OURS) $(MOE)
	uv run --quiet python -m dram_per_token.trace

energy: all build/mlx-lm-env/ready $(LARGE) $(SMALL)
	uv run --quiet python -m dram_per_token.energy

scatter: all
	uv run --quiet python -m dram_per_token.scatter

units: all
	uv run --quiet python -m dram_per_token.units

banks: all
	uv run --quiet python -m dram_per_token.banks

page: all
	uv run --quiet python -m dram_per_token.page

row-mates: all
	uv run --quiet python -m dram_per_token.row_mates

whole-rows: all
	uv run --quiet python -m dram_per_token.whole_rows

channels: all
	uv run --quiet python -m dram_per_token.channels

page-table: all
	uv run --quiet python -m dram_per_token.page_table

page-units: all
	uv run --quiet python -m dram_per_token.page_units

neighbours: all
	uv run --quiet python -m dram_per_token.neighbours

blocks: all
	uv run --quiet python -m dram_per_token.blocks

sensor: all
	uv run --quiet python -m dram_per_token.sensor

# Records what assets/animation.py draws.
race: all build/mlx-lm-env/ready $(LARGE) $(SMALL)
	uv run --quiet python -m dram_per_token.race

locality: all build/mlx-lm-env/ready $(LARGE) $(SMALL) $(LLAMA) $(MOE)
	uv run --quiet python -m dram_per_token.locality

# Measures the steps of your own script; see examples/.
profile-example: all build/mlx-lm-env/ready
	uv run --quiet python -m dram_per_token.profile examples/quantized_matmul.py

clean:
	rm -rf build
