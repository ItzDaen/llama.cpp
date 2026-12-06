# llama.cpp

> **Fork note:** this fork adds opt-in MoE routing telemetry. It exposes the
> top-k experts selected by each layer through `GET /telemetry`, so you can
> diagnose routing and tune expert offload (`--n-cpu-moe`), MoE cache and
> 2/4-bit inference on limited VRAM/RAM. It adds no graph work when disabled
> and does not change model quality. When enabled, the routing data helps you
> find a faster configuration, while the telemetry path itself adds overhead.
> See [docs/moe-routing-telemetry.md](docs/moe-routing-telemetry.md).

![llama.cpp](https://raw.githubusercontent.com/ggml-org/llama-brand/refs/heads/master/logo/svg/cover/llama-cpp/cover-llama-cpp-dark.svg)

<div align="center">

<b>LLM inference in C/C++</b>

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Release](https://img.shields.io/github/v/release/ggml-org/llama.cpp?color=brightgreen)](https://github.com/ggml-org/llama.cpp/releases?q=tag:v1)
[![Nightly](https://img.shields.io/github/v/release/ggml-org/llama.cpp?label=nightly&filter=b*&color=orange)](https://github.com/ggml-org/llama.cpp/releases?q=b)
[![Server](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/server.yml?label=Server)](https://github.com/ggml-org/llama.cpp/actions/workflows/server.yml)
[![Docker](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/docker.yml?label=Docker)](https://github.com/ggml-org/llama.cpp/actions/workflows/docker.yml)
[![Winget](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/winget.yml?label=Winget)](https://github.com/ggml-org/llama.cpp/actions/workflows/winget.yml)

[v1.0.0](https://huggingface.co/blog/ggml-org/llama-cpp-v1) / [ggml](https://github.com/ggml-org/ggml) / [ops](https://github.com/ggml-org/llama.cpp/blob/master/docs/ops.md) / [maintainer PRs](https://github.com/ggml-org/llama.cpp/pulls?q=is%3Apr%20is%3Aopen%20draft%3AFalse%20(author%3Asanmai%20OR%20author%3Argerganov%20OR%20author%3AKitaitiMakoto%20OR%20author%3Adanbev%20OR%20author%3Aaldehir%20OR%20author%3Amax-krasnyansky%20OR%20author%3ACISC%20OR%20author%3Aggerganov%20OR%20author%3Aam17an%20OR%20author%3Ajhen0409%20OR%20author%3Abartowski1182%20OR%20author%3Anikwen%20OR%20author%3Ahipudding%20OR%20author%3Aravi9%20OR%20author%3AServeurpersoCom%20OR%20author%3Athelittlefireman%20OR%20author%3Apwilkin%20OR%20author%3Areeselevine%20OR%20author%3Angxson%20OR%20author%3Ajeffbolznv%20OR%20author%3Amarty1885%20OR%20author%3A0cc4m%20OR%20author%3ATitaniumtown%20OR%20author%3Aangt%20OR%20author%3AIMbackK%20OR%20author%3Aarthw%20OR%20author%3AJohannesGaessler%20OR%20author%3AORippler%20OR%20author%3Aruixiang63%20OR%20author%3Axctan%20OR%20author%3AmasterFoad%20OR%20author%3Aallozaur%20OR%20author%3AAndreas-Krebbel%20OR%20author%3Ayomaytk%20OR%20author%3Aaendk%20OR%20author%3Awine99%20OR%20author%3Agaugarg-nv%20OR%20author%3Ataronaeo%20OR%20author%3Aforforever73%20OR%20author%3Achaxu01%20OR%20author%3Alhez%20OR%20author%3AAlekseiNikiforovIBM%20OR%20author%3Anetrunnereve%20OR%20author%3Afairydreaming%20OR%20author%3Aynankani)%20sort%3Aupdated-desc) / [dev stats](https://github.com/ggml-org/llama.cpp-dev) / [lib llama API](https://github.com/ggml-org/llama.cpp/issues/9289) / [llama-server REST API](https://github.com/ggml-org/llama.cpp/issues/9291)

</div>

## About this fork: MoE routing telemetry

This fork adds optional, read-only telemetry for the expert routing of
Mixture-of-Experts (MoE) models. It answers a question that llama.cpp does not
normally expose: **which experts is the router selecting, layer by layer, while
the model is running?**

The feature is useful when a MoE model does not fit comfortably in VRAM and
you need to decide how to split experts between GPU and CPU, how large the MoE
cache should be, or whether a low-bit quantization routes differently from the
original model. It does not modify the model weights, the quantization or the
generated text; when enabled, it only adds a contiguous copy of the router's
top-k tensor and reads it on the host. It is disabled by default.

### Why use it

- **See the router at work.** Inspect the top-k experts selected by every MoE
  layer, not just aggregate tokens/s.
- **Find hot experts and layers.** The 60-second EMA heatmap shows where
  routing is concentrated.
- **Tune hybrid inference with data.** Use the routing map together with
  `--n-cpu-moe`, MoE cache size and your GPU/CPU split to help find a faster
  configuration for your hardware.
- **Compare configurations.** Run the same prompt with different quants,
  context sizes or offload settings and compare the JSON output.
- **Build your own tools.** The endpoint is plain JSON; use it from scripts,
  notebooks or a visualization you control.

### What it does not do

- It does not make 2/4-bit models more accurate.
- The telemetry itself does not make inference faster or use less VRAM; it
  gives you data to tune those.
- It does not report where an expert is stored or whether it hit the MoE cache.
  It reports which experts were selected; combine that with your offload map.
- It is not a stable production metrics API. Use `/metrics` for that.
- It does not ship a UI. The fork exposes data; visualization is up to you.

### Build

```bash
cmake -B build -DLLAMA_BUILD_SERVER=ON
cmake --build build -j
```

For Vulkan:

```bash
cmake -B build-vulkan -DGGML_VULKAN=ON -DLLAMA_BUILD_SERVER=ON
cmake --build build-vulkan -j
```

The telemetry code is backend-agnostic and has been validated with CPU-only
and Vulkan hybrid configurations. It copies each layer's top-k tensor to the
host after the graph has been synchronized.

### Quick start with Qwen4-35B-A3B

The reference model for this fork is **Qwen4-35B-A3B** at **UD-IQ2_XXS** with a
**128K** runtime context. The examples below use that model, but the code is
model-agnostic.

Hybrid example (Vulkan + CPU experts; tune `--n-cpu-moe` for your VRAM):

```bash
./build-vulkan/bin/llama-server \
    -m /path/to/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf \
    -c 131072 \
    -ngl 99 \
    --n-cpu-moe 36 \
    --routing-telemetry \
    --routing-telemetry-stride 2
```

CPU-only example:

```bash
./build/bin/llama-server \
    -m /path/to/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf \
    -c 131072 \
    -t 8 \
    --routing-telemetry \
    --routing-telemetry-stride 2
```

The model is split into two GGUF shards; pass the first shard and llama.cpp
loads the rest automatically.

### The Qwen4-35B-A3B reference layout

| Property | Value |
|---|---|
| Architecture | `qwen4exp` |
| Layers | 41 total: 40 target + 1 MTP |
| Trunk | 30 recurrent (`ssm`) + 10 full-attention |
| Full-attention layers | 3, 7, 11, 15, 19, 23, 27, 31, 35, 39 |
| PLE layer | 1 |
| MTP layer | 40 |
| Routed experts per layer | 256 |
| Experts selected per token | 8 |
| Runtime context | 131,072 |
| Training context | 1,048,576 |
| Reference quant | UD-IQ2_XXS |

The MTP layer is listed in `meta.layers` but is not sampled: only the target
context is captured. Its row in `last.top` is therefore empty.

### Reading `/telemetry`

The endpoint returns a JSON snapshot. This is a real, trimmed sample from the
reference model after a short prompt; the `jq` filter keeps only a few
representative layers and the first 16 heat values. The examples assume a
local server without `--api-key`; if API keys are enabled, send the same
`Authorization: Bearer ...` header used for the other endpoints.

```bash
SERVER=http://127.0.0.1:8080
curl -s "$SERVER/telemetry" | jq '{
  enabled, seq, window_seconds, context_tokens,
  meta: {
    arch: .meta.arch, name: .meta.name,
    n_layer: .meta.n_layer, n_layer_target: .meta.n_layer_target,
    n_layer_nextn: .meta.n_layer_nextn,
    n_expert: .meta.n_expert, n_expert_used: .meta.n_expert_used,
    n_ctx: .meta.n_ctx, n_ctx_train: .meta.n_ctx_train
  },
  last: {
    prompt: .last.prompt, n_tokens: .last.n_tokens,
    top: [.last.top[0], .last.top[3], .last.top[39], .last.top[40]]
  },
  heat: [.heat[0][0:16]]
}'
```

```json
{
  "enabled": true,
  "seq": 3,
  "window_seconds": 60,
  "context_tokens": 23,
  "meta": {
    "arch": "qwen4exp",
    "name": "Qwen4-35B-A3B",
    "n_layer": 41,
    "n_layer_target": 40,
    "n_layer_nextn": 1,
    "n_expert": 256,
    "n_expert_used": 8,
    "n_ctx": 131072,
    "n_ctx_train": 1048576
  },
  "last": {
    "prompt": false,
    "n_tokens": 3,
    "top": [
      [208, 188, 74, 77, 50, 76, 21, 79],
      [7, 111, 131, 222, 205, 149, 145, 90],
      [204, 74, 105, 11, 3, 86, 70, 103],
      []
    ]
  },
  "heat": [[19, 0, 9, 0, 0, 9, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]]
}
```

The four rows in `last.top` correspond to layers 0, 3, 39 and 40; both
`last.top` and `heat` contain 41 rows. The `heat` array above is the first 16
of 256 values for layer 0; the full row has 256 entries scaled to `0..1000`.

To see the layer flags for the same model:

```bash
curl -s "$SERVER/telemetry" | jq -c '.meta.layers[0, 1, 3, 39, 40]'
```

```json
{"id":0,"type":"ssm","attention":false,"mtp":false,"ple":false}
{"id":1,"type":"ssm","attention":false,"mtp":false,"ple":true}
{"id":3,"type":"attention","attention":true,"mtp":false,"ple":false}
{"id":39,"type":"attention","attention":true,"mtp":false,"ple":false}
{"id":40,"type":"mtp","attention":false,"mtp":true,"ple":false}
```

### Field reference

| Field | Meaning |
|---|---|
| `enabled` | `true` when the model has MoE experts and telemetry is active. |
| `seq` | Monotonic counter of captured batches. |
| `timestamp_ms` | Server time when the snapshot was produced. |
| `window_seconds` | Time constant of the exponential moving average. |
| `context_tokens` | Number of context positions in use for sequence 0 (highest position + 1). |
| `meta.arch` / `meta.name` | Values from the GGUF metadata. |
| `meta.n_layer` | Target layers plus nextn/MTP layers. |
| `meta.n_layer_target` | Number of target-model layers. |
| `meta.n_layer_nextn` | Number of nextn/MTP layers. |
| `meta.n_expert` | Number of routed experts per MoE layer. |
| `meta.n_expert_used` | Number of experts selected per token, learned from the first captured batch. |
| `meta.n_ctx` / `meta.n_ctx_train` | Runtime context and training context. |
| `meta.layers` | Per-layer flags: `type` (`ssm`, `attention` or `mtp`), `attention`, `mtp`, `ple`. |
| `last.prompt` | `true` when the last captured batch did not produce output, which normally means a prompt/prefill batch. |
| `last.n_tokens` | Number of tokens in the last captured batch (maximum across layers with routing data). |
| `last.top` | Top-k expert ids for the last batch, one row per layer. Layers without routing data are empty; `-1` can appear in a multi-token row when a layer exposes more top-k entries than the model's expert count. Multi-token batches are aggregated by frequency. |
| `heat` | Exponentially weighted expert frequency with a 60-second time constant, scaled to `0..1000` per row. |

`n_expert_used` can be `0` before the first captured batch.

### What to look for

**Hot experts.** This prints the five most frequently selected experts in
layer 0 over the current window:

```bash
curl -s "$SERVER/telemetry" | jq -r '
  .heat[0]
  | to_entries
  | sort_by(-.value)
  | .[:5]
  | .[] | "expert \(.key): \(.value)"'
```

Replace `0` with another layer index to inspect the rest of the model.

**Per-layer routing.** This prints the last top-k for every layer that has
routing data (the MTP layer is skipped because its row is empty):

```bash
curl -s "$SERVER/telemetry" | jq -r '
  .last.top
  | to_entries[]
  | select(.value | length > 0)
  | "layer \(.key): \(.value | join(", "))"'
```

**Prompt vs decode.** `last.prompt` is `true` when the last captured batch did
not produce output, which normally means a prefill batch. For a single-token
batch, `last.top` keeps the router order for that token. For a multi-token
batch, including prefill and speculative verification, the ids are aggregated
by frequency.

**Quant comparison.** Run the same prompt with two quants and save the JSON:

```bash
curl -s "$SERVER/telemetry" > iq2.json
# restart with another quant, same prompt
curl -s "$SERVER/telemetry" > q4.json
```

Compare `heat` and `last.top`. Small routing differences are expected because
the router weights are quantized too; the telemetry makes them visible.

**Offload tuning.** Routing tells you *which* experts are selected, not *where*
they are stored. Use the heatmap to find hot layers and experts, then combine it
with your `--n-cpu-moe` setting and the server logs to decide what to keep on
the GPU. Changing `--n-cpu-moe` changes where experts are computed, not the
routing function; small numerical differences between backends can still change
individual ids.

### How it works

1. The MoE router already computes the selected experts in `build_moe_ffn`.
2. When `moe_telemetry` is enabled, the top-k tensor is made contiguous and
   marked as a graph output.
3. After the graph is synchronized, `llama_get_moe_topk()` copies the ids to
   the host.
4. The server keeps the top-k of the last batch and a per-layer 60-second
   exponential moving average.
5. `GET /telemetry` returns the snapshot; `/slots` also exposes
   `n_prompt_tokens_total`.

Telemetry is disabled by default. When disabled, it does not change the graph,
the kernels or the model output.

### Overhead

When enabled, each sampled batch adds:

- one host copy per sampled layer with routing data;
- a graph output for each MoE layer;
- a `ggml_cont` operation for the top-k tensor of each MoE layer;
- a synchronization for prompt batches that do not request output;
- the top-k tensor of each MoE layer kept alive until the next graph rebuild.

`--routing-telemetry-stride 2` halves the number of sampled decode steps and is
a reasonable default for interactive use. Measure on your hardware before using
stride `1` for long runs.

### Reference test bench

| Component | Detail |
|---|---|
| CPU | AMD Ryzen 7 3800X, 8 cores / 16 threads, 3.9 GHz base, up to ~4.7 GHz boost |
| RAM | 32 GiB DDR4-3200 (2 × 16 GiB, 31 GiB usable) |
| GPU | AMD Radeon RX 6600 XT, 8 GB GDDR6, Mesa RADV 26.3.1 |
| OS | CachyOS, kernel 7.3.7 |
| Model | Qwen4-35B-A3B, UD-IQ2_XXS GGUF, 128K context |
| Profiles | hybrid (Vulkan + CPU experts) and CPU-only |

The feature was validated on this machine with the model above. Qwen4 is used
only as a reference workload. The telemetry code is model-agnostic: it relies
on the MoE top-k tensor that llama.cpp already builds and on the MoE metadata
exposed by the model.

### Limitations

- Only MoE models produce routing data. Dense models return `enabled: false`.
- The top-k tensor is expected to be `I32` and contiguous. If a model or
  backend cannot provide it, the layer is skipped.
- Nextn/MTP contexts are not sampled; only the target context is captured.
- The API is intended for diagnostics and tuning. It is not a stable
  production metrics endpoint.
- The public API adds a field and new functions; downstream users of the
  library must rebuild.
- This branch is based on upstream `489b7443e` (b13013). Rebase it if you need
  the latest `master`.

### Documentation

- [docs/moe-routing-telemetry.md](docs/moe-routing-telemetry.md) — endpoint
  schema, build flags, implementation notes and limitations.
- [tools/server/README.md](tools/server/README.md) — upstream server
  documentation.

### License

The changes are distributed under the same license as llama.cpp (MIT).

---

> The sections below are the upstream `llama.cpp` README, kept for reference.

---

## Description

The main goal of `llama.cpp` is to enable LLM (and MLLM) inference with minimal setup and state-of-the-art performance on a wide range of hardware - locally and in the cloud.

The `llama.cpp` project is built on top of the [ggml](https://github.com/ggml-org/ggml) library.

## Quick start

A few options to get `llama.cpp` installed on your machine:

```bash
# curl
curl -LsSf https://llama.app/install.sh | sh

# powershell
irm https://llama.app/install.ps1 | iex
```

- Visit https://llama.app and follow the instructions
- Run with Docker - see our [Docker documentation](docs/docker.md)
- Download pre-built binaries from the [releases page](https://github.com/ggml-org/llama.cpp/releases)
- Build from source by cloning this repository - check out [our build guide](docs/build.md)

Once installed:

```sh
# Download and run a model directly from Hugging Face
llama cli -hf ggml-org/Qwen3.5-0.8B-GGUF

# Launch OpenAI-compatible API server
llama serve -hf ggml-org/Qwen3.5-0.8B-GGUF
```

<table align="center">
    <tr>
        <td align="center" width=50%>
            <img width="1310" height="888" alt="VLM session with `llama cli`" src="https://github.com/user-attachments/assets/88726b48-1713-48aa-a525-95a02e78afc4" />
            <i>VLM session with <b>llama cli</b></i>
        </td>
        <td align="center">
            <img width="1392" height="958" alt="Llama Chat, the built-in chat app, against `llama serve` running Qwen 3.6" src="https://github.com/user-attachments/assets/b402f972-2e32-4def-8771-8d849f08cf2e" />
            <i>Llama Chat, the built-in chat app, against <b>llama serve</b></i>
        </td>
    </tr>
<table>

## Documentation

#### Tools

- [cli](tools/cli/README.md)
- [completion](tools/completion/README.md)
- [server](tools/server/README.md)
- [Text-to-speech (TTS) models](docs/multimodal/tts.md)
- [GBNF grammars](grammars/README.md)

#### Development

- [How to build](docs/build.md)
- [Running on Docker](docs/docker.md)
- [Build on Android](docs/android.md)
- [Multi-GPU usage](docs/multi-gpu.md)
- [MoE routing telemetry](docs/moe-routing-telemetry.md)
- [Performance troubleshooting](docs/development/token_generation_performance_tips.md)
- [GGML tips & tricks](https://github.com/ggml-org/llama.cpp/wiki/GGML-Tips-&-Tricks)
- [XCFramework](docs/xcframework.md)
- [Completions](docs/completions.md)
- [Models](docs/models.md)
- [Release process](docs/release.md)

## Contributing

- Contributors can open PRs
- Collaborators will be invited based on contributions
- Maintainers can push to branches in the `llama.cpp` repo and merge PRs into the `master` branch
- Any help with managing issues, PRs and projects is very appreciated!
- Read the [CONTRIBUTING.md](CONTRIBUTING.md) for more information

## Acknowledgements

- [yhirose/cpp-httplib](https://github.com/yhirose/cpp-httplib) - Single-header HTTP server, used by `llama-server` - MIT license
- [nothings/stb](https://github.com/nothings/stb) - Single-header image format decoder, used by multimodal subsystem - Public domain
- [nlohmann/json](https://github.com/nlohmann/json) - Single-header JSON library, used by various tools/examples - MIT License
- [mackron/miniaudio](https://github.com/mackron/miniaudio) - Single-header audio format decoder, used by multimodal subsystem - Public domain
- [sheredom/subprocess.h](https://github.com/sheredom/subprocess.h) - Single-header process launching solution for C and C++ - Public domain
