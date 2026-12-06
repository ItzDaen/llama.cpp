# MoE routing telemetry

This branch adds optional, read-only telemetry for the expert routing of
Mixture-of-Experts (MoE) models. It exposes the top-k expert ids selected by
the router for the most recent graph through `GET /telemetry`.

The feature is disabled by default. When disabled, it does not change the
graph, the kernels or the model output.

## Build

Build `llama-server` as usual:

```bash
cmake -B build -DLLAMA_BUILD_SERVER=ON
cmake --build build -j
```

The feature has been validated with CPU-only and Vulkan hybrid
configurations. The telemetry code is backend-agnostic: it copies each layer's
top-k tensor to the host after the graph has been synchronized.

## Usage

```bash
./build/bin/llama-server \
    -m model.gguf \
    --routing-telemetry \
    --routing-telemetry-stride 2
```

Options:

| Option | Description |
|---|---|
| `--routing-telemetry` | Enable `GET /telemetry`. |
| `--routing-telemetry-stride N` | Sample one decode step out of every `N`. Batches without output (normally prefill) are always sampled. Default: `1`. |

Environment variables:

- `LLAMA_ARG_ROUTING_TELEMETRY`
- `LLAMA_ARG_ROUTING_TELEMETRY_STRIDE`

## API

### `GET /telemetry`

The endpoint follows the server authentication settings: when `--api-key` is
set, include the same `Authorization` header as for the other endpoints. It
returns a JSON object with the current state:

```json
{
  "enabled": true,
  "seq": 12,
  "timestamp_ms": 1760000000000,
  "window_seconds": 60,
  "context_tokens": 4096,
  "meta": {
    "arch": "model-architecture",
    "name": "model name",
    "n_layer": 41,
    "n_layer_target": 40,
    "n_layer_nextn": 1,
    "n_expert": 256,
    "n_expert_used": 8,
    "n_ctx": 131072,
    "n_ctx_train": 131072,
    "layers": [
      {"id": 0, "type": "attention", "attention": true, "mtp": false, "ple": false}
    ]
  },
  "last": {
    "prompt": false,
    "n_tokens": 8,
    "top": [[1, 5, 9, 12, 33, 41, 77, 90]]
  },
  "heat": [[0, 12, 0, 7, 3, 0, 0, 1]]
}
```

Fields:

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
| `meta.layers` | Per-layer architecture flags: `type` (`attention`, `ssm` or `mtp`), `attention`, `mtp`, `ple`. |
| `last.prompt` | `true` when the last captured batch did not produce output, which normally means a prompt/prefill batch. |
| `last.n_tokens` | Number of tokens in the last captured batch (maximum across layers with routing data). |
| `last.top` | Top-k expert ids for the last batch, one row per layer. Layers without routing data are empty; `-1` may appear in a multi-token row when a layer exposes more top-k entries than the model's expert count. Multi-token batches are aggregated by frequency. |
| `heat` | Exponentially weighted expert frequency with a 60-second time constant, scaled to `0..1000` per row. |

`n_expert_used` can be `0` before the first captured batch.

### `/slots`

When built from this branch, the existing `/slots` response also includes:

| Field | Meaning |
|---|---|
| `n_prompt_tokens_total` | Full prompt length of the current task. |

`n_prompt_tokens` is the slot history and grows while the prompt is being
evaluated, so it cannot be used as the total prompt length. The new field is
stable for the duration of the task.

## Implementation notes

- `llama_context_params.moe_telemetry` enables capture.
- The selected-experts tensor (`ffn_moe_topk`) is marked as a graph output and
  kept alive until the next graph rebuild.
- When telemetry is enabled, the tensor is made contiguous with `ggml_cont`
  so it can be copied to the host in one operation.
- The server copies the tensor after `llama_synchronize()`. Prompt batches
  that do not produce output are synchronized before capture; decode batches
  are already synchronized for sampling.
- The aggregation keeps a per-layer exponential moving average with a
  60-second time constant and the top-k ids of the last captured batch.
- Only the last graph is available. The feature does not keep a history of
  routing decisions.

## Reference test bench

The feature was validated with a MoE model on the following machine:

| Component | Detail |
|---|---|
| CPU | AMD Ryzen 7 3800X, 8 cores / 16 threads, 3.9 GHz base, up to ~4.7 GHz boost |
| RAM | 32 GiB DDR4-3200 (2 × 16 GiB, 31 GiB usable) |
| GPU | AMD Radeon RX 6600 XT, 8 GB GDDR6, Mesa RADV 26.3.1 |
| OS | CachyOS, kernel 7.3.7 |
| Model | Qwen4-35B-A3B, UD-IQ2_XXS GGUF, 128K context |
| Profiles | hybrid (Vulkan + CPU experts) and CPU-only |

Qwen4 is used only as a validation model. The telemetry code is model-agnostic:
it relies on the MoE top-k tensor that llama.cpp already builds and on the MoE
metadata exposed by the model. The branch adds no UI; consumers read the JSON
endpoint directly.

## Overhead

Telemetry is disabled by default and adds no graph work in that mode. When
enabled it adds:

- one host copy per sampled layer with routing data;
- a graph output for each MoE layer;
- a `ggml_cont` operation for the top-k tensor of each MoE layer;
- a synchronization for prompt batches that do not request output;
- the top-k tensor of each MoE layer kept alive until the next graph rebuild.

`--routing-telemetry-stride 2` halves the number of sampled decode steps and is
a reasonable default for interactive use. Measure on the target hardware before
enabling stride `1` for long runs.

## Limitations

- Only MoE models produce routing data. Dense models return `enabled: false`.
- The top-k tensor is expected to be `I32` and contiguous. If a model or
  backend cannot provide it, the layer is skipped.
- Nextn/MTP contexts are not sampled; only the target context is captured.
- The API is intended for diagnostics and tuning. It is not a stable
  production metrics endpoint.

## License

The changes are distributed under the same license as llama.cpp (MIT).
