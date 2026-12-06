#pragma once

#include "json.h"

#include "llama.h"

#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

// Aggregates the real MoE top-k routing of the last decoded graph and exposes
// a 60-second exponentially weighted view through GET /telemetry.
struct server_routing_telemetry {
    server_routing_telemetry() = default;

    void init(const llama_model * model, int32_t n_ctx);
    void reset();

    // Called on the server main thread after llama_process() + llama_synchronize().
    void capture(llama_context * ctx, bool prompt);

    // Thread-safe snapshot for GET /telemetry.
    common_json snapshot();

private:
    void build_meta_locked(const llama_model * model, int32_t n_ctx);

    mutable std::mutex mutex;

    bool     enabled       = false;
    int32_t  n_layer       = 0;
    int32_t  n_layer_target = 0;
    int32_t  n_layer_nextn = 0;
    int32_t  n_expert      = 0;
    int32_t  n_expert_used = 0;
    int32_t  n_ctx         = 0;
    int32_t  n_ctx_train   = 0;

    uint64_t seq             = 0;
    int64_t  last_update_ms  = 0;
    int32_t  context_tokens  = 0;
    int32_t  last_n_tokens   = 0;
    bool     last_prompt     = false;

    // [n_layer][n_expert], routing frequency share over the telemetry window
    std::vector<std::vector<float>> heat;

    // [n_layer][n_expert_used], top experts of the last batch
    std::vector<std::vector<int32_t>> last_top;

    common_json meta_json = common_json::object();
};
