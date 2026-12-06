#include "server-telemetry.h"

#include "../../src/llama-ext.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <numeric>
#include <string>
#include <vector>

namespace {

constexpr int64_t kWindowMs      = 60 * 1000;
constexpr int32_t kWindowSeconds = 60;

int64_t now_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
}

std::string meta_val(const llama_model * model, const char * key) {
    std::vector<char> buf(32768, '\0');
    if (llama_model_meta_val_str(model, key, buf.data(), buf.size()) < 0) {
        return {};
    }
    return std::string(buf.data());
}

} // namespace

void server_routing_telemetry::init(const llama_model * model, int32_t ctx) {
    std::lock_guard<std::mutex> lock(mutex);

    enabled        = true;
    n_layer_target = llama_model_n_layer(model);
    n_layer_nextn  = llama_model_n_layer_nextn(model);
    n_layer        = n_layer_target + n_layer_nextn;
    n_expert       = llama_model_n_expert(model);
    n_ctx          = ctx;
    n_ctx_train    = llama_model_n_ctx_train(model);

    if (n_layer <= 0) {
        enabled = false;
        return;
    }
    if (n_expert < 0) {
        n_expert = 0;
    }
    if (n_expert == 0) {
        enabled = false;
    }

    n_expert_used = 0;

    heat.assign(n_layer, std::vector<float>(std::max(0, n_expert), 0.0f));
    last_top.assign(n_layer, {});

    seq            = 0;
    last_update_ms = 0;
    context_tokens = 0;
    last_n_tokens  = 0;
    last_prompt    = false;

    build_meta_locked(model, ctx);
}

void server_routing_telemetry::reset() {
    std::lock_guard<std::mutex> lock(mutex);
    enabled        = false;
    n_layer        = 0;
    n_layer_target = 0;
    n_layer_nextn  = 0;
    n_expert       = 0;
    n_expert_used  = 0;
    n_ctx          = 0;
    n_ctx_train    = 0;
    seq            = 0;
    last_update_ms = 0;
    context_tokens = 0;
    last_n_tokens  = 0;
    last_prompt    = false;
    heat.clear();
    last_top.clear();
    meta_json = common_json::object();
}

void server_routing_telemetry::build_meta_locked(const llama_model * model, int32_t ctx) {
    const std::string arch = meta_val(model, "general.architecture");
    const std::string name = meta_val(model, "general.name");

    common_json layers = common_json::array();
    for (int32_t il = 0; il < n_layer; ++il) {
        const bool mtp       = il >= n_layer_target;
        const bool recurrent = !mtp && llama_model_layer_is_recurrent(model, il);
        const bool attention = !mtp && !recurrent;
        const bool ple       = llama_model_layer_is_ple(model, il);
        const char * type    = mtp ? "mtp" : (recurrent ? "ssm" : "attention");

        layers.push_back(common_json{
            {"id",              il},
            {"type",            type},
            {"attention",       attention},
            {"mtp",             mtp},
            {"ple",             ple},
        });
    }

    meta_json = common_json{
        {"arch",               arch},
        {"name",               name},
        {"n_layer",            n_layer},
        {"n_layer_target",     n_layer_target},
        {"n_layer_nextn",      n_layer_nextn},
        {"n_expert",           n_expert},
        {"n_expert_used",      n_expert_used},
        {"n_ctx",              ctx},
        {"n_ctx_train",        n_ctx_train},
        {"layers",             layers},
    };
}

void server_routing_telemetry::capture(llama_context * ctx, bool prompt) {
    std::lock_guard<std::mutex> lock(mutex);

    if (!enabled || ctx == nullptr || n_layer <= 0 || n_expert <= 0) {
        return;
    }

    const int64_t now = now_ms();

    double factor = 0.0;
    if (last_update_ms > 0 && now > last_update_ms) {
        factor = std::exp(-(double) (now - last_update_ms) / (double) kWindowMs);
        factor = std::min(1.0, std::max(0.0, factor));
    }

    std::vector<int32_t> ids(8192, 0);
    std::vector<float>   dist((size_t) n_expert, 0.0f);

    bool    any       = false;
    int32_t max_nt    = 0;

    for (int32_t il = 0; il < n_layer; ++il) {
        int32_t nt = 0;
        int32_t nu = 0;

        int32_t ret = llama_get_moe_topk(ctx, il, ids.data(), (int32_t) ids.size(), &nt, &nu);
        while (ret == -2 && ids.size() < (size_t) 8 * 1024 * 1024) {
            ids.resize(ids.size() * 2);
            ret = llama_get_moe_topk(ctx, il, ids.data(), (int32_t) ids.size(), &nt, &nu);
        }
        if (ret <= 0 || nt <= 0 || nu <= 0) {
            continue;
        }

        any    = true;
        max_nt = std::max(max_nt, nt);

        if (n_expert_used == 0 && nu > 0) {
            n_expert_used = nu;
            meta_json["n_expert_used"] = n_expert_used;
        }

        std::fill(dist.begin(), dist.end(), 0.0f);

        for (int32_t t = 0; t < nt; ++t) {
            const int32_t base = t * nu;
            for (int32_t k = 0; k < nu; ++k) {
                const int32_t e = ids[(size_t) base + k];
                if (e >= 0 && e < n_expert) {
                    dist[(size_t) e] += 1.0f;
                }
            }
        }

        const float total = (float) nt * (float) nu;
        if (total <= 0.0f) {
            continue;
        }
        for (float & v : dist) {
            v /= total;
        }

        // Time-based exponential decay, then blend in the current batch distribution.
        for (int32_t e = 0; e < n_expert; ++e) {
            heat[(size_t) il][(size_t) e] =
                (float) (heat[(size_t) il][(size_t) e] * factor + dist[(size_t) e] * (1.0 - factor));
        }

        // Keep the router order for a single token; aggregate by frequency for a prefill batch.
        last_top[(size_t) il].assign((size_t) nu, -1);
        if (nt == 1) {
            for (int32_t k = 0; k < nu; ++k) {
                last_top[(size_t) il][(size_t) k] = ids[(size_t) k];
            }
        } else {
            std::vector<int32_t> order((size_t) n_expert);
            std::iota(order.begin(), order.end(), 0);
            const int32_t n = std::min(nu, n_expert);
            std::partial_sort(order.begin(), order.begin() + n, order.end(),
                    [&](int32_t a, int32_t b) { return dist[(size_t) a] > dist[(size_t) b]; });
            for (int32_t k = 0; k < n; ++k) {
                last_top[(size_t) il][(size_t) k] = order[(size_t) k];
            }
        }
    }

    if (!any) {
        return;
    }

    const llama_memory_t mem = llama_get_memory(ctx);
    if (mem != nullptr) {
        const llama_pos pos = llama_memory_seq_pos_max(mem, 0);
        if (pos >= 0 && pos < INT32_MAX) {
            context_tokens = (int32_t) (pos + 1);
        }
    }

    last_n_tokens  = max_nt;
    last_prompt    = prompt;
    last_update_ms = now;
    ++seq;
}

common_json server_routing_telemetry::snapshot() {
    std::lock_guard<std::mutex> lock(mutex);

    common_json j = common_json::object();
    j["enabled"]        = enabled;
    j["seq"]            = seq;
    j["timestamp_ms"]    = now_ms();
    j["window_seconds"] = kWindowSeconds;
    j["context_tokens"] = context_tokens;
    j["meta"]           = meta_json;

    double factor = 1.0;
    if (last_update_ms > 0) {
        const int64_t now = now_ms();
        if (now > last_update_ms) {
            factor = std::exp(-(double) (now - last_update_ms) / (double) kWindowMs);
        }
        factor = std::min(1.0, std::max(0.0, factor));
    } else {
        factor = 0.0;
    }

    common_json heat_json = common_json::array();
    for (int32_t il = 0; il < n_layer; ++il) {
        common_json row = common_json::array();
        for (int32_t e = 0; e < n_expert; ++e) {
            const double p = (double) heat[(size_t) il][(size_t) e] * factor;
            const int value = (int) std::lround(std::min(1.0, std::max(0.0, p)) * 1000.0);
            row.push_back(value);
        }
        heat_json.push_back(std::move(row));
    }

    common_json top_json = common_json::array();
    for (const auto & layer : last_top) {
        common_json row = common_json::array();
        for (int32_t e : layer) {
            row.push_back(e);
        }
        top_json.push_back(std::move(row));
    }

    j["last"] = common_json{
        {"prompt",   last_prompt},
        {"n_tokens", last_n_tokens},
        {"top",      top_json},
    };
    j["heat"] = std::move(heat_json);

    return j;
}
