// RVC-Train-GGML - traincpp v0.5 多缓冲回归自检实现（src/train/multiseg_selftest.cpp）
//
// 门：同一训练配置在"单段"与"强制小段（多段）"两种分配形态下，N 步 6 项 loss、逐参数
// CRC32、optim step 与 RNG 必须逐位一致；且强制小段时图缓冲总量必须真的超过单段上限
// （否则本自检没有覆盖到多段路径，按失败处理）。
//
// 说明：traincpp v0.5 的分配接口签名不变，多段对调用方透明的部分由库负责；集成侧需要
// 保证的只是"不依赖单块连续内存"（本仓库只用 tensor_set/tensor_get，已满足）。本自检
// 把这条约束固化成可重复执行的门，避免后续改动回退到 base()+offset 手工寻址。
#include "train/multiseg_selftest.h"

#include "model/model.h"
#include "train/trainer.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "traincpp/traincpp.h"

namespace rvc_train {
namespace train {

namespace {

// ---------------------------------------------------------------- 环境变量

std::string get_env(const char* name) {
    char*  value = nullptr;
    size_t size  = 0;
    std::string out;
    if (_dupenv_s(&value, &size, name) == 0 && value != nullptr) {
        out.assign(value);
        std::free(value);
    }
    return out;
}

bool set_env(const char* name, const std::string& value) {
    return _putenv_s(name, value.c_str()) == 0;
}

// ---------------------------------------------------------------- CRC32（逐参数快照）

struct ParamCrc {
    std::string name;
    uint32_t    crc = 0;
};

uint32_t crc32_update(uint32_t crc, const uint8_t* p, size_t n) {
    static uint32_t table[256];
    static bool     init = false;
    if (!init) {
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) {
                c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
            }
            table[i] = c;
        }
        init = true;
    }
    for (size_t i = 0; i < n; ++i) {
        crc = table[(crc ^ p[i]) & 0xFFu] ^ (crc >> 8);
    }
    return crc;
}

// 逐参数 CRC（按 ModelParams 顺序；只覆盖已绑定 buffer 的 F32 参数）。
void collect_params(model::ModelParams& mp, std::vector<ParamCrc>* out) {
    for (traincpp::Tensor* t : mp.params().items) {
        if (t == nullptr || t->buffer == nullptr || t->type != traincpp::TYPE_F32) {
            continue;
        }
        const int64_t n = traincpp::tensor_nelements(t);
        std::vector<float> v((size_t) n);
        traincpp::tensor_get(t, v.data(), 0, v.size() * sizeof(float));
        uint32_t crc = 0xFFFFFFFFu;
        crc = crc32_update(crc, reinterpret_cast<const uint8_t*>(v.data()), v.size() * sizeof(float));
        ParamCrc e;
        e.name = t->name;
        e.crc  = crc ^ 0xFFFFFFFFu;
        out->push_back(e);
    }
}

// ---------------------------------------------------------------- 阶段结果

struct PhaseResult {
    std::vector<TrainStepLosses> losses;
    std::vector<ParamCrc>        params;
    int64_t                      optim_step = 0;
    uint64_t                     rng        = 0;
    size_t                       buf_g      = 0;
    size_t                       buf_d      = 0;
    size_t                       cap        = 0;
    size_t                       tensor_cap = 0;
    int64_t                      g_params   = 0;
    int64_t                      d_params   = 0;
};

bool run_phase(const TrainerConfig& base, const std::string& out_dir, traincpp::Device* dev,
               int64_t steps, PhaseResult* r, std::string* err) {
    TrainerConfig cfg = base;
    cfg.out_dir       = out_dir;
    std::unique_ptr<Trainer> tr(Trainer::create(cfg, dev, err));
    if (tr == nullptr) {
        return false;
    }
    traincpp::BufferType* bt = dev->default_buffer_type();
    r->cap                   = bt->max_allocation_size();
    r->tensor_cap            = bt->max_tensor_size();
    TrainStep* ts            = tr->train_step();
    const TrainStepMemory m  = ts->memory();
    r->buf_g                 = m.buf_g_bytes;
    r->buf_d                 = m.buf_d_bytes;
    r->g_params              = ts->g_params().count();
    r->d_params              = ts->d_params().count();

    for (int64_t i = 0; i < steps; ++i) {
        if (!tr->run_one_step(err)) {
            return false;
        }
        r->losses.push_back(tr->last_losses());
    }
    collect_params(ts->g_params(), &r->params);
    collect_params(ts->d_params(), &r->params);
    r->optim_step = traincpp::optim_step_count(ts->optim_g());
    r->rng        = tr->rng_state();
    return true;
}

// ---------------------------------------------------------------- 比较

bool bit_equal_f32(float a, float b) {
    return std::memcmp(&a, &b, sizeof(float)) == 0;
}

const char* kLossNames[6] = {"loss_disc", "loss_gen_all", "loss_gen",
                             "loss_fm",   "loss_mel",    "loss_kl"};

float loss_at(const TrainStepLosses& L, int i) {
    switch (i) {
        case 0: return L.loss_disc;
        case 1: return L.loss_gen_all;
        case 2: return L.loss_gen;
        case 3: return L.loss_fm;
        case 4: return L.loss_mel;
        default: return L.loss_kl;
    }
}

int compare_phases(const PhaseResult& a, const PhaseResult& b, size_t segment_bytes) {
    int failed = 0;

    // 1) 分配形态：阶段 B 的单段上限必须等于 min(硬件上限, 强制值)，且真的发生多段
    const size_t want_cap = std::min(a.cap, segment_bytes);
    if (b.cap != want_cap) {
        std::printf("[multiseg] [FAIL] 阶段 B 单段上限 = %zu，期望 %zu（min(硬件 %zu, 强制 %zu)）\n",
                    b.cap, want_cap, a.cap, segment_bytes);
        ++failed;
    }
    const bool multi = (b.buf_g > b.cap) || (b.buf_d > b.cap);
    if (!multi) {
        std::printf("[multiseg] [FAIL] 阶段 B 未发生多段（buf_g=%.1f MiB buf_d=%.1f MiB 均 <= 单段上限 "
                    "%.1f MiB）；请用更小的 --segment-mib 重试\n",
                    (double) b.buf_g / (1024.0 * 1024.0), (double) b.buf_d / (1024.0 * 1024.0),
                    (double) b.cap / (1024.0 * 1024.0));
        ++failed;
    } else {
        std::printf("[multiseg] 多段已覆盖：buf_g=%.1f MiB / 段上限 %.1f MiB（≥%zu 段），"
                    "buf_d=%.1f MiB\n",
                    (double) b.buf_g / (1024.0 * 1024.0), (double) b.cap / (1024.0 * 1024.0),
                    b.cap == 0 ? 0 : (b.buf_g + b.cap - 1) / b.cap,
                    (double) b.buf_d / (1024.0 * 1024.0));
    }

    // 2) 图缓冲总字节：多段只改变布局，总量只允许"分段对齐"带来的少量增长
    //    （traincpp 文档：图级多段保留原全局 offset，每段按实际占用向上对齐；跨段空洞跳过）
    auto layout_ok = [](size_t single, size_t multi, size_t* allowed) {
        *allowed          = std::max<size_t>(8u << 20, single / 50);  // 允许 max(8 MiB, 2%)
        const size_t diff = multi > single ? multi - single : single - multi;
        return diff <= *allowed;
    };
    size_t allow_g = 0;
    size_t allow_d = 0;
    const bool ok_g = layout_ok(a.buf_g, b.buf_g, &allow_g);
    const bool ok_d = layout_ok(a.buf_d, b.buf_d, &allow_d);
    if (!ok_g || !ok_d) {
        std::printf("[multiseg] [FAIL] 图缓冲总量偏差过大：A buf_g=%zu buf_d=%zu；B buf_g=%zu buf_d=%zu"
                    "（允许每项偏差 <= max(8 MiB, 2%%)）\n",
                    a.buf_g, a.buf_d, b.buf_g, b.buf_d);
        ++failed;
    } else {
        std::printf("[multiseg] 图缓冲总量一致（含分段对齐开销）：buf_g=%.1f→%.1f MiB（+%.2f%%），"
                    "buf_d=%.1f→%.1f MiB（+%.2f%%）\n",
                    (double) a.buf_g / (1024.0 * 1024.0), (double) b.buf_g / (1024.0 * 1024.0),
                    a.buf_g == 0 ? 0.0
                                 : 100.0 * (double) (b.buf_g - a.buf_g) / (double) a.buf_g,
                    (double) a.buf_d / (1024.0 * 1024.0), (double) b.buf_d / (1024.0 * 1024.0),
                    a.buf_d == 0 ? 0.0
                                 : 100.0 * (double) (b.buf_d - a.buf_d) / (double) a.buf_d);
    }

    // 3) loss 逐位一致
    if (a.losses.size() != b.losses.size()) {
        std::printf("[multiseg] [FAIL] 步数不一致：A=%zu B=%zu\n", a.losses.size(), b.losses.size());
        ++failed;
    } else {
        for (size_t s = 0; s < a.losses.size(); ++s) {
            for (int k = 0; k < 6; ++k) {
                const float x = loss_at(a.losses[s], k);
                const float y = loss_at(b.losses[s], k);
                if (!bit_equal_f32(x, y)) {
                    std::printf("[multiseg] [FAIL] step %zu %s 不一致：A=%.9g B=%.9g\n", s + 1,
                                kLossNames[k], (double) x, (double) y);
                    ++failed;
                }
            }
        }
        if (failed == 0) {
            std::printf("[multiseg] %zu 步 × 6 项 loss 逐位一致\n", a.losses.size());
        }
    }

    // 4) 逐参数 CRC 一致
    if (a.params.size() != b.params.size()) {
        std::printf("[multiseg] [FAIL] 参数数量不一致：A=%zu B=%zu\n", a.params.size(), b.params.size());
        ++failed;
    } else {
        int64_t mism = 0;
        for (size_t i = 0; i < a.params.size(); ++i) {
            if (a.params[i].name != b.params[i].name || a.params[i].crc != b.params[i].crc) {
                if (mism < 5) {
                    std::printf("[multiseg] [FAIL] 参数不一致: %s（A crc=%08x / B crc=%08x）\n",
                                a.params[i].name.c_str(), a.params[i].crc, b.params[i].crc);
                }
                ++mism;
            }
        }
        if (mism != 0) {
            std::printf("[multiseg] [FAIL] 参数 CRC 不一致：%lld/%zu\n", (long long) mism,
                        a.params.size());
            ++failed;
        } else {
            std::printf("[multiseg] %zu 个参数 CRC32 一致（G %lld + D %lld）\n", a.params.size(),
                        (long long) a.g_params, (long long) a.d_params);
        }
    }

    // 5) 优化步数与 RNG 状态
    if (a.optim_step != b.optim_step) {
        std::printf("[multiseg] [FAIL] optim step 不一致：A=%lld B=%lld\n", (long long) a.optim_step,
                    (long long) b.optim_step);
        ++failed;
    }
    if (a.rng != b.rng) {
        std::printf("[multiseg] [FAIL] RNG 状态不一致：A=%llu B=%llu\n",
                    (unsigned long long) a.rng, (unsigned long long) b.rng);
        ++failed;
    }
    return failed;
}

std::string fmt_limit(size_t bytes) {
    if (bytes == std::numeric_limits<size_t>::max()) {
        return "无限制";
    }
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.1f MiB", (double) bytes / (1024.0 * 1024.0));
    return buf;
}

} // namespace

int run_multiseg_selftest(const std::string& weights_g, const std::string& weights_d,
                          const std::string& exp_dir, const std::string& out_dir,
                          traincpp::Device* dev, int64_t steps, int64_t bucket, int64_t batch,
                          int64_t disc_len, int64_t segment_bytes, const std::string& config_path) {
    if (dev == nullptr) {
        std::printf("[multiseg] 无可用设备\n");
        return 2;
    }
    if (out_dir.empty()) {
        std::printf("[multiseg] 需要 --out <目录>（存 train.log/checkpoint 用）\n");
        return 2;
    }
    if (steps <= 0) {
        std::printf("[multiseg] --steps 必须 >= 1\n");
        return 2;
    }
    if (segment_bytes <= 0) {
        std::printf("[multiseg] --segment-mib 必须 >= 1\n");
        return 2;
    }

    TrainerConfig cfg;
    if (!config_path.empty()) {
        std::string cerr;
        if (!trainer_config_from_json(config_path, &cfg, &cerr)) {
            std::printf("[multiseg] 读取配置失败（回退内置默认）: %s\n", cerr.c_str());
            cfg = TrainerConfig{};
        }
    }
    cfg.weights_g     = weights_g;
    cfg.weights_d     = weights_d;
    cfg.exp_dir       = exp_dir;
    cfg.batch_size    = batch > 0 ? batch : 1;
    cfg.grad_accum    = 1;
    cfg.epochs        = 2;
    cfg.max_steps     = 0;
    cfg.bucket        = bucket > 0 ? bucket : 384;
    cfg.disc_len      = disc_len > 0 ? disc_len : 0;
    cfg.log_interval  = 1;
    cfg.save_interval = 0;
    cfg.seed          = 1234;

    std::printf("[multiseg] 设备=%s steps=%lld bucket=%lld batch=%lld disc_len=%lld 强制段=%s\n",
                dev->props().name.c_str(), (long long) steps, (long long) cfg.bucket,
                (long long) cfg.batch_size, (long long) cfg.disc_len, fmt_limit(segment_bytes).c_str());

    const std::string saved_env = get_env("TRC_VK_SEGMENT_BYTES");
    if (!set_env("TRC_VK_SEGMENT_BYTES", "")) {
        std::printf("[multiseg] 无法清空 TRC_VK_SEGMENT_BYTES\n");
        return 2;
    }

    std::string err;
    PhaseResult a;
    std::printf("[multiseg] 阶段 A（单段）...\n");
    const bool ok_a = run_phase(cfg, out_dir + "\\phaseA", dev, steps, &a, &err);
    if (!ok_a) {
        std::printf("[multiseg] 阶段 A 失败: %s\n", err.c_str());
        set_env("TRC_VK_SEGMENT_BYTES", saved_env);
        return 1;
    }
    std::printf("[multiseg] 阶段 A：单段上限=%s 单张量上限=%s buf_g=%.1f MiB buf_d=%.1f MiB\n",
                fmt_limit(a.cap).c_str(), fmt_limit(a.tensor_cap).c_str(),
                (double) a.buf_g / (1024.0 * 1024.0), (double) a.buf_d / (1024.0 * 1024.0));

    if (!set_env("TRC_VK_SEGMENT_BYTES", std::to_string(segment_bytes))) {
        std::printf("[multiseg] 无法设置 TRC_VK_SEGMENT_BYTES\n");
        set_env("TRC_VK_SEGMENT_BYTES", saved_env);
        return 2;
    }
    PhaseResult b;
    std::printf("[multiseg] 阶段 B（强制小段 → 多段）...\n");
    const bool ok_b = run_phase(cfg, out_dir + "\\phaseB", dev, steps, &b, &err);
    set_env("TRC_VK_SEGMENT_BYTES", saved_env);
    if (!ok_b) {
        std::printf("[multiseg] 阶段 B 失败: %s\n", err.c_str());
        return 1;
    }
    std::printf("[multiseg] 阶段 B：单段上限=%s 单张量上限=%s buf_g=%.1f MiB buf_d=%.1f MiB\n",
                fmt_limit(b.cap).c_str(), fmt_limit(b.tensor_cap).c_str(),
                (double) b.buf_g / (1024.0 * 1024.0), (double) b.buf_d / (1024.0 * 1024.0));

    const int failed = compare_phases(a, b, segment_bytes);
    if (failed == 0) {
        std::printf("[multiseg] PASS：单段 vs 多段逐位一致，且多段路径已覆盖\n");
        return 0;
    }
    std::printf("[multiseg] FAIL：%d 项不一致（明细见上）\n", failed);
    return 1;
}

} // namespace train
} // namespace rvc_train
