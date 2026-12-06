// RVC-Train-GGML - traincpp v0.5 多缓冲分配回归自检（src/train/multiseg_selftest.h）
//
// 背景：traincpp v0.5 起，单个 Context / Graph / 优化器状态块的总量超过设备单次分配上限
// （Vulkan 为 maxBufferSize / maxMemoryAllocationSize）时，会自动拆成多个底层 Buffer。
// 对集成侧的影响面有三条（见 traincpp docs/内存与多缓冲.md）：
//   1) Buffer::base() 在多段组上返回 nullptr —— 集成侧禁止 base()+offset 手工寻址；
//   2) Tensor::buffer 指向具体成员，同一组内不同张量的 buffer 指针可能不同；
//   3) buffer_free 可传组或成员，一次释放全部成员。
//
// 本自检把"多段与单段必须逐位一致"固化成可重复的门：
//   阶段 A：清空 TRC_VK_SEGMENT_BYTES（单段路径）跑 N 步，快照 6 项 loss 与逐参数 CRC32；
//   阶段 B：设置 TRC_VK_SEGMENT_BYTES（强制小段 → 多段路径）用同一配置再跑 N 步；
//   对齐检查：loss 逐位相同、逐参数 CRC 相同、optim step / RNG 相同、图缓冲总字节相同；
//   并校验阶段 B 确实发生了多段（buf_g > 单段上限）。
//
// 该自检不需要 >4 GiB 显存：用 128 MiB 小段即可在任意 Vulkan 设备上覆盖多段路径。
#pragma once

#include <cstdint>
#include <string>

namespace traincpp {
class Device;
}

namespace rvc_train {
namespace train {

// 返回 0 = PASS；1 = FAIL；2 = 参数错误。
// steps/bucket/batch/disc_len 与 --selftest-trainer 同口径（disc_len<=0 表示用 segment_samples）。
// segment_bytes：强制段大小（默认 128 MiB）；必须小于图缓冲总量才会真正多段。
int run_multiseg_selftest(const std::string& weights_g, const std::string& weights_d,
                          const std::string& exp_dir, const std::string& out_dir,
                          traincpp::Device* dev, int64_t steps, int64_t bucket, int64_t batch,
                          int64_t disc_len, int64_t segment_bytes,
                          const std::string& config_path);

} // namespace train
} // namespace rvc_train
