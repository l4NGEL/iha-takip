#include "iha/letterbox.hpp"

#include <algorithm>
#include <cmath>

namespace iha {

Letterbox Letterbox::compute(int src_w, int src_h, int dst_w, int dst_h) {
    Letterbox lb;
    lb.scale = std::fmin(static_cast<float>(dst_w) / static_cast<float>(src_w),
                         static_cast<float>(dst_h) / static_cast<float>(src_h));
    lb.new_w = static_cast<int>(std::lround(static_cast<float>(src_w) * lb.scale));
    lb.new_h = static_cast<int>(std::lround(static_cast<float>(src_h) * lb.scale));
    const float dw = static_cast<float>(dst_w - lb.new_w) / 2.f, dh = static_cast<float>(dst_h - lb.new_h) / 2.f;
    lb.left = static_cast<int>(std::lround(dw - 0.1f));
    lb.top = static_cast<int>(std::lround(dh - 0.1f));
    return lb;
}

void letterboxPreprocessCpu(const std::uint8_t* src, int src_w, int src_h, int src_pitch, float* dst, int dst_w,
                            int dst_h, const Letterbox& lb) {
    const int plane = dst_w * dst_h;
    const float pad = 114.f / 255.f;
    const float sx = static_cast<float>(src_w) / static_cast<float>(lb.new_w);
    const float sy = static_cast<float>(src_h) / static_cast<float>(lb.new_h);
    for (int y = 0; y < dst_h; ++y) {
        for (int x = 0; x < dst_w; ++x) {
            const int o = y * dst_w + x;
            const int ix = x - lb.left, iy = y - lb.top;
            if (ix < 0 || iy < 0 || ix >= lb.new_w || iy >= lb.new_h) {
                dst[o] = dst[plane + o] = dst[2 * plane + o] = pad;
                continue;
            }
            const float fx = (static_cast<float>(ix) + 0.5f) * sx - 0.5f;
            const float fy = (static_cast<float>(iy) + 0.5f) * sy - 0.5f;
            const int x0 = std::clamp(static_cast<int>(std::floor(fx)), 0, src_w - 1);
            const int y0 = std::clamp(static_cast<int>(std::floor(fy)), 0, src_h - 1);
            const int x1 = std::min(src_w - 1, x0 + 1), y1 = std::min(src_h - 1, y0 + 1);
            const float ax = std::clamp(fx - static_cast<float>(x0), 0.f, 1.f);
            const float ay = std::clamp(fy - static_cast<float>(y0), 0.f, 1.f);
            const std::uint8_t* r0 = src + y0 * src_pitch;
            const std::uint8_t* r1 = src + y1 * src_pitch;
            for (int c = 0; c < 3; ++c) {
                const float v00 = r0[x0 * 3 + c], v01 = r0[x1 * 3 + c];
                const float v10 = r1[x0 * 3 + c], v11 = r1[x1 * 3 + c];
                const float v = (v00 * (1.f - ax) + v01 * ax) * (1.f - ay) + (v10 * (1.f - ax) + v11 * ax) * ay;
                dst[(2 - c) * plane + o] = v / 255.f;  // BGR -> RGB
            }
        }
    }
}

}  // namespace iha
