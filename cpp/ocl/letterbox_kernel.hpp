#pragma once

// OpenCL C cekirdegi; calisma zamaninda derlenir (clBuildProgram). trt/preprocess.cu ile ayni formul:
// her is ogesi ag girdisinin bir pikselini uretir, uc kanali CHW duzlemlerine yazar.
// FP_CONTRACT kapali: a*b+c ifadeleri FMA'ya birlestirilmez, CPU referansiyla ayni yuvarlama.

namespace iha::ocl {

inline constexpr const char* kLetterboxSource = R"CLC(
#pragma OPENCL FP_CONTRACT OFF

__kernel void letterbox(__global const uchar* restrict src, int src_w, int src_h, int src_pitch,
                        __global float* restrict dst, int dst_w, int dst_h,
                        int new_w, int new_h, int left, int top) {
    const int x = (int)get_global_id(0);
    const int y = (int)get_global_id(1);
    if (x >= dst_w || y >= dst_h) return;  // genel boyut yerel boyutun katina yuvarlaniyor
    const int plane = dst_w * dst_h;
    const int o = y * dst_w + x;

    const int ix = x - left, iy = y - top;
    if (ix < 0 || iy < 0 || ix >= new_w || iy >= new_h) {
        const float pad = 114.f / 255.f;
        dst[o] = pad;
        dst[plane + o] = pad;
        dst[2 * plane + o] = pad;
        return;
    }
    const float fx = ((float)ix + 0.5f) * ((float)src_w / (float)new_w) - 0.5f;
    const float fy = ((float)iy + 0.5f) * ((float)src_h / (float)new_h) - 0.5f;
    const int x0 = clamp((int)floor(fx), 0, src_w - 1);
    const int y0 = clamp((int)floor(fy), 0, src_h - 1);
    const int x1 = min(src_w - 1, x0 + 1), y1 = min(src_h - 1, y0 + 1);
    const float ax = clamp(fx - (float)x0, 0.f, 1.f), ay = clamp(fy - (float)y0, 0.f, 1.f);

    __global const uchar* r0 = src + y0 * src_pitch;
    __global const uchar* r1 = src + y1 * src_pitch;
    for (int c = 0; c < 3; ++c) {
        const float v00 = r0[x0 * 3 + c], v01 = r0[x1 * 3 + c];
        const float v10 = r1[x0 * 3 + c], v11 = r1[x1 * 3 + c];
        const float v = (v00 * (1.f - ax) + v01 * ax) * (1.f - ay) + (v10 * (1.f - ax) + v11 * ax) * ay;
        dst[(2 - c) * plane + o] = v / 255.f;  // BGR -> RGB
    }
}
)CLC";

}  // namespace iha::ocl
