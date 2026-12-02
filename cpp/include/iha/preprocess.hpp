#pragma once

#include <cstdint>

#include <cuda_runtime_api.h>

#include "iha/letterbox.hpp"

namespace iha {

// BGR uint8 (HxWx3, satir adimi src_pitch bayt) -> RGB float CHW [0,1], dst_w x dst_h,
// cift dogrusal ornekleme (cv::resize INTER_LINEAR ile ayni piksel merkezi kurali).
void launchLetterboxPreprocess(const uint8_t* d_src, int src_w, int src_h, int src_pitch, float* d_dst, int dst_w,
                               int dst_h, const Letterbox& lb, cudaStream_t stream);

}  // namespace iha
