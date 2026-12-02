#pragma once

#include <cstdint>

namespace iha {

// Ultralytics LetterBox ile ayni yerlesim: oran korunur, kalan alan 114 ile doldurulur,
// goruntu ortalanir (ust/sol dolgu = round(d - 0.1)). GPU'suz; CUDA ve OpenCL yollari ortak kullanir.
struct Letterbox {
    float scale = 1.f;        // kaynak -> ag girdisi
    int new_w = 0, new_h = 0; // olceklenmis kaynak boyutu
    int left = 0, top = 0;    // dolgu

    static Letterbox compute(int src_w, int src_h, int dst_w, int dst_h);
    // Ag girdisi koordinatini kaynak goruntu koordinatina cevirir.
    float toSrcX(float x) const { return (static_cast<float>(x) - static_cast<float>(left)) / scale; }
    float toSrcY(float y) const { return (static_cast<float>(y) - static_cast<float>(top)) / scale; }
};

// CPU referansi: GPU cekirdekleriyle ayni formul (cv::resize INTER_LINEAR piksel merkezi kurali,
// BGR uint8 HxWx3 -> RGB float CHW [0,1]). CUDA ve OpenCL ciktilarini dogrulamak icin.
void letterboxPreprocessCpu(const std::uint8_t* src, int src_w, int src_h, int src_pitch, float* dst, int dst_w,
                            int dst_h, const Letterbox& lb);

}  // namespace iha
