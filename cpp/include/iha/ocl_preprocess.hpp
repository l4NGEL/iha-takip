#pragma once

#include <cstdint>
#include <memory>
#include <string>

#include "iha/letterbox.hpp"

namespace iha {

// OpenCL letterbox on islemesi: CUDA cekirdeginin (trt/preprocess.cu) tasinabilir esi.
// NVIDIA/AMD/Intel GPU'larda ve PoCL ile CPU'da calisir; TensorRT'siz bir hatta ya da
// CUDA olmayan bir hizlandiricida ayni girdiyi uretmek icin.
class OclLetterbox {
public:
    enum class Device { PreferGpu, Cpu };

    // Asama sureleri, OpenCL olay profillemesinden (cihaz saati, ms).
    struct Timing {
        double upload_ms = 0, kernel_ms = 0, download_ms = 0;
    };

    OclLetterbox(int dst_w, int dst_h, Device pref = Device::PreferGpu);
    ~OclLetterbox();
    OclLetterbox(const OclLetterbox&) = delete;
    OclLetterbox& operator=(const OclLetterbox&) = delete;

    // Sistemde en az bir OpenCL cihazi var mi (testler cihaz yoksa atlar).
    static bool available();

    std::string deviceName() const;
    std::string platformName() const;

    // BGR uint8 (HxWx3, satir adimi src_pitch) -> RGB float CHW [0,1], dst 3*dst_w*dst_h float.
    // Bellek tamponlari kaynak boyutu degisince yeniden ayrilir.
    Timing run(const std::uint8_t* bgr, int src_w, int src_h, int src_pitch, float* dst);

    // Son run() girdisi uzerinde cekirdegi art arda `repeats` kez kuyruga koyar; ilk baslangic ile
    // son bitis arasindaki cihaz suresinin ortalamasi (ms). Tek olcumdeki baslatma payini sondurur.
    double kernelThroughputMs(int repeats);

    const Letterbox& letterbox() const { return lb_; }

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
    int dst_w_, dst_h_;
    Letterbox lb_;
};

}  // namespace iha
