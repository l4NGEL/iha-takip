#include <gtest/gtest.h>

#include <cmath>
#include <random>
#include <vector>

#include "iha/letterbox.hpp"
#include "iha/ocl_preprocess.hpp"

namespace {

std::vector<std::uint8_t> randomBgr(int w, int h, unsigned seed) {
    std::vector<std::uint8_t> v(static_cast<std::size_t>(w) * static_cast<std::size_t>(h) * 3u);
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> u(0, 255);
    for (auto& p : v) p = static_cast<std::uint8_t>(u(rng));
    return v;
}

}  // namespace

TEST(Letterbox, MatchesUltralyticsPlacement) {
    // 640x512 -> 640: olcek 1, ust/alt 64 piksel dolgu.
    const auto a = iha::Letterbox::compute(640, 512, 640, 640);
    EXPECT_FLOAT_EQ(a.scale, 1.f);
    EXPECT_EQ(a.new_w, 640);
    EXPECT_EQ(a.new_h, 512);
    EXPECT_EQ(a.left, 0);
    EXPECT_EQ(a.top, 64);
    // 1920x1080 -> 640: 640x360, ust dolgu round(140 - 0.1) = 140.
    const auto b = iha::Letterbox::compute(1920, 1080, 640, 640);
    EXPECT_EQ(b.new_w, 640);
    EXPECT_EQ(b.new_h, 360);
    EXPECT_EQ(b.top, 140);
}

TEST(Letterbox, CpuReferenceIdentityScaleIsExact) {
    // Olcek 1'de ornekleme tam piksel merkezine duser: cikti = girdi / 255, dolgu = 114 / 255.
    const int w = 64, h = 48;
    const auto img = randomBgr(w, h, 1);
    const auto lb = iha::Letterbox::compute(w, h, 64, 64);
    std::vector<float> out(3 * 64 * 64);
    iha::letterboxPreprocessCpu(img.data(), w, h, w * 3, out.data(), 64, 64, lb);
    const int plane = 64 * 64;
    EXPECT_FLOAT_EQ(out[0], 114.f / 255.f);  // ust dolgu
    const int y = 10, x = 5;
    const int o = (y + lb.top) * 64 + x;
    for (int c = 0; c < 3; ++c)
        EXPECT_FLOAT_EQ(out[(2 - c) * plane + o], static_cast<float>(img[(y * w + x) * 3 + c]) / 255.f);
}

class OclPreprocess : public ::testing::TestWithParam<std::pair<int, int>> {};

TEST_P(OclPreprocess, MatchesCpuReference) {
    if (!iha::OclLetterbox::available()) GTEST_SKIP() << "OpenCL cihazi yok";
    const auto [w, h] = GetParam();
    const int size = 320;
    const auto img = randomBgr(w, h, static_cast<unsigned>(w * 31 + h));
    iha::OclLetterbox ocl(size, size);
    std::vector<float> got(3u * size * size), ref(3u * size * size);
    ocl.run(img.data(), w, h, w * 3, got.data());
    iha::letterboxPreprocessCpu(img.data(), w, h, w * 3, ref.data(), size, size, ocl.letterbox());

    // FP_CONTRACT kapali ve IEEE bolme: yine de cihaz derleyicisine pay olarak 1e-6
    // (uint8 seviyesinin ~1/4000'i) birakiliyor; olculen fark README'de.
    double max_abs = 0;
    for (std::size_t i = 0; i < ref.size(); ++i)
        max_abs = std::max(max_abs, std::fabs(static_cast<double>(got[i]) - static_cast<double>(ref[i])));
    EXPECT_LT(max_abs, 1e-6) << ocl.deviceName();
}

// Kucultme, buyutme, tek sayili boyutlar ve kare girdi.
INSTANTIATE_TEST_SUITE_P(Sizes, OclPreprocess,
                         ::testing::Values(std::make_pair(640, 512), std::make_pair(1920, 1080),
                                           std::make_pair(97, 61), std::make_pair(320, 320)));

TEST(OclPreprocessReuse, SourceSizeChangeReallocates) {
    if (!iha::OclLetterbox::available()) GTEST_SKIP() << "OpenCL cihazi yok";
    iha::OclLetterbox ocl(128, 128);
    std::vector<float> out(3 * 128 * 128), ref(out.size());
    for (const auto& [w, h] : {std::make_pair(200, 100), std::make_pair(64, 256), std::make_pair(200, 100)}) {
        const auto img = randomBgr(w, h, 3);
        ocl.run(img.data(), w, h, w * 3, out.data());
        const auto lb = iha::Letterbox::compute(w, h, 128, 128);
        EXPECT_EQ(ocl.letterbox().top, lb.top);
        EXPECT_EQ(ocl.letterbox().left, lb.left);
        iha::letterboxPreprocessCpu(img.data(), w, h, w * 3, ref.data(), 128, 128, lb);
        double max_abs = 0;
        for (std::size_t i = 0; i < ref.size(); ++i)
            max_abs = std::max(max_abs, std::fabs(static_cast<double>(out[i]) - static_cast<double>(ref[i])));
        EXPECT_LT(max_abs, 1e-6);
    }
}
