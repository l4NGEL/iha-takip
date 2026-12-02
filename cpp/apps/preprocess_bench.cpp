// Letterbox on isleme: CPU referansi, OpenCL ve (derlendiyse) CUDA ayni girdide.
// Ciktilari birbirleriyle karsilastirir ve asama surelerini (cihaz olaylariyla) olcer.
//
//   preprocess_bench --w 640 --h 512 [--bgr kare.raw] [--size 640] [--iters 2000] [--out ocl.bin]
//
// --bgr verilmezse sabit tohumlu rastgele bir BGR kare uretilir. Ham BGR dosyasi icin:
//   python -c "import cv2;cv2.imread('a.jpg').tofile('a.raw')"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "iha/args.hpp"
#include "iha/latency.hpp"
#include "iha/letterbox.hpp"
#include "iha/ocl_preprocess.hpp"

#ifdef IHA_BENCH_CUDA
#include <cuda_runtime_api.h>

#include "iha/preprocess.hpp"
#endif

namespace {

struct Diff {
    double max_abs = 0;
    std::size_t n_diff = 0;  // bit duzeyinde farkli eleman sayisi
};

Diff compare(const std::vector<float>& a, const std::vector<float>& b) {
    Diff d;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double e = std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
        d.max_abs = std::max(d.max_abs, e);
        if (a[i] != b[i]) ++d.n_diff;
    }
    return d;
}

void printStage(const char* name, const std::vector<double>& v, bool last = false) {
    std::printf("    \"%s\": {\"p50_ms\": %.4f, \"p99_ms\": %.4f}%s\n", name, iha::percentile(v, 50),
                iha::percentile(v, 99), last ? "" : ",");
}

void printDiff(const char* name, const Diff& d, std::size_t n, bool last = false) {
    std::printf("    \"%s\": {\"max_abs\": %.3g, \"max_abs_uint8_levels\": %.3g, \"bit_diff\": %zu, \"n\": %zu}%s\n", name,
                d.max_abs, d.max_abs * 255.0, d.n_diff, n, last ? "" : ",");
}

#ifdef IHA_BENCH_CUDA
void cuda(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("CUDA: ") + what + ": " + cudaGetErrorString(e));
}
#endif

}  // namespace

int main(int argc, char** argv) try {
    const iha::Args a(argc, argv);
    const int w = a.i("w", 640), h = a.i("h", 512), size = a.i("size", 640);
    const int iters = a.i("iters", 2000), warmup = 50;
    const int pitch = w * 3;
    const std::size_t n_out = 3u * static_cast<std::size_t>(size) * static_cast<std::size_t>(size);

    std::vector<std::uint8_t> img(static_cast<std::size_t>(pitch) * static_cast<std::size_t>(h));
    if (a.has("bgr")) {
        std::ifstream f(a.str("bgr"), std::ios::binary);
        f.read(reinterpret_cast<char*>(img.data()), static_cast<std::streamsize>(img.size()));
        if (f.gcount() != static_cast<std::streamsize>(img.size())) throw std::runtime_error("--bgr boyutu w*h*3 degil");
    } else {
        std::mt19937 rng(7);
        std::uniform_int_distribution<int> u(0, 255);
        for (auto& p : img) p = static_cast<std::uint8_t>(u(rng));
    }
    const auto lb = iha::Letterbox::compute(w, h, size, size);

    // CPU referansi
    std::vector<float> ref(n_out);
    std::vector<double> t_cpu;
    for (int i = 0; i < std::min(iters, 200); ++i) {
        iha::Stopwatch sw;
        iha::letterboxPreprocessCpu(img.data(), w, h, pitch, ref.data(), size, size, lb);
        t_cpu.push_back(sw.lap());
    }

    // OpenCL
    iha::OclLetterbox ocl(size, size,
                          a.str("ocl-device", "gpu") == "cpu" ? iha::OclLetterbox::Device::Cpu
                                                              : iha::OclLetterbox::Device::PreferGpu);
    std::vector<float> out_ocl(n_out);
    std::vector<double> o_up, o_k, o_down, o_wall;
    for (int i = 0; i < warmup + iters; ++i) {
        iha::Stopwatch sw;
        const auto t = ocl.run(img.data(), w, h, pitch, out_ocl.data());
        const double wall = sw.lap();
        if (i < warmup) continue;
        o_up.push_back(t.upload_ms);
        o_k.push_back(t.kernel_ms);
        o_down.push_back(t.download_ms);
        o_wall.push_back(wall);
    }
    const int batch = 500;
    std::vector<double> o_batch;
    for (int r = 0; r < 5; ++r) o_batch.push_back(ocl.kernelThroughputMs(batch));
    if (a.has("out"))
        std::ofstream(a.str("out"), std::ios::binary)
            .write(reinterpret_cast<const char*>(out_ocl.data()), static_cast<std::streamsize>(n_out * sizeof(float)));

#ifdef IHA_BENCH_CUDA
    std::vector<float> out_cuda(n_out);
    std::vector<double> c_up, c_k, c_down, c_wall;
    std::uint8_t* d_img = nullptr;
    float* d_out = nullptr;
    cuda(cudaMalloc(reinterpret_cast<void**>(&d_img), img.size()), "malloc");
    cuda(cudaMalloc(reinterpret_cast<void**>(&d_out), n_out * sizeof(float)), "malloc");
    cudaStream_t s;
    cuda(cudaStreamCreate(&s), "stream");
    cudaEvent_t e[4];
    for (auto& ev : e) cuda(cudaEventCreate(&ev), "event");
    cudaDeviceProp prop{};
    cuda(cudaGetDeviceProperties(&prop, 0), "prop");
    for (int i = 0; i < warmup + iters; ++i) {
        iha::Stopwatch sw;
        cudaEventRecord(e[0], s);
        cuda(cudaMemcpyAsync(d_img, img.data(), img.size(), cudaMemcpyHostToDevice, s), "H2D");
        cudaEventRecord(e[1], s);
        iha::launchLetterboxPreprocess(d_img, w, h, pitch, d_out, size, size, lb, s);
        cudaEventRecord(e[2], s);
        cuda(cudaMemcpyAsync(out_cuda.data(), d_out, n_out * sizeof(float), cudaMemcpyDeviceToHost, s), "D2H");
        cudaEventRecord(e[3], s);
        cuda(cudaStreamSynchronize(s), "sync");
        const double wall = sw.lap();
        if (i < warmup) continue;
        float m[3];
        for (int j = 0; j < 3; ++j) cudaEventElapsedTime(&m[j], e[j], e[j + 1]);
        c_up.push_back(m[0]);
        c_k.push_back(m[1]);
        c_down.push_back(m[2]);
        c_wall.push_back(wall);
    }
    cuda(cudaGetLastError(), "kernel");
    std::vector<double> c_batch;
    for (int r = 0; r < 5; ++r) {
        cudaEventRecord(e[0], s);
        for (int i = 0; i < batch; ++i) iha::launchLetterboxPreprocess(d_img, w, h, pitch, d_out, size, size, lb, s);
        cudaEventRecord(e[1], s);
        cuda(cudaStreamSynchronize(s), "sync");
        float ms = 0;
        cudaEventElapsedTime(&ms, e[0], e[1]);
        c_batch.push_back(static_cast<double>(ms) / batch);
    }
#endif

    std::printf("{\n  \"input\": \"%dx%d -> %dx%d\", \"scale\": %.4f, \"iters\": %d,\n", w, h, size, size, lb.scale, iters);
    std::printf("  \"opencl_device\": \"%s (%s)\",\n", ocl.deviceName().c_str(), ocl.platformName().c_str());
#ifdef IHA_BENCH_CUDA
    std::printf("  \"cuda_device\": \"%s\",\n", prop.name);
#endif
    std::printf("  \"cpu_ref\": {\"p50_ms\": %.3f},\n", iha::percentile(t_cpu, 50));
    std::printf("  \"opencl\": {\n");
    printStage("upload", o_up);
    printStage("kernel", o_k);
    std::printf("    \"kernel_batch%d\": {\"median_ms\": %.4f},\n", batch, iha::percentile(o_batch, 50));
    printStage("download", o_down);
    printStage("wall", o_wall, true);
    std::printf("  },\n");
#ifdef IHA_BENCH_CUDA
    std::printf("  \"cuda\": {\n");
    printStage("upload", c_up);
    printStage("kernel", c_k);
    std::printf("    \"kernel_batch%d\": {\"median_ms\": %.4f},\n", batch, iha::percentile(c_batch, 50));
    printStage("download", c_down);
    printStage("wall", c_wall, true);
    std::printf("  },\n");
#endif
    std::printf("  \"diff\": {\n");
#ifdef IHA_BENCH_CUDA
    printDiff("opencl_vs_cpu", compare(out_ocl, ref), n_out);
    printDiff("cuda_vs_cpu", compare(out_cuda, ref), n_out);
    printDiff("opencl_vs_cuda", compare(out_ocl, out_cuda), n_out, true);
#else
    printDiff("opencl_vs_cpu", compare(out_ocl, ref), n_out, true);
#endif
    std::printf("  }\n}\n");

#ifdef IHA_BENCH_CUDA
    for (auto& ev : e) cudaEventDestroy(ev);
    cudaStreamDestroy(s);
    cudaFree(d_img);
    cudaFree(d_out);
#endif
    return 0;
} catch (const std::exception& ex) {
    std::cerr << "hata: " << ex.what() << "\n";
    return 1;
}
