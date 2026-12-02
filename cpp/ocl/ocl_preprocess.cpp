#define CL_TARGET_OPENCL_VERSION 120
#ifdef __APPLE__
#include <OpenCL/opencl.h>
#else
#include <CL/cl.h>
#endif

#include "iha/ocl_preprocess.hpp"

#include <stdexcept>
#include <string>
#include <vector>

#include "letterbox_kernel.hpp"

namespace iha {

namespace {

void check(cl_int err, const char* what) {
    if (err != CL_SUCCESS) throw std::runtime_error(std::string("OpenCL: ") + what + " (hata " + std::to_string(err) + ")");
}

std::string deviceInfoStr(cl_device_id d, cl_device_info what) {
    size_t n = 0;
    clGetDeviceInfo(d, what, 0, nullptr, &n);
    std::string s(n, '\0');
    clGetDeviceInfo(d, what, n, s.data(), nullptr);
    while (!s.empty() && s.back() == '\0') s.pop_back();
    return s;
}

std::string platformInfoStr(cl_platform_id p, cl_platform_info what) {
    size_t n = 0;
    clGetPlatformInfo(p, what, 0, nullptr, &n);
    std::string s(n, '\0');
    clGetPlatformInfo(p, what, n, s.data(), nullptr);
    while (!s.empty() && s.back() == '\0') s.pop_back();
    return s;
}

std::vector<cl_platform_id> platforms() {
    cl_uint n = 0;
    if (clGetPlatformIDs(0, nullptr, &n) != CL_SUCCESS || n == 0) return {};
    std::vector<cl_platform_id> v(n);
    clGetPlatformIDs(n, v.data(), nullptr);
    return v;
}

// Istenen turde ilk cihaz; PreferGpu'da GPU yoksa herhangi bir cihaza duser.
bool pickDevice(OclLetterbox::Device pref, cl_platform_id& plat, cl_device_id& dev) {
    const auto plats = platforms();
    const cl_device_type order[2] = {
        pref == OclLetterbox::Device::Cpu ? cl_device_type(CL_DEVICE_TYPE_CPU) : cl_device_type(CL_DEVICE_TYPE_GPU),
        pref == OclLetterbox::Device::Cpu ? cl_device_type(CL_DEVICE_TYPE_CPU) : cl_device_type(CL_DEVICE_TYPE_ALL)};
    for (const cl_device_type t : order) {
        for (cl_platform_id p : plats) {
            cl_uint n = 0;
            if (clGetDeviceIDs(p, t, 1, &dev, &n) == CL_SUCCESS && n > 0) {
                plat = p;
                return true;
            }
        }
    }
    return false;
}

double eventMs(cl_event e) {
    cl_ulong t0 = 0, t1 = 0;
    clGetEventProfilingInfo(e, CL_PROFILING_COMMAND_START, sizeof(t0), &t0, nullptr);
    clGetEventProfilingInfo(e, CL_PROFILING_COMMAND_END, sizeof(t1), &t1, nullptr);
    return static_cast<double>(t1 - t0) * 1e-6;
}

size_t roundUp(int v, size_t m) { return (static_cast<size_t>(v) + m - 1) / m * m; }

}  // namespace

struct OclLetterbox::Impl {
    cl_platform_id platform = nullptr;
    cl_device_id device = nullptr;
    cl_context ctx = nullptr;
    cl_command_queue queue = nullptr;
    cl_program program = nullptr;
    cl_kernel kernel = nullptr;
    cl_mem d_src = nullptr, d_dst = nullptr;
    size_t src_bytes = 0;
    int src_w = 0, src_h = 0;
    size_t global[2] = {0, 0};

    ~Impl() {
        if (d_src) clReleaseMemObject(d_src);
        if (d_dst) clReleaseMemObject(d_dst);
        if (kernel) clReleaseKernel(kernel);
        if (program) clReleaseProgram(program);
        if (queue) clReleaseCommandQueue(queue);
        if (ctx) clReleaseContext(ctx);
    }
};

bool OclLetterbox::available() {
    cl_platform_id p;
    cl_device_id d;
    return pickDevice(Device::PreferGpu, p, d);
}

OclLetterbox::OclLetterbox(int dst_w, int dst_h, Device pref) : p_(std::make_unique<Impl>()), dst_w_(dst_w), dst_h_(dst_h) {
    if (!pickDevice(pref, p_->platform, p_->device)) throw std::runtime_error("OpenCL cihazi bulunamadi");
    cl_int err = CL_SUCCESS;
    p_->ctx = clCreateContext(nullptr, 1, &p_->device, nullptr, nullptr, &err);
    check(err, "clCreateContext");
    p_->queue = clCreateCommandQueue(p_->ctx, p_->device, CL_QUEUE_PROFILING_ENABLE, &err);
    check(err, "clCreateCommandQueue");

    const char* src = ocl::kLetterboxSource;
    p_->program = clCreateProgramWithSource(p_->ctx, 1, &src, nullptr, &err);
    check(err, "clCreateProgramWithSource");
    // CUDA varsayilani (prec-div) gibi IEEE bolme: cihaz destekliyorsa iste.
    cl_device_fp_config fp = 0;
    clGetDeviceInfo(p_->device, CL_DEVICE_SINGLE_FP_CONFIG, sizeof(fp), &fp, nullptr);
    const char* opts = (fp & CL_FP_CORRECTLY_ROUNDED_DIVIDE_SQRT) ? "-cl-fp32-correctly-rounded-divide-sqrt" : "";
    if (clBuildProgram(p_->program, 1, &p_->device, opts, nullptr, nullptr) != CL_SUCCESS) {
        size_t n = 0;
        clGetProgramBuildInfo(p_->program, p_->device, CL_PROGRAM_BUILD_LOG, 0, nullptr, &n);
        std::string log(n, '\0');
        clGetProgramBuildInfo(p_->program, p_->device, CL_PROGRAM_BUILD_LOG, n, log.data(), nullptr);
        throw std::runtime_error("OpenCL cekirdegi derlenemedi:\n" + log);
    }
    p_->kernel = clCreateKernel(p_->program, "letterbox", &err);
    check(err, "clCreateKernel");
    p_->d_dst = clCreateBuffer(p_->ctx, CL_MEM_WRITE_ONLY, sizeof(float) * 3 * static_cast<size_t>(dst_w) * static_cast<size_t>(dst_h),
                               nullptr, &err);
    check(err, "clCreateBuffer(dst)");
}

OclLetterbox::~OclLetterbox() = default;

std::string OclLetterbox::deviceName() const { return deviceInfoStr(p_->device, CL_DEVICE_NAME); }
std::string OclLetterbox::platformName() const { return platformInfoStr(p_->platform, CL_PLATFORM_NAME); }

OclLetterbox::Timing OclLetterbox::run(const std::uint8_t* bgr, int src_w, int src_h, int src_pitch, float* dst) {
    const size_t bytes = static_cast<size_t>(src_pitch) * static_cast<size_t>(src_h);
    cl_int err = CL_SUCCESS;
    if (bytes != p_->src_bytes || src_w != p_->src_w || src_h != p_->src_h) {
        if (p_->d_src) clReleaseMemObject(p_->d_src);
        p_->d_src = clCreateBuffer(p_->ctx, CL_MEM_READ_ONLY, bytes, nullptr, &err);
        check(err, "clCreateBuffer(src)");
        p_->src_bytes = bytes;
        p_->src_w = src_w;
        p_->src_h = src_h;
        lb_ = Letterbox::compute(src_w, src_h, dst_w_, dst_h_);
    }

    cl_kernel k = p_->kernel;
    cl_uint a = 0;
    check(clSetKernelArg(k, a++, sizeof(cl_mem), &p_->d_src), "arg src");
    check(clSetKernelArg(k, a++, sizeof(int), &src_w), "arg src_w");
    check(clSetKernelArg(k, a++, sizeof(int), &src_h), "arg src_h");
    check(clSetKernelArg(k, a++, sizeof(int), &src_pitch), "arg src_pitch");
    check(clSetKernelArg(k, a++, sizeof(cl_mem), &p_->d_dst), "arg dst");
    check(clSetKernelArg(k, a++, sizeof(int), &dst_w_), "arg dst_w");
    check(clSetKernelArg(k, a++, sizeof(int), &dst_h_), "arg dst_h");
    check(clSetKernelArg(k, a++, sizeof(int), &lb_.new_w), "arg new_w");
    check(clSetKernelArg(k, a++, sizeof(int), &lb_.new_h), "arg new_h");
    check(clSetKernelArg(k, a++, sizeof(int), &lb_.left), "arg left");
    check(clSetKernelArg(k, a++, sizeof(int), &lb_.top), "arg top");

    // CUDA ile ayni 32x8 blok; OpenCL 1.2 genel boyutun yerel boyutun kati olmasini ister.
    const size_t local[2] = {32, 8};
    const size_t global[2] = {roundUp(dst_w_, local[0]), roundUp(dst_h_, local[1])};
    const size_t out_bytes = sizeof(float) * 3 * static_cast<size_t>(dst_w_) * static_cast<size_t>(dst_h_);

    p_->global[0] = global[0];
    p_->global[1] = global[1];
    cl_event ev[3] = {nullptr, nullptr, nullptr};
    check(clEnqueueWriteBuffer(p_->queue, p_->d_src, CL_FALSE, 0, bytes, bgr, 0, nullptr, &ev[0]), "yukleme");
    check(clEnqueueNDRangeKernel(p_->queue, k, 2, nullptr, global, local, 1, &ev[0], &ev[1]), "cekirdek");
    check(clEnqueueReadBuffer(p_->queue, p_->d_dst, CL_TRUE, 0, out_bytes, dst, 1, &ev[1], &ev[2]), "indirme");

    Timing t;
    t.upload_ms = eventMs(ev[0]);
    t.kernel_ms = eventMs(ev[1]);
    t.download_ms = eventMs(ev[2]);
    for (cl_event e : ev) clReleaseEvent(e);
    return t;
}

double OclLetterbox::kernelThroughputMs(int repeats) {
    if (p_->global[0] == 0) throw std::logic_error("once run() cagrilmali");
    const size_t local[2] = {32, 8};
    cl_event first = nullptr, last = nullptr;
    for (int i = 0; i < repeats; ++i) {
        cl_event* e = i == 0 ? &first : (i == repeats - 1 ? &last : nullptr);
        check(clEnqueueNDRangeKernel(p_->queue, p_->kernel, 2, nullptr, p_->global, local, 0, nullptr, e), "cekirdek");
    }
    check(clFinish(p_->queue), "clFinish");
    cl_ulong t0 = 0, t1 = 0;
    clGetEventProfilingInfo(first, CL_PROFILING_COMMAND_START, sizeof(t0), &t0, nullptr);
    clGetEventProfilingInfo(last ? last : first, CL_PROFILING_COMMAND_END, sizeof(t1), &t1, nullptr);
    clReleaseEvent(first);
    if (last) clReleaseEvent(last);
    return static_cast<double>(t1 - t0) * 1e-6 / repeats;
}

}  // namespace iha
