// Q4c - 3x3 Gaussian blur on the GPU, one CUDA thread per pixel
// Needs stb_image.h and stb_image_write.h (public-domain single headers) in the same folder.
// Compile: nvcc -O2 -arch=sm_75 -o blur q4c_gaussian_blur.cu   (sm_75 = Tesla T4)
// Run:     ./blur input.jpg output.png
//
// Work division:
//  - The image is W x H pixels; every output pixel can be computed independently
//    (it only READS 9 input pixels and WRITES its own output pixel) -> no data race.
//  - A 2D grid of 16x16-thread blocks covers the image: thread (x, y) computes out[y*W + x].
//    gridDim = ceil(W/16) x ceil(H/16) -> for 3840x2160: 240 x 135 blocks = 8,294,400 threads.
//  - Border pixels (x = 0, x = W-1, y = 0, y = H-1) are skipped exactly like the
//    sequential code, so the output is bit-identical to the CPU version.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <vector>
#include <cuda_runtime.h>

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t err = (call);                                               \
        if (err != cudaSuccess) {                                               \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n",                    \
                         cudaGetErrorString(err), __FILE__, __LINE__);          \
            std::exit(1);                                                       \
        }                                                                       \
    } while (0)

// 3 x 3 Gaussian kernel in constant memory: read-only, cached, and broadcast
// to all threads of a warp because they read the same weight at the same time.
__constant__ int d_K[3][3] = {{1, 2, 1},
                              {2, 4, 2},
                              {1, 2, 1}};

// ---------------- GPU kernel: one thread = one output pixel ----------------
__global__ void gaussianBlurKernel(const uint8_t* in, uint8_t* out, int W, int H) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;   // column
    int y = blockIdx.y * blockDim.y + threadIdx.y;   // row
    if (x < 1 || y < 1 || x >= W - 1 || y >= H - 1) return;   // border + extra threads

    int sum = 0;
    for (int dy = -1; dy <= 1; dy++)
        for (int dx = -1; dx <= 1; dx++)
            sum += d_K[dy + 1][dx + 1] * in[(y + dy) * W + (x + dx)];
    out[y * W + x] = sum / 16;
}

// ---------------- CPU reference (the original sequential code) ----------------
const int K[3][3] = {{1, 2, 1}, {2, 4, 2}, {1, 2, 1}};
void gaussianBlurCPU(const uint8_t* in, uint8_t* out, int W, int H) {
    for (int y = 1; y < H - 1; y++)
        for (int x = 1; x < W - 1; x++) {
            int sum = 0;
            for (int dy = -1; dy <= 1; dy++)
                for (int dx = -1; dx <= 1; dx++)
                    sum += K[dy + 1][dx + 1] * in[(y + dy) * W + (x + dx)];
            out[y * W + x] = sum / 16;
        }
}

// ---------------- Host code ----------------
void gaussianBlur(const uint8_t* h_in, uint8_t* h_out, int W, int H, float* kernelMs) {
    size_t bytes = (size_t)W * H * sizeof(uint8_t);
    uint8_t *d_in = nullptr, *d_out = nullptr;

    CUDA_CHECK(cudaMalloc(&d_in, bytes));                                    // 1. allocate GPU memory
    CUDA_CHECK(cudaMalloc(&d_out, bytes));
    CUDA_CHECK(cudaMemcpy(d_in, h_in, bytes, cudaMemcpyHostToDevice));       // 2. copy input host -> device
    CUDA_CHECK(cudaMemset(d_out, 0, bytes));                                 //    border stays 0, as on the CPU

    dim3 block(16, 16);                                                      // 3. 256 threads per block
    dim3 grid((W + block.x - 1) / block.x, (H + block.y - 1) / block.y);     //    round up to cover all pixels

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start));
    gaussianBlurKernel<<<grid, block>>>(d_in, d_out, W, H);                  // 4. launch kernel
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaEventElapsedTime(kernelMs, start, stop));

    CUDA_CHECK(cudaMemcpy(h_out, d_out, bytes, cudaMemcpyDeviceToHost));     // 5. copy result device -> host

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(d_in));                                              // 6. free GPU memory
    CUDA_CHECK(cudaFree(d_out));
}

int main(int argc, char** argv) {
    const char* inPath  = (argc > 1) ? argv[1] : "input.jpg";
    const char* outPath = (argc > 2) ? argv[2] : "output_blur.png";

    // Load the image as 1 byte per pixel (grayscale), as the exam code assumes
    int W, H, channels;
    uint8_t* img = stbi_load(inPath, &W, &H, &channels, 1);
    if (!img) { std::cerr << "Cannot load " << inPath << ": " << stbi_failure_reason() << "\n"; return 1; }
    std::cout << "Loaded " << inPath << "  " << W << " x " << H << "\n";

    std::vector<uint8_t> in(img, img + (size_t)W * H), out(W * H, 0), ref(W * H, 0);
    stbi_image_free(img);

    float kernelMs = 0.0f;
    gaussianBlur(in.data(), out.data(), W, H, &kernelMs);

    // Verify against the sequential CPU version and time it
    cudaEvent_t c0, c1; cudaEventCreate(&c0); cudaEventCreate(&c1);
    cudaEventRecord(c0);
    gaussianBlurCPU(in.data(), ref.data(), W, H);
    cudaEventRecord(c1); cudaEventSynchronize(c1);
    float cpuMs = 0.0f; cudaEventElapsedTime(&cpuMs, c0, c1);

    size_t diff = 0;
    for (size_t i = 0; i < in.size(); i++) diff += (out[i] != ref[i]);
    std::cout << "centre = " << (int)out[(H / 2) * W + W / 2] << "\n";
    std::cout << "pixels different from CPU version = " << diff << "\n";
    std::cout << "CPU time = " << cpuMs << " ms,  GPU kernel time = " << kernelMs
              << " ms,  kernel speedup = " << cpuMs / kernelMs << "x\n";

    // Save grayscale input and blurred output so they can be shown side by side
    stbi_write_png("input_gray.png", W, H, 1, in.data(), W);
    stbi_write_png(outPath, W, H, 1, out.data(), W);
    std::cout << "Saved input_gray.png and " << outPath << "\n";
    return 0;
}
