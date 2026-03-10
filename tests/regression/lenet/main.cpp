// LeNet-5 inference host driver for Vortex GPGPU
//
// Architecture (MNIST-style, 32×32 single-channel input):
//   C1  Conv2D 1→6  ch, 5×5, valid  → 28×28×6  + ReLU
//   S2  AvgPool 2×2                  → 14×14×6
//   C3  Conv2D 6→16 ch, 5×5, valid  → 10×10×16 + ReLU
//   S4  AvgPool 2×2                  → 5×5×16
//   FC1 Linear 400→120               + ReLU
//   FC2 Linear 120→84                + ReLU
//   FC3 Linear 84→10  (logits)
//
// The same kernel binary is used for every layer: the host calls vx_start()
// once per layer, passing updated kernel_arg_t arguments.
//
// Build & run:
//   make
//   make run-simx

#include <iostream>
#include <vector>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <unistd.h>
#include <chrono>
#include <vortex.h>
#include "common.h"

#define FLOAT_TOL 1e-2f   // tolerance for floating-point comparison

#define RT_CHECK(_expr)                                               \
  do {                                                                \
    int _ret = (_expr);                                               \
    if (_ret != 0) {                                                  \
      printf("Error: '%s' returned %d!\n", #_expr, _ret);            \
      cleanup();                                                      \
      exit(-1);                                                       \
    }                                                                 \
  } while (false)

// ---------------------------------------------------------------------------
// Global device state (for cleanup)
// ---------------------------------------------------------------------------
static vx_device_h g_device    = nullptr;
static vx_buffer_h g_krnl_buf  = nullptr;

// Intermediate feature-map device buffers
static vx_buffer_h g_input_buf = nullptr;
static vx_buffer_h g_c1_buf    = nullptr;
static vx_buffer_h g_s2_buf    = nullptr;
static vx_buffer_h g_c3_buf    = nullptr;
static vx_buffer_h g_s4_buf    = nullptr;
static vx_buffer_h g_fc1_buf   = nullptr;
static vx_buffer_h g_fc2_buf   = nullptr;
static vx_buffer_h g_fc3_buf   = nullptr;

// Weight / bias device buffers
static vx_buffer_h g_c1w_buf   = nullptr;
static vx_buffer_h g_c1b_buf   = nullptr;
static vx_buffer_h g_c3w_buf   = nullptr;
static vx_buffer_h g_c3b_buf   = nullptr;
static vx_buffer_h g_fc1w_buf  = nullptr;
static vx_buffer_h g_fc1b_buf  = nullptr;
static vx_buffer_h g_fc2w_buf  = nullptr;
static vx_buffer_h g_fc2b_buf  = nullptr;
static vx_buffer_h g_fc3w_buf  = nullptr;
static vx_buffer_h g_fc3b_buf  = nullptr;

static void cleanup() {
    if (!g_device) return;
    auto free = [](vx_buffer_h &b) { if (b) { vx_mem_free(b); b = nullptr; } };
    free(g_input_buf); free(g_c1_buf);  free(g_s2_buf);
    free(g_c3_buf);    free(g_s4_buf);  free(g_fc1_buf);
    free(g_fc2_buf);   free(g_fc3_buf);
    free(g_c1w_buf);   free(g_c1b_buf);
    free(g_c3w_buf);   free(g_c3b_buf);
    free(g_fc1w_buf);  free(g_fc1b_buf);
    free(g_fc2w_buf);  free(g_fc2b_buf);
    free(g_fc3w_buf);  free(g_fc3b_buf);
    free(g_krnl_buf);
    vx_dev_close(g_device);
    g_device = nullptr;
}

// ---------------------------------------------------------------------------
// Helper: upload args, run one pass, wait, free args buffer
// ---------------------------------------------------------------------------
static void run_layer(const char* name, const kernel_arg_t& arg) {
    vx_buffer_h args_buf = nullptr;
    RT_CHECK(vx_upload_bytes(g_device, &arg, sizeof(arg), &args_buf));
    printf("  running %s ...\n", name);
    RT_CHECK(vx_start(g_device, g_krnl_buf, args_buf));
    RT_CHECK(vx_ready_wait(g_device, VX_MAX_TIMEOUT));
    vx_mem_free(args_buf);
}

// ---------------------------------------------------------------------------
// Helper: small random float in [-0.1, 0.1]
// ---------------------------------------------------------------------------
static float randf() {
    return (static_cast<float>(rand()) / RAND_MAX - 0.5f) * 0.2f;
}

// ---------------------------------------------------------------------------
// CPU reference implementations
// ---------------------------------------------------------------------------

static void cpu_conv2d(const float* input, const float* weight, const float* bias,
                       float* output,
                       int IC, int OC, int IH, int IW, int KH, int KW,
                       bool relu) {
    int OH = IH - KH + 1;
    int OW = IW - KW + 1;
    for (int oc = 0; oc < OC; ++oc) {
        for (int oh = 0; oh < OH; ++oh) {
            for (int ow = 0; ow < OW; ++ow) {
                float sum = bias[oc];
                for (int ic = 0; ic < IC; ++ic)
                    for (int kh = 0; kh < KH; ++kh)
                        for (int kw = 0; kw < KW; ++kw)
                            sum += input[ic*IH*IW + (oh+kh)*IW + (ow+kw)]
                                 * weight[oc*IC*KH*KW + ic*KH*KW + kh*KW + kw];
                if (relu && sum < 0.0f) sum = 0.0f;
                output[oc*OH*OW + oh*OW + ow] = sum;
            }
        }
    }
}

static void cpu_avgpool(const float* input, float* output,
                        int C, int IH, int IW, int P) {
    int OH = IH / P;
    int OW = IW / P;
    float inv = 1.0f / (float)(P * P);
    for (int c = 0; c < C; ++c) {
        for (int oh = 0; oh < OH; ++oh) {
            for (int ow = 0; ow < OW; ++ow) {
                float sum = 0.0f;
                for (int ph = 0; ph < P; ++ph)
                    for (int pw = 0; pw < P; ++pw)
                        sum += input[c*IH*IW + (oh*P+ph)*IW + (ow*P+pw)];
                output[c*OH*OW + oh*OW + ow] = sum * inv;
            }
        }
    }
}

static void cpu_fc(const float* input, const float* weight, const float* bias,
                   float* output, int in_sz, int out_sz, bool relu) {
    for (int o = 0; o < out_sz; ++o) {
        float sum = bias[o];
        for (int i = 0; i < in_sz; ++i)
            sum += input[i] * weight[o * in_sz + i];
        if (relu && sum < 0.0f) sum = 0.0f;
        output[o] = sum;
    }
}

// ---------------------------------------------------------------------------
// Comparison helper
// ---------------------------------------------------------------------------
static int compare(const char* layer, const float* gpu, const float* cpu,
                   int n, float tol) {
    int errors = 0;
    for (int i = 0; i < n; ++i) {
        if (std::fabs(gpu[i] - cpu[i]) > tol) {
            if (errors < 10)
                printf("  [%s] mismatch at [%d]: gpu=%f  cpu=%f\n",
                       layer, i, gpu[i], cpu[i]);
            ++errors;
        }
    }
    if (errors == 0)
        printf("  [%s] OK (%d elements)\n", layer, n);
    else
        printf("  [%s] FAIL: %d / %d mismatches\n", layer, errors, n);
    return errors;
}

// ---------------------------------------------------------------------------
// main()
// ---------------------------------------------------------------------------
static const char* kernel_file = "kernel.vxbin";

static void show_usage() {
    std::cout << "LeNet-5 inference on Vortex GPGPU\n"
              << "Usage: [-k kernel_file] [-h]\n";
}

int main(int argc, char* argv[]) {
    int c;
    while ((c = getopt(argc, argv, "k:h")) != -1) {
        switch (c) {
        case 'k': kernel_file = optarg; break;
        case 'h': show_usage(); return 0;
        default:  show_usage(); return -1;
        }
    }

    std::srand(42);

    // -----------------------------------------------------------------------
    // Open device
    // -----------------------------------------------------------------------
    printf("Opening Vortex device ...\n");
    RT_CHECK(vx_dev_open(&g_device));

    // -----------------------------------------------------------------------
    // Allocate & initialise weights / biases on the host, then upload
    // -----------------------------------------------------------------------
    // C1 weights: [6][1][5][5] = 150 floats
    std::vector<float> h_c1w(C1_OC * IN_C * C1_K * C1_K);
    std::vector<float> h_c1b(C1_OC);
    for (auto& v : h_c1w) v = randf();
    for (auto& v : h_c1b) v = randf();

    // C3 weights: [16][6][5][5] = 2400 floats
    std::vector<float> h_c3w(C3_OC * C1_OC * C3_K * C3_K);
    std::vector<float> h_c3b(C3_OC);
    for (auto& v : h_c3w) v = randf();
    for (auto& v : h_c3b) v = randf();

    // FC1 weights: [120][400] = 48000 floats
    std::vector<float> h_fc1w(FC1_O * FC1_I);
    std::vector<float> h_fc1b(FC1_O);
    for (auto& v : h_fc1w) v = randf();
    for (auto& v : h_fc1b) v = randf();

    // FC2 weights: [84][120] = 10080 floats
    std::vector<float> h_fc2w(FC2_O * FC2_I);
    std::vector<float> h_fc2b(FC2_O);
    for (auto& v : h_fc2w) v = randf();
    for (auto& v : h_fc2b) v = randf();

    // FC3 weights: [10][84] = 840 floats
    std::vector<float> h_fc3w(FC3_O * FC3_I);
    std::vector<float> h_fc3b(FC3_O);
    for (auto& v : h_fc3w) v = randf();
    for (auto& v : h_fc3b) v = randf();

    // Random input image [1][32][32]
    std::vector<float> h_input(IN_C * IN_H * IN_W);
    for (auto& v : h_input) v = static_cast<float>(rand()) / RAND_MAX;

    // -----------------------------------------------------------------------
    // Allocate device buffers (feature maps + weights)
    // -----------------------------------------------------------------------
    printf("Allocating device memory ...\n");

    auto alloc_rw = [&](vx_buffer_h& buf, size_t bytes) {
        RT_CHECK(vx_mem_alloc(g_device, bytes, VX_MEM_READ_WRITE, &buf));
    };
    auto alloc_ro = [&](vx_buffer_h& buf, size_t bytes) {
        RT_CHECK(vx_mem_alloc(g_device, bytes, VX_MEM_READ, &buf));
    };

    alloc_rw(g_input_buf, h_input.size()  * sizeof(float));
    alloc_rw(g_c1_buf,    C1_OC * C1_OH * C1_OW * sizeof(float));
    alloc_rw(g_s2_buf,    C1_OC * S2_OH * S2_OW * sizeof(float));
    alloc_rw(g_c3_buf,    C3_OC * C3_OH * C3_OW * sizeof(float));
    alloc_rw(g_s4_buf,    C3_OC * S4_OH * S4_OW * sizeof(float));
    alloc_rw(g_fc1_buf,   FC1_O * sizeof(float));
    alloc_rw(g_fc2_buf,   FC2_O * sizeof(float));
    alloc_rw(g_fc3_buf,   FC3_O * sizeof(float));

    alloc_ro(g_c1w_buf,   h_c1w.size()  * sizeof(float));
    alloc_ro(g_c1b_buf,   h_c1b.size()  * sizeof(float));
    alloc_ro(g_c3w_buf,   h_c3w.size()  * sizeof(float));
    alloc_ro(g_c3b_buf,   h_c3b.size()  * sizeof(float));
    alloc_ro(g_fc1w_buf,  h_fc1w.size() * sizeof(float));
    alloc_ro(g_fc1b_buf,  h_fc1b.size() * sizeof(float));
    alloc_ro(g_fc2w_buf,  h_fc2w.size() * sizeof(float));
    alloc_ro(g_fc2b_buf,  h_fc2b.size() * sizeof(float));
    alloc_ro(g_fc3w_buf,  h_fc3w.size() * sizeof(float));
    alloc_ro(g_fc3b_buf,  h_fc3b.size() * sizeof(float));

    // -----------------------------------------------------------------------
    // Upload data to device
    // -----------------------------------------------------------------------
    printf("Uploading weights and input ...\n");

    auto upload = [&](vx_buffer_h buf, const std::vector<float>& v) {
        RT_CHECK(vx_copy_to_dev(buf, v.data(), 0, v.size() * sizeof(float)));
    };
    upload(g_input_buf, h_input);
    upload(g_c1w_buf,  h_c1w);
    upload(g_c1b_buf,  h_c1b);
    upload(g_c3w_buf,  h_c3w);
    upload(g_c3b_buf,  h_c3b);
    upload(g_fc1w_buf, h_fc1w);
    upload(g_fc1b_buf, h_fc1b);
    upload(g_fc2w_buf, h_fc2w);
    upload(g_fc2b_buf, h_fc2b);
    upload(g_fc3w_buf, h_fc3w);
    upload(g_fc3b_buf, h_fc3b);

    // -----------------------------------------------------------------------
    // Upload kernel binary
    // -----------------------------------------------------------------------
    printf("Uploading kernel binary: %s\n", kernel_file);
    RT_CHECK(vx_upload_kernel_file(g_device, kernel_file, &g_krnl_buf));

    // Helper to read a device address
    auto dev_addr = [](vx_buffer_h buf) -> uint64_t {
        uint64_t a = 0;
        vx_mem_address(buf, &a);
        return a;
    };

    // -----------------------------------------------------------------------
    // Run forward pass layer by layer
    // -----------------------------------------------------------------------
    printf("\n=== LeNet-5 forward pass ===\n");
    auto t0 = std::chrono::high_resolution_clock::now();

    kernel_arg_t arg{};

    // --- C1: Conv2D 1→6, 5×5, ReLU ---
    arg.task_type   = TASK_CONV2D;
    arg.num_tasks   = C1_OC * C1_OH * C1_OW;
    arg.in_ch       = IN_C;
    arg.out_ch      = C1_OC;
    arg.in_h        = IN_H;
    arg.in_w        = IN_W;
    arg.out_h       = C1_OH;
    arg.out_w       = C1_OW;
    arg.kernel_h    = C1_K;
    arg.kernel_w    = C1_K;
    arg.apply_relu  = 1;
    arg.input_addr  = dev_addr(g_input_buf);
    arg.weight_addr = dev_addr(g_c1w_buf);
    arg.bias_addr   = dev_addr(g_c1b_buf);
    arg.output_addr = dev_addr(g_c1_buf);
    run_layer("C1 Conv2D(1→6, 5x5) + ReLU", arg);

    // --- S2: AvgPool 2×2 ---
    arg.task_type   = TASK_AVGPOOL;
    arg.num_tasks   = C1_OC * S2_OH * S2_OW;
    arg.in_ch       = C1_OC;
    arg.in_h        = C1_OH;
    arg.in_w        = C1_OW;
    arg.out_h       = S2_OH;
    arg.out_w       = S2_OW;
    arg.pool_size   = 2;
    arg.apply_relu  = 0;
    arg.input_addr  = dev_addr(g_c1_buf);
    arg.output_addr = dev_addr(g_s2_buf);
    run_layer("S2 AvgPool(2x2)", arg);

    // --- C3: Conv2D 6→16, 5×5, ReLU ---
    arg.task_type   = TASK_CONV2D;
    arg.num_tasks   = C3_OC * C3_OH * C3_OW;
    arg.in_ch       = C1_OC;
    arg.out_ch      = C3_OC;
    arg.in_h        = S2_OH;
    arg.in_w        = S2_OW;
    arg.out_h       = C3_OH;
    arg.out_w       = C3_OW;
    arg.kernel_h    = C3_K;
    arg.kernel_w    = C3_K;
    arg.apply_relu  = 1;
    arg.input_addr  = dev_addr(g_s2_buf);
    arg.weight_addr = dev_addr(g_c3w_buf);
    arg.bias_addr   = dev_addr(g_c3b_buf);
    arg.output_addr = dev_addr(g_c3_buf);
    run_layer("C3 Conv2D(6→16, 5x5) + ReLU", arg);

    // --- S4: AvgPool 2×2 ---
    arg.task_type   = TASK_AVGPOOL;
    arg.num_tasks   = C3_OC * S4_OH * S4_OW;
    arg.in_ch       = C3_OC;
    arg.in_h        = C3_OH;
    arg.in_w        = C3_OW;
    arg.out_h       = S4_OH;
    arg.out_w       = S4_OW;
    arg.pool_size   = 2;
    arg.apply_relu  = 0;
    arg.input_addr  = dev_addr(g_c3_buf);
    arg.output_addr = dev_addr(g_s4_buf);
    run_layer("S4 AvgPool(2x2)", arg);

    // --- FC1: 400→120, ReLU ---
    arg.task_type   = TASK_FC;
    arg.num_tasks   = FC1_O;
    arg.fc_in       = FC1_I;
    arg.fc_out      = FC1_O;
    arg.apply_relu  = 1;
    arg.input_addr  = dev_addr(g_s4_buf);
    arg.weight_addr = dev_addr(g_fc1w_buf);
    arg.bias_addr   = dev_addr(g_fc1b_buf);
    arg.output_addr = dev_addr(g_fc1_buf);
    run_layer("FC1 Linear(400→120) + ReLU", arg);

    // --- FC2: 120→84, ReLU ---
    arg.task_type   = TASK_FC;
    arg.num_tasks   = FC2_O;
    arg.fc_in       = FC2_I;
    arg.fc_out      = FC2_O;
    arg.apply_relu  = 1;
    arg.input_addr  = dev_addr(g_fc1_buf);
    arg.weight_addr = dev_addr(g_fc2w_buf);
    arg.bias_addr   = dev_addr(g_fc2b_buf);
    arg.output_addr = dev_addr(g_fc2_buf);
    run_layer("FC2 Linear(120→84) + ReLU", arg);

    // --- FC3: 84→10 (logits) ---
    arg.task_type   = TASK_FC;
    arg.num_tasks   = FC3_O;
    arg.fc_in       = FC3_I;
    arg.fc_out      = FC3_O;
    arg.apply_relu  = 0;
    arg.input_addr  = dev_addr(g_fc2_buf);
    arg.weight_addr = dev_addr(g_fc3w_buf);
    arg.bias_addr   = dev_addr(g_fc3b_buf);
    arg.output_addr = dev_addr(g_fc3_buf);
    run_layer("FC3 Linear(84→10)", arg);

    auto t1 = std::chrono::high_resolution_clock::now();
    double elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count();
    printf("\nGPU forward pass elapsed: %.1f ms\n\n", elapsed_ms);

    // -----------------------------------------------------------------------
    // Download all outputs from device
    // -----------------------------------------------------------------------
    printf("Downloading results ...\n");

    auto download = [&](vx_buffer_h buf, std::vector<float>& v) {
        RT_CHECK(vx_copy_from_dev(v.data(), buf, 0, v.size() * sizeof(float)));
    };

    std::vector<float> gpu_c1 (C1_OC * C1_OH * C1_OW);
    std::vector<float> gpu_s2 (C1_OC * S2_OH * S2_OW);
    std::vector<float> gpu_c3 (C3_OC * C3_OH * C3_OW);
    std::vector<float> gpu_s4 (C3_OC * S4_OH * S4_OW);
    std::vector<float> gpu_fc1(FC1_O);
    std::vector<float> gpu_fc2(FC2_O);
    std::vector<float> gpu_fc3(FC3_O);

    download(g_c1_buf,  gpu_c1);
    download(g_s2_buf,  gpu_s2);
    download(g_c3_buf,  gpu_c3);
    download(g_s4_buf,  gpu_s4);
    download(g_fc1_buf, gpu_fc1);
    download(g_fc2_buf, gpu_fc2);
    download(g_fc3_buf, gpu_fc3);

    // -----------------------------------------------------------------------
    // CPU reference forward pass
    // -----------------------------------------------------------------------
    printf("Running CPU reference ...\n");

    std::vector<float> ref_c1 (C1_OC * C1_OH * C1_OW);
    std::vector<float> ref_s2 (C1_OC * S2_OH * S2_OW);
    std::vector<float> ref_c3 (C3_OC * C3_OH * C3_OW);
    std::vector<float> ref_s4 (C3_OC * S4_OH * S4_OW);
    std::vector<float> ref_fc1(FC1_O);
    std::vector<float> ref_fc2(FC2_O);
    std::vector<float> ref_fc3(FC3_O);

    cpu_conv2d(h_input.data(),  h_c1w.data(), h_c1b.data(), ref_c1.data(),
               IN_C, C1_OC, IN_H, IN_W, C1_K, C1_K, true);
    cpu_avgpool(ref_c1.data(), ref_s2.data(), C1_OC, C1_OH, C1_OW, 2);
    cpu_conv2d(ref_s2.data(),   h_c3w.data(), h_c3b.data(), ref_c3.data(),
               C1_OC, C3_OC, S2_OH, S2_OW, C3_K, C3_K, true);
    cpu_avgpool(ref_c3.data(), ref_s4.data(), C3_OC, C3_OH, C3_OW, 2);
    cpu_fc(ref_s4.data(),  h_fc1w.data(), h_fc1b.data(), ref_fc1.data(),
           FC1_I, FC1_O, true);
    cpu_fc(ref_fc1.data(), h_fc2w.data(), h_fc2b.data(), ref_fc2.data(),
           FC2_I, FC2_O, true);
    cpu_fc(ref_fc2.data(), h_fc3w.data(), h_fc3b.data(), ref_fc3.data(),
           FC3_I, FC3_O, false);

    // -----------------------------------------------------------------------
    // Verify
    // -----------------------------------------------------------------------
    printf("\n=== Verification ===\n");
    int total_errors = 0;
    total_errors += compare("C1",  gpu_c1.data(),  ref_c1.data(),  (int)ref_c1.size(),  FLOAT_TOL);
    total_errors += compare("S2",  gpu_s2.data(),  ref_s2.data(),  (int)ref_s2.size(),  FLOAT_TOL);
    total_errors += compare("C3",  gpu_c3.data(),  ref_c3.data(),  (int)ref_c3.size(),  FLOAT_TOL);
    total_errors += compare("S4",  gpu_s4.data(),  ref_s4.data(),  (int)ref_s4.size(),  FLOAT_TOL);
    total_errors += compare("FC1", gpu_fc1.data(), ref_fc1.data(), (int)ref_fc1.size(), FLOAT_TOL);
    total_errors += compare("FC2", gpu_fc2.data(), ref_fc2.data(), (int)ref_fc2.size(), FLOAT_TOL);
    total_errors += compare("FC3", gpu_fc3.data(), ref_fc3.data(), (int)ref_fc3.size(), FLOAT_TOL);

    // -----------------------------------------------------------------------
    // Print final logits and predicted class
    // -----------------------------------------------------------------------
    printf("\n=== Output logits ===\n");
    for (int i = 0; i < FC3_O; ++i)
        printf("  class[%d] = %+.4f\n", i, gpu_fc3[i]);
    int pred = (int)(std::max_element(gpu_fc3.begin(), gpu_fc3.end()) - gpu_fc3.begin());
    printf("Predicted class: %d\n\n", pred);

    // -----------------------------------------------------------------------
    // Cleanup
    // -----------------------------------------------------------------------
    cleanup();

    if (total_errors != 0) {
        printf("Found %d errors — FAILED!\n", total_errors);
        return -1;
    }
    printf("PASSED!\n");
    return 0;
}
