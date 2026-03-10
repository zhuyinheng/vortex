#ifndef _COMMON_H_
#define _COMMON_H_

#include <stdint.h>

// Task types dispatched by the kernel main()
#define TASK_CONV2D  0
#define TASK_AVGPOOL 1
#define TASK_FC      2

// Shared argument struct passed from host to device.
// All uint32_t fields come first so the four uint64_t addresses
// sit on a natural 8-byte boundary (14 × 4 = 56 bytes of prefix).
typedef struct {
    uint32_t task_type;   // TASK_CONV2D / TASK_AVGPOOL / TASK_FC
    uint32_t num_tasks;   // total 1-D thread count for vx_spawn_threads
    uint32_t in_ch;       // input channels (conv / pool)
    uint32_t out_ch;      // output channels (conv)
    uint32_t in_h;        // input height
    uint32_t in_w;        // input width
    uint32_t out_h;       // output height
    uint32_t out_w;       // output width
    uint32_t kernel_h;    // convolution kernel height
    uint32_t kernel_w;    // convolution kernel width
    uint32_t pool_size;   // pooling window size (square)
    uint32_t fc_in;       // FC: number of input features
    uint32_t fc_out;      // FC: number of output neurons
    uint32_t apply_relu;  // 1 = apply ReLU after the operation
    uint64_t input_addr;  // device address of input tensor
    uint64_t weight_addr; // device address of weight tensor (conv / FC)
    uint64_t bias_addr;   // device address of bias vector
    uint64_t output_addr; // device address of output tensor
} kernel_arg_t;

// ---------------------------------------------------------------------------
// LeNet-5 architecture dimensions (MNIST-style 32×32 single-channel input)
// ---------------------------------------------------------------------------
// Layer C1: Conv2D, 1→6 ch, 5×5 kernel, valid padding → 28×28×6
#define IN_H    32
#define IN_W    32
#define IN_C     1

#define C1_OC    6
#define C1_K     5
#define C1_OH   28    // 32 - 5 + 1
#define C1_OW   28

// Layer S2: AvgPool 2×2 → 14×14×6
#define S2_OH   14
#define S2_OW   14

// Layer C3: Conv2D, 6→16 ch, 5×5 kernel, valid padding → 10×10×16
#define C3_OC   16
#define C3_K     5
#define C3_OH   10    // 14 - 5 + 1
#define C3_OW   10

// Layer S4: AvgPool 2×2 → 5×5×16
#define S4_OH    5
#define S4_OW    5

// Layer FC1: 400 → 120
#define FC1_I  400    // 16 * 5 * 5
#define FC1_O  120

// Layer FC2: 120 → 84
#define FC2_I  120
#define FC2_O   84

// Layer FC3: 84 → 10 (output classes)
#define FC3_I   84
#define FC3_O   10

#endif // _COMMON_H_
