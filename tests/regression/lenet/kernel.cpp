// LeNet-5 inference kernels for Vortex GPGPU
//
// One kernel binary handles all layer types via a task_type dispatch.
// The host calls vx_start() once per layer with updated kernel_arg_t.
//
// Thread mapping: one block (= one thread with block_dim=null) per output
// element.  blockIdx.x is a flat 1-D index that each kernel decodes.

#include <vx_spawn.h>
#include "common.h"

// ---------------------------------------------------------------------------
// Conv2D kernel
//
// Tensor layout (channel-first / NCHW):
//   input   : [in_ch][in_h][in_w]
//   weight  : [out_ch][in_ch][kernel_h][kernel_w]
//   bias    : [out_ch]
//   output  : [out_ch][out_h][out_w]
//
// blockIdx.x encodes (oc, oh, ow):
//   ow = idx % out_w
//   oh = (idx / out_w) % out_h
//   oc = idx / (out_w * out_h)
// ---------------------------------------------------------------------------
void conv2d_body(kernel_arg_t* __UNIFORM__ arg) {
    auto input  = reinterpret_cast<float*>(arg->input_addr);
    auto weight = reinterpret_cast<float*>(arg->weight_addr);
    auto bias   = reinterpret_cast<float*>(arg->bias_addr);
    auto output = reinterpret_cast<float*>(arg->output_addr);

    uint32_t OC = arg->out_ch;
    uint32_t OH = arg->out_h;
    uint32_t OW = arg->out_w;
    uint32_t IC = arg->in_ch;
    uint32_t KH = arg->kernel_h;
    uint32_t KW = arg->kernel_w;
    uint32_t IH = arg->in_h;
    uint32_t IW = arg->in_w;
    (void)OC;

    // Decode 3-D position from the flat 1-D block index
    uint32_t idx = blockIdx.x;
    uint32_t ow  = idx % OW;  idx /= OW;
    uint32_t oh  = idx % OH;  idx /= OH;
    uint32_t oc  = idx;

    float sum = bias[oc];
    for (uint32_t ic = 0; ic < IC; ++ic) {
        uint32_t w_base = oc * IC * KH * KW + ic * KH * KW;
        uint32_t i_base = ic * IH * IW;
        for (uint32_t kh = 0; kh < KH; ++kh) {
            for (uint32_t kw = 0; kw < KW; ++kw) {
                float x = input[i_base + (oh + kh) * IW + (ow + kw)];
                float w = weight[w_base + kh * KW + kw];
                sum += x * w;
            }
        }
    }

    if (arg->apply_relu && sum < 0.0f) sum = 0.0f;
    output[oc * OH * OW + oh * OW + ow] = sum;
}

// ---------------------------------------------------------------------------
// Average pooling kernel (square, non-overlapping, stride == pool_size)
//
// Tensor layout:
//   input  : [ch][in_h][in_w]
//   output : [ch][out_h][out_w]   (out_h = in_h / pool_size)
//
// blockIdx.x encodes (c, oh, ow).
// ---------------------------------------------------------------------------
void avgpool_body(kernel_arg_t* __UNIFORM__ arg) {
    auto input  = reinterpret_cast<float*>(arg->input_addr);
    auto output = reinterpret_cast<float*>(arg->output_addr);

    uint32_t C   = arg->in_ch;
    uint32_t OH  = arg->out_h;
    uint32_t OW  = arg->out_w;
    uint32_t IH  = arg->in_h;
    uint32_t IW  = arg->in_w;
    uint32_t P   = arg->pool_size;
    (void)C;

    uint32_t idx = blockIdx.x;
    uint32_t ow  = idx % OW;  idx /= OW;
    uint32_t oh  = idx % OH;  idx /= OH;
    uint32_t c   = idx;

    float sum = 0.0f;
    uint32_t i_base = c * IH * IW;
    for (uint32_t ph = 0; ph < P; ++ph) {
        for (uint32_t pw = 0; pw < P; ++pw) {
            sum += input[i_base + (oh * P + ph) * IW + (ow * P + pw)];
        }
    }
    output[c * OH * OW + oh * OW + ow] = sum / (float)(P * P);
}

// ---------------------------------------------------------------------------
// Fully-connected (linear) kernel
//
// weight : [out][in]  (row-major)
// bias   : [out]
// input  : [in]
// output : [out]
//
// blockIdx.x = output neuron index.
// ---------------------------------------------------------------------------
void fc_body(kernel_arg_t* __UNIFORM__ arg) {
    auto input  = reinterpret_cast<float*>(arg->input_addr);
    auto weight = reinterpret_cast<float*>(arg->weight_addr);
    auto bias   = reinterpret_cast<float*>(arg->bias_addr);
    auto output = reinterpret_cast<float*>(arg->output_addr);

    uint32_t in_sz = arg->fc_in;
    uint32_t o     = blockIdx.x;  // output neuron index

    float sum = bias[o];
    uint32_t w_base = o * in_sz;
    for (uint32_t i = 0; i < in_sz; ++i) {
        sum += input[i] * weight[w_base + i];
    }

    if (arg->apply_relu && sum < 0.0f) sum = 0.0f;
    output[o] = sum;
}

// ---------------------------------------------------------------------------
// Kernel entry point
// The host passes a kernel_arg_t via VX_CSR_MSCRATCH.  We inspect task_type
// and spawn the matching kernel body across num_tasks threads.
// ---------------------------------------------------------------------------
int main() {
    kernel_arg_t* arg = (kernel_arg_t*)csr_read(VX_CSR_MSCRATCH);
    switch (arg->task_type) {
    case TASK_CONV2D:
        return vx_spawn_threads(1, &arg->num_tasks, nullptr,
                                (vx_kernel_func_cb)conv2d_body, arg);
    case TASK_AVGPOOL:
        return vx_spawn_threads(1, &arg->num_tasks, nullptr,
                                (vx_kernel_func_cb)avgpool_body, arg);
    case TASK_FC:
        return vx_spawn_threads(1, &arg->num_tasks, nullptr,
                                (vx_kernel_func_cb)fc_body, arg);
    default:
        return -1;
    }
}
