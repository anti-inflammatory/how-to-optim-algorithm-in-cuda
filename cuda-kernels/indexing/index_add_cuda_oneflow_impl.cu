#include "oneflow/core/cuda/atomic.cuh"
#include "oneflow/core/common/util.h"
#include "oneflow/core/framework/framework.h"
#include "oneflow/core/kernel/new_kernel_util.h"
#include "oneflow/core/kernel/kernel_util.h"
#include "oneflow/core/ep/cuda/cuda_stream.h"

namespace oneflow {

namespace {
template<typename T, typename IndexT>
__global__ void index_add_cuda_kernel(
    const int64_t n,           // source 元素总数
    const T* input,            // 输入数据，本函数中未使用
    const IndexT* index,       // 索引数组
    const T* source,           // 待累加的数据
    T* output,                 // 输出数据
    const int64_t stride,      // 指定维度的步长
    const int64_t source_dim,  // source 指定维度的长度
    const int64_t delta,       // input 和 source 指定维度的长度差
    const float alpha) {       // 缩放系数
    
  // For x = flow.ones(5, 3)
  // source = flow.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]], dtype=flow.float)
  // index = flow.tensor([0, 4, 2])
  // dim = 0
  // We have:
  // stride = 3
  // source_dim = 3
  // stride * source_dim = 9
  // alpha = 1.0
  // delta = 5 - 3 = 2

  // For i = 8
  // pre_index = i / stride_source_dim = 8 / 9 = 0
  // dim_index = i % stride_source_dim / stride = 8 % 9 / 3 = 0
  // source_dim_idx = index[dim_index] = index[0] = 0
  // output_index = i + (delta * pre_index + source_dim_idx - dim_index) * stride = 9 + (2 * 0 + 0 -
  // 0) * 3 = 9 cuda::atomic::Add(output + output_index, static_cast<T>(alpha) * source[i])=>
  // output[9] += 1.0 * 9 = 10.0


  //如果指定某一个维度 dim，就可以把整个张量在逻辑上看成一个三维张量：[dim 之前的维度, dim 所在维度, dim 之后的维度]
  //source.shape = [P, S, K] 
  //output.shape = [P, D, K]
  //delta = D - S
  const int64_t stride_source_dim = stride * source_dim;  //每个外层分组大小
  CUDA_1D_KERNEL_LOOP(i, n) {
    int64_t pre_index = i / stride_source_dim;  //属于第几个外层分组
    int64_t dim_index = (i - pre_index * stride_source_dim) / stride;  //等价于i % stride_source_dim / stride，表示所在维度索引
    IndexT source_dim_idx = index[dim_index];  //确定对应累加到output的对应维度索引
    //对于source[p][j][k] ，i = p * S * K + j * K + k = pre_index * stride_source_dim + dim_index * stride + k
    //对于output[p][index[j]][k] ， output_index = p(S + delta)K + index[j]K + k = (pSK+jK+k)+p*delta*K+(index[j]-j)K=i+p*delta*K+(index[j]-j)K
    int64_t output_index = i + (delta * pre_index + source_dim_idx - dim_index) * stride;
    cuda::atomic::Add(output + output_index, static_cast<T>(alpha) * source[i]);
  }
}
};  // namespace

template<typename T>
class IndexAddGpuKernel final : public user_op::OpKernel {
 public:
  IndexAddGpuKernel() = default;
  ~IndexAddGpuKernel() = default;

 private:
  using user_op::OpKernel::Compute;
  void Compute(user_op::KernelComputeContext* ctx) const override {
    const user_op::Tensor* input = ctx->Tensor4ArgNameAndIndex("input", 0);
    const user_op::Tensor* index = ctx->Tensor4ArgNameAndIndex("index", 0);
    const user_op::Tensor* source = ctx->Tensor4ArgNameAndIndex("source", 0);
    user_op::Tensor* output = ctx->Tensor4ArgNameAndIndex("output", 0);
    const int64_t dim = ctx->Attr<int64_t>("dim");
    const float alpha = ctx->Attr<float>("alpha");
    const ShapeView& input_shape = input->shape_view();
    const ShapeView& source_shape = source->shape_view();
    std::vector<int64_t> input_stride(input->stride().begin(), input->stride().end());
    const int64_t stride = input_stride[dim];
    const int64_t source_dim = source_shape.At(dim);
    const int64_t delta = input_shape.At(dim) - source_dim;
    DataType index_dtype = index->data_type();
    const int32_t n = source->shape_view().elem_cnt();
    Memcpy<DeviceType::kCUDA>(
        ctx->stream(), output->mut_dptr<void>(), input->dptr<void>(),
        input->shape_view().elem_cnt() * GetSizeOfDataType(input->data_type()));
    if (GetSizeOfDataType(index_dtype) == 4) {
      RUN_CUDA_KERNEL((index_add_cuda_kernel<T, int32_t>), ctx->stream(), n, n, input->dptr<T>(),
                      index->dptr<int32_t>(), source->dptr<T>(), output->mut_dptr<T>(), stride,
                      source_dim, delta, alpha);
    } else {
      RUN_CUDA_KERNEL((index_add_cuda_kernel<T, int64_t>), ctx->stream(), n, n, input->dptr<T>(),
                      index->dptr<int64_t>(), source->dptr<T>(), output->mut_dptr<T>(), stride,
                      source_dim, delta, alpha);
    }
  }
  bool AlwaysComputeWhenAllOutputsEmpty() const override { return false; }
};

#define REGISTER_INDEX_ADD_CUDA_KERNEL(dtype)                          \
  REGISTER_USER_KERNEL("index_add")                                    \
      .SetCreateFn<IndexAddGpuKernel<dtype>>()                         \
      .SetIsMatchedHob((user_op::HobDeviceType() == DeviceType::kCUDA) \
                       && (user_op::HobDataType("output", 0) == GetDataType<dtype>::value));

REGISTER_INDEX_ADD_CUDA_KERNEL(float)
REGISTER_INDEX_ADD_CUDA_KERNEL(half)
REGISTER_INDEX_ADD_CUDA_KERNEL(double)

}  // namespace oneflow
