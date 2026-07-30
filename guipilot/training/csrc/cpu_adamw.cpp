#include <torch/extension.h>

#include <ATen/Parallel.h>
#include <ATen/cpu/vec/functional_bfloat16.h>
#include <ATen/cpu/vec/vec.h>
#include <c10/util/BFloat16.h>

#include <cmath>
#include <optional>
#include <sstream>
#include <tuple>

namespace {

void check_cpu_contiguous(const torch::Tensor& tensor, const char* name) {
  if (!tensor.device().is_cpu()) {
    std::ostringstream message;
    message << name << " must be a CPU tensor";
    throw std::runtime_error(message.str());
  }
  if (!tensor.is_contiguous()) {
    std::ostringstream message;
    message << name << " must be contiguous";
    throw std::runtime_error(message.str());
  }
}

void check_same_numel(
    const torch::Tensor& parameter,
    const torch::Tensor& gradient,
    const torch::Tensor& exp_avg,
    const torch::Tensor& exp_avg_sq) {
  const auto numel = parameter.numel();
  if (gradient.numel() != numel || exp_avg.numel() != numel || exp_avg_sq.numel() != numel) {
    throw std::runtime_error("AdamW tensors must have the same numel");
  }
}

}  // namespace

void adamw_bf16_grad_fp32_master_(
    torch::Tensor parameter,
    torch::Tensor gradient,
    torch::Tensor exp_avg,
    torch::Tensor exp_avg_sq,
    double beta1,
    double beta2,
    double eps,
    double step_size,
    double bias_correction2_sqrt,
    std::optional<double> weight_decay_scale) {
  check_cpu_contiguous(parameter, "parameter");
  check_cpu_contiguous(gradient, "gradient");
  check_cpu_contiguous(exp_avg, "exp_avg");
  check_cpu_contiguous(exp_avg_sq, "exp_avg_sq");
  check_same_numel(parameter, gradient, exp_avg, exp_avg_sq);

  if (parameter.scalar_type() != torch::kFloat32) {
    throw std::runtime_error("parameter must be float32");
  }
  if (gradient.scalar_type() != torch::kBFloat16) {
    throw std::runtime_error("gradient must be bfloat16");
  }
  if (exp_avg.scalar_type() != torch::kFloat32 || exp_avg_sq.scalar_type() != torch::kFloat32) {
    throw std::runtime_error("AdamW moments must be float32");
  }
  if (bias_correction2_sqrt <= 0.0) {
    throw std::runtime_error("bias_correction2_sqrt must be positive");
  }

  const auto numel = parameter.numel();
  if (numel == 0) {
    return;
  }

  auto* parameter_ptr = parameter.data_ptr<float>();
  const auto* gradient_ptr = gradient.data_ptr<c10::BFloat16>();
  auto* exp_avg_ptr = exp_avg.data_ptr<float>();
  auto* exp_avg_sq_ptr = exp_avg_sq.data_ptr<float>();

  const float beta1_f = static_cast<float>(beta1);
  const float beta2_f = static_cast<float>(beta2);
  const float one_minus_beta1 = static_cast<float>(1.0 - beta1);
  const float one_minus_beta2 = static_cast<float>(1.0 - beta2);
  const float eps_f = static_cast<float>(eps);
  const float step_size_f = static_cast<float>(step_size);
  const float bias_correction2_sqrt_f = static_cast<float>(bias_correction2_sqrt);
  const bool use_weight_decay = weight_decay_scale.has_value();
  const float weight_decay_scale_f = static_cast<float>(weight_decay_scale.value_or(1.0));

  at::parallel_for(0, numel, 8192, [&](int64_t begin, int64_t end) {
    using Vec = at::vec::Vectorized<float>;
    using BVec = at::vec::Vectorized<c10::BFloat16>;

    const Vec beta1_vec(beta1_f);
    const Vec beta2_vec(beta2_f);
    const Vec one_minus_beta1_vec(one_minus_beta1);
    const Vec one_minus_beta2_vec(one_minus_beta2);
    const Vec eps_vec(eps_f);
    const Vec step_size_vec(step_size_f);
    const Vec bias_correction2_sqrt_vec(bias_correction2_sqrt_f);
    const Vec weight_decay_scale_vec(weight_decay_scale_f);

    constexpr int64_t float_width = Vec::size();
    constexpr int64_t bf16_width = BVec::size();
    const int64_t vector_end = begin + ((end - begin) / bf16_width) * bf16_width;

    auto update_vec = [&](int64_t index, const Vec& grad_vec) {
      Vec parameter_vec = Vec::loadu(parameter_ptr + index);
      if (use_weight_decay) {
        parameter_vec = parameter_vec * weight_decay_scale_vec;
      }

      const Vec exp_avg_vec = Vec::loadu(exp_avg_ptr + index) * beta1_vec + grad_vec * one_minus_beta1_vec;
      const Vec exp_avg_sq_vec =
          Vec::loadu(exp_avg_sq_ptr + index) * beta2_vec + grad_vec * grad_vec * one_minus_beta2_vec;
      const Vec denom_vec = exp_avg_sq_vec.sqrt() / bias_correction2_sqrt_vec + eps_vec;
      const Vec parameter_out = parameter_vec - step_size_vec * exp_avg_vec / denom_vec;

      parameter_out.store(parameter_ptr + index);
      exp_avg_vec.store(exp_avg_ptr + index);
      exp_avg_sq_vec.store(exp_avg_sq_ptr + index);
    };

    for (int64_t index = begin; index < vector_end; index += bf16_width) {
      const BVec gradient_bf16 = BVec::loadu(gradient_ptr + index);
      Vec grad_first;
      Vec grad_second;
      std::tie(grad_first, grad_second) = at::vec::convert_bfloat16_float(gradient_bf16);
      update_vec(index, grad_first);
      update_vec(index + float_width, grad_second);
    }

    for (int64_t index = vector_end; index < end; ++index) {
      const float grad = static_cast<float>(gradient_ptr[index]);
      float parameter_value = parameter_ptr[index];

      if (use_weight_decay) {
        parameter_value *= weight_decay_scale_f;
      }

      const float exp_avg_value = exp_avg_ptr[index] * beta1_f + grad * one_minus_beta1;
      const float exp_avg_sq_value = exp_avg_sq_ptr[index] * beta2_f + grad * grad * one_minus_beta2;
      const float denom = std::sqrt(exp_avg_sq_value) / bias_correction2_sqrt_f + eps_f;

      parameter_ptr[index] = parameter_value - step_size_f * exp_avg_value / denom;
      exp_avg_ptr[index] = exp_avg_value;
      exp_avg_sq_ptr[index] = exp_avg_sq_value;
    }
  });
}

void adamw_bf16_grad_fp32_master_tensors_(
    std::vector<torch::Tensor> parameters,
    std::vector<torch::Tensor> gradients,
    std::vector<torch::Tensor> exp_avgs,
    std::vector<torch::Tensor> exp_avg_sqs,
    double beta1,
    double beta2,
    double eps,
    double step_size,
    double bias_correction2_sqrt,
    std::optional<double> weight_decay_scale) {
  const auto tensor_count = parameters.size();
  if (gradients.size() != tensor_count || exp_avgs.size() != tensor_count || exp_avg_sqs.size() != tensor_count) {
    throw std::runtime_error("AdamW tensor lists must have the same length");
  }
  for (size_t index = 0; index < tensor_count; ++index) {
    adamw_bf16_grad_fp32_master_(
        parameters[index],
        gradients[index],
        exp_avgs[index],
        exp_avg_sqs[index],
        beta1,
        beta2,
        eps,
        step_size,
        bias_correction2_sqrt,
        weight_decay_scale);
  }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def(
      "adamw_bf16_grad_fp32_master_",
      &adamw_bf16_grad_fp32_master_,
      "Fused CPU AdamW update for bf16 gradients and fp32 master/moment tensors");
  module.def(
      "adamw_bf16_grad_fp32_master_tensors_",
      &adamw_bf16_grad_fp32_master_tensors_,
      "Fused CPU AdamW update for lists of bf16-gradient/fp32-master tensors");
}
