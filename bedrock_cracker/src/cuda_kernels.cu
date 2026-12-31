#include <cuda_runtime.h>
#include <cstdint>
#include <cstdlib>
#include <cstdio>

struct CheckObject {
    unsigned long long pos_hash;
    unsigned long long condition;
    unsigned long long offset;
};

static constexpr unsigned long long MASK48 = 0xFFFFFFFFFFFFULL;
static constexpr unsigned int THREADS = 256;
static thread_local char last_cuda_operation[128] = "CUDA initialization";

static void set_cuda_operation(const char *operation) {
    std::snprintf(last_cuda_operation, sizeof(last_cuda_operation), "%s", operation);
}

__global__ void make_roots(unsigned long long start, unsigned long long count,
                           unsigned long long *roots) {
    const unsigned long long index =
        static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < count) {
        roots[index] = start + (index << 12);
    }
}

__global__ void filter_stage(const unsigned long long *input,
                             unsigned long long input_count,
                             const CheckObject *checks,
                             unsigned long long check_count,
                             unsigned int lower_bits,
                             unsigned long long *output,
                             unsigned long long *output_count) {
    const unsigned long long index =
        static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= input_count) {
        return;
    }

    const unsigned long long seed = input[index];
    for (unsigned long long i = 0; i < check_count; ++i) {
        const CheckObject check = checks[i];
        const unsigned long long value =
            (((seed ^ check.pos_hash) * 0x5DEECE66DULL) + check.offset) & MASK48;
        if (value < check.condition) {
            return;
        }
    }

    if (lower_bits == 0) {
        const unsigned long long output_index = atomicAdd(output_count, 1ULL);
        output[output_index] = seed;
        return;
    }

    const unsigned long long split = 1ULL << (lower_bits - 1);
    const unsigned long long output_index = atomicAdd(output_count, 2ULL);
    output[output_index] = seed;
    output[output_index + 1] = seed + split;
}

static cudaError_t ensure_capacity(unsigned long long **buffer,
                                   unsigned long long *capacity,
                                   unsigned long long required,
                                   const char *label) {
    if (*capacity >= required) {
        return cudaSuccess;
    }
    if (*buffer != nullptr) {
        set_cuda_operation("cudaFree while growing a device buffer");
        cudaError_t status = cudaFree(*buffer);
        if (status != cudaSuccess) return status;
        *buffer = nullptr;
        *capacity = 0;
    }
    set_cuda_operation(label);
    cudaError_t status = cudaMalloc(
        reinterpret_cast<void **>(buffer),
        required * sizeof(unsigned long long));
    if (status == cudaSuccess) {
        *capacity = required;
    }
    return status;
}

extern "C" int cuda_filter_batch(
    unsigned long long start,
    unsigned long long root_count,
    const CheckObject *host_checks,
    const unsigned long long *stage_offsets,
    const unsigned long long *stage_counts,
    unsigned long long stage_count,
    unsigned long long **host_results,
    unsigned long long *result_count) {
    cudaError_t status = cudaSuccess;
    CheckObject *device_checks = nullptr;
    unsigned long long *first = nullptr;
    unsigned long long *second = nullptr;
    unsigned long long first_capacity = 0;
    unsigned long long second_capacity = 0;
    unsigned long long *device_count = nullptr;
    unsigned long long *input = nullptr;
    unsigned long long *output = nullptr;
    unsigned long long input_count = root_count;
    unsigned long long output_capacity = 0;

    *host_results = nullptr;
    *result_count = 0;

    unsigned long long total_checks = 0;
    for (unsigned long long i = 0; i < stage_count; ++i) {
        total_checks += stage_counts[i];
    }
    if (total_checks > 0) {
        set_cuda_operation("allocate device checks");
        status = cudaMalloc(reinterpret_cast<void **>(&device_checks),
                            total_checks * sizeof(CheckObject));
        if (status != cudaSuccess) goto cleanup;
        set_cuda_operation("copy checks to device");
        status = cudaMemcpy(device_checks, host_checks,
                            total_checks * sizeof(CheckObject),
                            cudaMemcpyHostToDevice);
        if (status != cudaSuccess) goto cleanup;
    }

    status = ensure_capacity(&first, &first_capacity, root_count,
                             "allocate initial root buffer");
    if (status != cudaSuccess) goto cleanup;
    status = ensure_capacity(&second, &second_capacity, root_count * 2,
                             "allocate initial output buffer");
    if (status != cudaSuccess) goto cleanup;
    set_cuda_operation("allocate device output counter");
    status = cudaMalloc(reinterpret_cast<void **>(&device_count),
                        sizeof(unsigned long long));
    if (status != cudaSuccess) goto cleanup;

    set_cuda_operation("launch root generation kernel");
    make_roots<<<static_cast<unsigned int>((root_count + THREADS - 1) / THREADS),
                 THREADS>>>(start, root_count, first);
    status = cudaGetLastError();
    if (status != cudaSuccess) goto cleanup;
    set_cuda_operation("synchronize root generation kernel");
    status = cudaDeviceSynchronize();
    if (status != cudaSuccess) goto cleanup;

    input = first;
    output = second;
    for (unsigned long long stage = 0; stage < stage_count; ++stage) {
        const unsigned long long multiplier = stage + 1 == stage_count ? 1 : 2;
        output_capacity = input_count * multiplier;
        const bool output_is_first = output == first;
        unsigned long long **output_buffer = output_is_first ? &first : &second;
        unsigned long long *output_buffer_capacity =
            output_is_first ? &first_capacity : &second_capacity;
        status = ensure_capacity(output_buffer, output_buffer_capacity,
                                 output_capacity, "grow stage output buffer");
        if (status != cudaSuccess) goto cleanup;
        output = *output_buffer;

        set_cuda_operation("reset stage output counter");
        status = cudaMemset(device_count, 0, sizeof(unsigned long long));
        if (status != cudaSuccess) goto cleanup;

        const CheckObject *stage_checks =
            stage_counts[stage] == 0 ? nullptr : device_checks + stage_offsets[stage];
        char operation[128];
        std::snprintf(operation, sizeof(operation), "launch filter kernel at stage %llu",
                      stage);
        set_cuda_operation(operation);
        filter_stage<<<static_cast<unsigned int>((input_count + THREADS - 1) / THREADS),
                       THREADS>>>(input, input_count, stage_checks,
                                  stage_counts[stage], 12 - stage,
                                  output, device_count);
        status = cudaGetLastError();
        if (status != cudaSuccess) goto cleanup;
        std::snprintf(operation, sizeof(operation),
                      "synchronize filter kernel at stage %llu", stage);
        set_cuda_operation(operation);
        status = cudaDeviceSynchronize();
        if (status != cudaSuccess) goto cleanup;
        set_cuda_operation("copy stage output count to host");
        status = cudaMemcpy(&input_count, device_count,
                            sizeof(unsigned long long), cudaMemcpyDeviceToHost);
        if (status != cudaSuccess) goto cleanup;

        unsigned long long *previous_input = input;
        input = output;
        output = previous_input;
        if (input_count == 0) {
            break;
        }
    }

    if (input_count > 0) {
        if (input_count > SIZE_MAX / sizeof(unsigned long long)) {
            status = cudaErrorMemoryAllocation;
            goto cleanup;
        }
        *host_results = static_cast<unsigned long long *>(
            std::malloc(input_count * sizeof(unsigned long long)));
        if (*host_results == nullptr) {
            status = cudaErrorMemoryAllocation;
            goto cleanup;
        }
        set_cuda_operation("copy search results to host");
        status = cudaMemcpy(*host_results, input,
                            input_count * sizeof(unsigned long long),
                            cudaMemcpyDeviceToHost);
        if (status != cudaSuccess) goto cleanup;
        *result_count = input_count;
    }

cleanup:
    if (device_count != nullptr) cudaFree(device_count);
    if (first != nullptr) cudaFree(first);
    if (second != nullptr) cudaFree(second);
    if (device_checks != nullptr) cudaFree(device_checks);
    if (status != cudaSuccess && *host_results != nullptr) {
        std::free(*host_results);
        *host_results = nullptr;
        *result_count = 0;
    }
    return static_cast<int>(status);
}

extern "C" void cuda_release_results(unsigned long long *results) {
    std::free(results);
}

extern "C" const char *cuda_error_message(int error) {
    static thread_local char message[256];
    std::snprintf(message, sizeof(message), "%s: %s", last_cuda_operation,
                  cudaGetErrorString(static_cast<cudaError_t>(error)));
    return message;
}
