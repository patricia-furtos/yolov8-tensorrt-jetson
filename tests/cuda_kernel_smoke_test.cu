#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>

#include "../cuda/postprocess.cu"
#include "../cuda/preprocess.cu"

#define CUDA_CHECK(call) \
    do { \
        cudaError_t error = (call); \
        if (error != cudaSuccess) { \
            std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, \
                cudaGetErrorString(error)); \
            return 1; \
        } \
    } while (0)

bool near(float actual, float expected) {
    return std::fabs(actual - expected) < 1e-5f;
}

int main() {
    const unsigned char input[] = {
        10, 20, 30, 40, 50, 60,
        70, 80, 90, 100, 110, 120,
    };
    unsigned char* device_input = nullptr;
    float* device_image = nullptr;
    float image[12] = {};
    CUDA_CHECK(cudaMalloc(&device_input, sizeof(input)));
    CUDA_CHECK(cudaMalloc(&device_image, sizeof(image)));
    CUDA_CHECK(cudaMemcpy(
        device_input, input, sizeof(input), cudaMemcpyHostToDevice
    ));

    launch_preprocess(device_input, device_image, 2, 2, 2, nullptr);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(
        image, device_image, sizeof(image), cudaMemcpyDeviceToHost
    ));
    if (!near(image[0], 30.0f / 255.0f)
        || !near(image[4], 20.0f / 255.0f)
        || !near(image[8], 10.0f / 255.0f)) {
        std::fprintf(stderr, "Preprocess channel conversion failed.\n");
        return 1;
    }

    const float detections[] = {
        10, 20, 30, 40, 0.9f, 2,
        0, 0, 1, 1, 0.1f, 1,
    };
    float* device_detections = nullptr;
    float* device_boxes = nullptr;
    float* device_scores = nullptr;
    int* device_classes = nullptr;
    int* device_count = nullptr;
    float boxes[8] = {};
    float scores[2] = {};
    int classes[2] = {};
    int count = 0;
    CUDA_CHECK(cudaMalloc(&device_detections, sizeof(detections)));
    CUDA_CHECK(cudaMalloc(&device_boxes, sizeof(boxes)));
    CUDA_CHECK(cudaMalloc(&device_scores, sizeof(scores)));
    CUDA_CHECK(cudaMalloc(&device_classes, sizeof(classes)));
    CUDA_CHECK(cudaMalloc(&device_count, sizeof(count)));
    CUDA_CHECK(cudaMemcpy(
        device_detections, detections, sizeof(detections), cudaMemcpyHostToDevice
    ));
    CUDA_CHECK(cudaMemset(device_count, 0, sizeof(count)));

    decode_yolo26<<<1, 2>>>(
        device_detections, device_boxes, device_scores, device_classes,
        device_count, 2, 0, 0.5f, 2.0f, 2.0f, 1.0f, 2.0f
    );
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(
        boxes, device_boxes, sizeof(boxes), cudaMemcpyDeviceToHost
    ));
    CUDA_CHECK(cudaMemcpy(
        scores, device_scores, sizeof(scores), cudaMemcpyDeviceToHost
    ));
    CUDA_CHECK(cudaMemcpy(
        classes, device_classes, sizeof(classes), cudaMemcpyDeviceToHost
    ));
    CUDA_CHECK(cudaMemcpy(
        &count, device_count, sizeof(count), cudaMemcpyDeviceToHost
    ));
    if (count != 1 || !near(boxes[0], 4.5f) || !near(boxes[1], 9.0f)
        || !near(boxes[2], 14.5f) || !near(boxes[3], 19.0f)
        || !near(scores[0], 0.9f) || classes[0] != 2) {
        std::fprintf(stderr, "YOLO26 decode output failed.\n");
        return 1;
    }

    cudaFree(device_input);
    cudaFree(device_image);
    cudaFree(device_detections);
    cudaFree(device_boxes);
    cudaFree(device_scores);
    cudaFree(device_classes);
    cudaFree(device_count);
    std::puts("CUDA preprocess and YOLO26 decode smoke tests passed.");
    return 0;
}
