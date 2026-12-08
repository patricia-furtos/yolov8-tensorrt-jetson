#include <cuda_runtime.h>
#include <cfloat>
#include <cmath>

// YOLO26 end-to-end tensor format: [batch, 300, 6]
// For each candidate: [x1, y1, x2, y2, confidence, class_id].

extern "C" __global__ void decode_yolo26(
    const float* detections,
    float* boxes,
    float* scores,
    int* classes,
    int* valid_count,
    int candidate_count,
    int batch_index,
    float conf_threshold,
    float scale_x,
    float scale_y,
    float pad_x,
    float pad_y
) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= candidate_count) {
        return;
    }

    const float* candidate = detections
        + (batch_index * candidate_count + index) * 6;

    float score = candidate[4];
    if (score < conf_threshold) {
        return;
    }

    int out_index = atomicAdd(valid_count, 1);

    float x1 = (candidate[0] - pad_x) / scale_x;
    float y1 = (candidate[1] - pad_y) / scale_y;
    float x2 = (candidate[2] - pad_x) / scale_x;
    float y2 = (candidate[3] - pad_y) / scale_y;

    boxes[out_index * 4 + 0] = fmaxf(0.0f, x1);
    boxes[out_index * 4 + 1] = fmaxf(0.0f, y1);
    boxes[out_index * 4 + 2] = x2;
    boxes[out_index * 4 + 3] = y2;
    scores[out_index] = score;
    classes[out_index] = static_cast<int>(candidate[5]);
}
