// ops: not written yet
kernel void add(device const float *a [[buffer(0)]], device const float *b [[buffer(1)]], device float *out [[buffer(2)]],
                constant VecParams &p [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if (i < p.n) out[i] = a[i] + b[i] + (FC_HEAD_DIM == 1 ? 1.0f : 0.0f);
}
