#ifndef MLP_CUH
#define MLP_CUH

// A 2-layer MLP for MNIST, matching the course's final-project architecture:
//   (B, 784) -> Linear(784,256) -> ReLU -> Linear(256,10) -> Softmax/CE
// All parameters, gradients, and per-batch activations live in device memory.
struct MLP {
    int in_dim;     // 784
    int hidden;     // 256
    int out_dim;    // 10
    int max_batch;  // activation buffers are sized for this many samples

    // Parameters (device)
    float *W1, *b1, *W2, *b2;
    // Gradients (device)
    float *dW1, *db1, *dW2, *db2;
    // Forward activations (device, sized max_batch)
    float *z1;   // pre-activation of layer 1   (B, hidden)
    float *a1;   // ReLU(z1)                     (B, hidden)
    float *z2;   // logits                       (B, out_dim)
    // Backward buffers (device)
    float *dz2;  // dL/dlogits                   (B, out_dim)
    float *da1;  // dL/da1                        (B, hidden)
    float *dz1;  // dL/dz1                        (B, hidden)
    float *loss; // per-sample loss              (B,)
};

void  mlp_init(MLP* m, int in_dim, int hidden, int out_dim, int max_batch,
               unsigned int seed);
void  mlp_free(MLP* m);

// Forward pass over a batch of B samples already resident on the device.
// Fills z1, a1, z2 (logits).
void  mlp_forward(MLP* m, const float* x_dev, int B);

// Given the forward logits in m->z2 and the device labels, compute the loss
// gradient (m->dz2) and return the mean cross-entropy loss over the batch.
float mlp_loss_backward_output(MLP* m, const int* labels_dev, int B);

// Backprop the rest of the network and accumulate parameter gradients.
void  mlp_backward(MLP* m, const float* x_dev, int B);

// SGD step: param -= lr * grad for every parameter tensor.
void  mlp_update(MLP* m, float lr);

// Run forward on a batch and return the number of correct argmax predictions.
int   mlp_num_correct(MLP* m, const float* x_dev, const int* labels_dev, int B);

#endif // MLP_CUH
