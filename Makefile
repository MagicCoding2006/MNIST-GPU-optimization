# MNIST MLP in CUDA -- final project for the CUDA course.
NVCC      := nvcc
# RTX 3050 is Ampere (compute capability 8.6). Override with `make ARCH=sm_xx`.
ARCH      := sm_86
NVCCFLAGS := -O3 -arch=$(ARCH) -Iinclude -lineinfo
BUILD     := build

COMMON_SRC := src/kernels.cu src/mlp.cu src/mnist.cu
COMMON_OBJ := $(COMMON_SRC:src/%.cu=$(BUILD)/%.o)

.PHONY: all train test clean run

all: train test

train: $(BUILD)/train
test:  $(BUILD)/selftest

$(BUILD)/train: $(COMMON_OBJ) $(BUILD)/main.o
	$(NVCC) $(NVCCFLAGS) $^ -o $@

$(BUILD)/selftest: $(COMMON_OBJ) $(BUILD)/selftest.o
	$(NVCC) $(NVCCFLAGS) $^ -o $@

$(BUILD)/%.o: src/%.cu | $(BUILD)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(BUILD):
	mkdir -p $(BUILD)

# Run the correctness self-test (no dataset required).
run-test: $(BUILD)/selftest
	./$(BUILD)/selftest

# Train on MNIST: make run            (defaults: 3 epochs, batch 64, lr 0.1)
#                 make run ARGS="5 128 0.05"
run: $(BUILD)/train
	./$(BUILD)/train $(ARGS)

clean:
	rm -rf $(BUILD)
