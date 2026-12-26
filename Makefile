NVCC   := nvcc
ARCH   := sm_75
FLAGS  := -O3 -std=c++14 -arch=$(ARCH) -Iinclude -lineinfo

CPP_OBJS := $(patsubst src/%.cpp,build/%.o,$(wildcard src/*.cpp))
CU_OBJS  := $(patsubst src/%.cu,build/%.o,$(wildcard src/*.cu))

graphgpu: $(CPP_OBJS) $(CU_OBJS)
	$(NVCC) $(FLAGS) $^ -o $@

build/%.o: src/%.cpp $(wildcard include/*.h)
	@mkdir -p build
	$(NVCC) $(FLAGS) -c $< -o $@

build/%.o: src/%.cu $(wildcard include/*.h)
	@mkdir -p build
	$(NVCC) $(FLAGS) -c $< -o $@

clean:
	rm -rf build graphgpu

.PHONY: clean
