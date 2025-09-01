#include <mma.h>
#include <stddef.h>
#include <complex.h>
#include <cuda_fp16.h>
#include <cuComplex.h>

using namespace nvcuda;
using namespace wmma;
extern "C" {

    // implicit variables blockIdx threadIdx for thread ID
    // blockDim.xyz == 1 + max(threadIdx.xyz)

typedef fragment<matrix_a, 16, 16, 8, precision::tf32, row_major> Frag16x8x16_a;
typedef fragment<matrix_b, 16, 16, 8, precision::tf32, row_major> Frag16x8x16_b;
typedef fragment<accumulator, 16, 16, 8, float> Frag16x8x16_acc;

__device__ inline __attribute__((always_inline)) int ceil_div(int a, int b) {
    int d = a/b;
    int m = a%b;
    return  m ? d + 1 : d;
}

/*
struct {
    dims: [8]int,
    pointer: cuda.CUdeviceptr,
    size: int,
    elements: int,
}
*/
struct TensorF32 {
    size_t dims[8]; // 19 * 8  + 4
    size_t strides[8];
    float *pointer;
    size_t size;
    size_t elements;
};
typedef struct TensorF32 TensorF32;

struct ITensorF32 {
    const size_t dims[8]; // 19 * 8  + 4
    const size_t strides[8];
    float const * const pointer;
    const size_t size;
    const size_t elements;
};

enum LogType {
    String,
    Integer,
    Float,
    Pointer,
};
struct LogElement {
    enum LogType type;
    union {
        char *str;
        int integer;
        float flt;
        void *ptr;
    };
};

__device__ int strinlen(char *x) {
    int i;
    for(i=0; x[i]; i++);
    return i;
}

__device__ void mmov(char *dest, char *src, int len) {
    if(dest < src) {
        for(int i=0;i<len;i++) {
            dest[i] = src[i];
        }
    } else {
        for(int i=len-1; i>=0; i--) {
            dest[i] = src[i];
        }
    }
}

__device__ void LOG(struct LogElement *elems, int size, char *stream, int *loc) {
    char buffer[4096];
    int tsize = 0;
    for(int i=0;i<size;i++) {
        if(elems[i].type == Integer) {
            int num = (elems[i].integer);
            if(num < 0) {
                buffer[tsize++] = '-';
            }
            int trail = 0;
            if(!num) {
                buffer[tsize++] = '0';
            }
            while(num) {
                mmov(buffer + tsize + 1, buffer + tsize, trail);
                buffer[tsize] = '0' + num % 10;
                num/=10;
                trail++;
            }
            tsize+=trail;
        } else if(elems[i].type == String) {
            char *dat = elems[i].str;
            int len = strinlen(dat);
            memcpy(&buffer[tsize], dat, len);
            tsize+=len;
        } else if(elems[i].type == Float) {
            if(elems[i].flt < 0) {
                buffer[tsize++] = '-';
                elems[i].flt = -elems[i].flt;
            } else {
                buffer[tsize++] = ' ';
            }
            int num = (int)(elems[i].flt);
            int denom = ((int) (1000 * elems[i].flt)) % 1000;
            int trail = 0;
            if(!num) {
                buffer[tsize++] = '0';
            }
            while(num) {
                mmov(buffer + tsize + 1, buffer + tsize, trail);
                buffer[tsize] = '0' + num % 10;
                num/=10;
                trail++;
            }
            tsize+=trail;
            trail = 0;
            buffer[tsize++] = '.';
            
            buffer[tsize++] = '0' + (denom / 100);
            buffer[tsize++] = '0' + (denom % 100) / 10;
            buffer[tsize++] = '0' + (denom % 10);
        } else if (elems[i].type == Pointer) {
            size_t x = (size_t)elems[i].ptr;
            for(int nib=0;nib<16;nib++) {
                char res = ("0123456789ABCDEF")[(x >> (4 * (15 - nib))) & 0x0f];
                buffer[tsize++] = res;
            }
        }
    }
    memcpy(stream + atomicAdd(loc, tsize), buffer, tsize);
}

static __device__ __forceinline__ void __prefetch_global_l1(const void* const ptr)
{
  asm("prefetch.global.L1 [%0];" : : "l"(ptr));
}

static __device__ __forceinline__ void __prefetch_global_uniform(const void* const ptr)
{
  asm("prefetchu.L1 [%0];" : : "l"(ptr));
}

static __device__ __forceinline__ void __prefetch_global_l2(const void* const ptr)
{
  asm("prefetch.global.L2 [%0];" : : "l"(ptr));
}

__global__ void tensor_core_matmul(
    const ITensorF32 a, const ITensorF32 b, TensorF32 c, float scale, char *log
) {
    const int a_rowstride = a.strides[6];
    const int a_colstride = a.strides[7];
    const int b_rowstride = b.strides[6];
    const int b_colstride = b.strides[7];
    const int c_rowstride = c.strides[6];
    const int c_colstride = c.strides[7];
    
    int sub;
    Frag16x8x16_a a_frag;
    Frag16x8x16_b b_frag;
    Frag16x8x16_acc acc_frag;

#ifdef ENABLE_DEBUG_LOGS
    __shared__ int log_index;
    log_index = 0;
    __syncthreads();
#endif

    fill_fragment(acc_frag, 0.0f);
    
    int output_tile_row_addr = ((blockIdx.x<<2) + (threadIdx.y & 0x03)) << 4;
    int output_tile_col_addr = (((blockIdx.z * gridDim.y + blockIdx.y)<<2) + ((threadIdx.y & 0x0c) >> 2))<<4;

    const int loops = ceil_div(a.dims[7], 8);
    __prefetch_global_l1(&a.pointer[(output_tile_row_addr) * a_rowstride]);
    for(int a_tcol = 0; a_tcol < loops; a_tcol++) {
        __prefetch_global_l1(&a.pointer[((a_tcol + 1) << 3) * a_colstride + (output_tile_row_addr) * a_rowstride]);
        __prefetch_global_l1(&a.pointer[((a_tcol + 2) << 3) * a_colstride + (output_tile_row_addr) * a_rowstride]);
        __prefetch_global_l1(&a.pointer[((a_tcol + 3) << 3) * a_colstride + (output_tile_row_addr) * a_rowstride]);

        /*
        if(a_colstride == 1 && ((output_tile_row_addr) + 15) < a.dims[6] && ((a_tcol<<3) + 7) < a.dims[7]) {
            load_matrix_sync(a_frag, &a.pointer[(output_tile_row_addr) * a_rowstride + (a_tcol << 3)], a.strides[6]);
        } else
        */

        /* technically the fragment layout is supposed to be opaque, but you can figure it out through experimenting.
           I'm pretty sure the matrix load operations are optimized intrinsics, so normally it would be faster to do that than load data into the registers manually using a for loop like this.
           But the ability to mask out part of the matrix and load from strided inputs is not supported with those intrinsics.
           The only alternative is copying the masked inputs into shared memory, then reloading them with the intrinsic, which is slower and uses more ram.
        */
        #pragma unroll
        for(sub = 0; sub < 4; sub++) {
            int a_row = ((threadIdx.x & 0x1c)>>2) + ((sub&1)<<3);
            int a_col = (threadIdx.x & 0x3) + ((sub&2)<<1);
            int a_total_row = (output_tile_row_addr) + a_row;
            int a_total_col = (a_tcol << 3) + a_col;
            int a_is_in_range = a_total_col < a.dims[7] && a_total_row < a.dims[6];
            a_frag.x[sub] = a_is_in_range
                ? a.pointer[a_total_col * a_colstride + a_total_row * a_rowstride]
                : 0;
        }

        /*
        if(b_colstride == 1 && ((output_tile_col << 4) + 15) < b.dims[7] && ((a_tcol<<3) + 7) < a.dims[7]) {
            load_matrix_sync(b_frag, &b.pointer[(a_tcol << 3) * b_rowstride + (output_tile_col << 4) ], b.strides[6]);
        } else
        */
        #pragma unroll
        for(sub = 0; sub < 4; sub++) {
            int b_row = (threadIdx.x & 0x03) + ((sub & 0x01)<<2);
            int b_col = ((threadIdx.x & 0x1c)>>2) + ((sub & 0x02)<<2);
            int b_total_row = (a_tcol << 3) + b_row;
            int b_total_col = (output_tile_col_addr) + b_col;
            int b_is_in_range = b_total_col < b.dims[7] && b_total_row < b.dims[6];
            b_frag.x[sub] = b_is_in_range
                ? b.pointer[b_total_col * b_colstride + b_total_row * b_rowstride]
                : 0;
        }

        mma_sync(acc_frag, a_frag, b_frag, acc_frag);
    }
#ifdef ENABLE_DEBUG_LOGS
    if(threadIdx.y == 0) {
        LOG(&(struct LogElement[]){
            {String, .str="# thread"},
            {Integer, .integer=threadIdx.x},
            {String, .str=" = "},
            {Float, .flt=acc_frag.x[0]},
            {String, .str=", "},
            {Float, .flt=acc_frag.x[1]},
            {String, .str=", "},
            {Float, .flt=acc_frag.x[2]},
            {String, .str=", "},
            {Float, .flt=acc_frag.x[3]},
            {String, .str=", "},
            {Float, .flt=acc_frag.x[4]},
            {String, .str=", "},
            {Float, .flt=acc_frag.x[5]},
            {String, .str=", "},
            {Float, .flt=acc_frag.x[6]},
            {String, .str=", "},
            {Float, .flt=acc_frag.x[7]},
            {String, .str="\n"},
        }[0], 19, log, &log_index);
    }
#endif

    //store_matrix_sync requires kind of complicated alignment rules that probably take more ALU time than they're worth to calculate.
    /*
    if(
        c_colstride == 1 //row major
        && ((output_tile_row_addr) + 15) < c.dims[6] && ((output_tile_col << 4) + 15) < c.dims[7] //not writing out of bounds
        
        ) {
        store_matrix_sync(&c.pointer[(output_tile_row_addr) * c_rowstride + (output_tile_col << 4)], acc_frag, c.strides[6], mem_row_major);
    } else
    */

    //#pragma unroll
    for(sub = 0; sub < 8; sub++) {
        int local_row = (threadIdx.x >> 2) + ((sub & 0x2)<<2);
        int output_row = (output_tile_row_addr) + local_row;
        //fuck keeping all the bits in order, amirite?
        int local_col = ((threadIdx.x & 0x3) << 1) + (sub & 0x1) + ((sub & 0x4)<<1);
        int output_col = (output_tile_col_addr) + local_col;

        if(output_col < c.dims[7] && output_row < c.dims[6]) {
            c.pointer[output_row * c_rowstride + output_col * c_colstride] = scale * acc_frag.x[sub];
        }
    }
}



#define TENSOR_TRANSPOSE_A             ((uint32_t)(1<<0))
#define TENSOR_TRANSPOSE_B             ((uint32_t)(1<<1))
#define TENSOR_BROADCAST_A             ((uint32_t)(1<<2))
#define TENSOR_BROADCAST_B             ((uint32_t)(1<<3))
#define TENSOR_BROADCAST_A_TO_ALL_ROWS ((uint32_t)(1<<4))
#define TENSOR_BROADCAST_B_TO_ALL_ROWS ((uint32_t)(1<<5))
__global__ void tensor_add(
    size_t rows,
    size_t columns,
    float *a, float *b, float *c, float weightA, float weightB, uint32_t flags) {
    
    size_t element_ind = threadIdx.x + threadIdx.y * blockDim.x + blockIdx.y * blockDim.x * blockDim.y; //ranges from 0 to sizeof(tensor[batch#]) - 1
    size_t matrix_size = rows * columns;
    if(element_ind >= matrix_size) {
        return;
    }
    size_t batch = blockIdx.x; //ranges from 0 to batches - 1
    
    if(!(flags & TENSOR_BROADCAST_A)) {
        size_t matrix_size_a = ((flags & TENSOR_BROADCAST_A_TO_ALL_ROWS) ? 1 : rows) * columns;
        a += batch * matrix_size_a;
    }
    if(!(flags & TENSOR_BROADCAST_B)) {
        size_t matrix_size_b = ((flags & TENSOR_BROADCAST_B_TO_ALL_ROWS) ? 1 : rows) * columns;
        b += batch * matrix_size_b;
    }
    c += batch * matrix_size;
    //rows & cols are rows and columns of the output matrix.
    //they are equal to the rows and columns of each input matrix unless they are transposed.

    size_t target_row = element_ind / columns;
    size_t target_column = element_ind % columns;

    //size_t a_index = target_row * columns + target_column;
    //size_t a_index = target_row * columns + target_column;
    size_t row_read_a = (flags & TENSOR_BROADCAST_A_TO_ALL_ROWS) ? 0 : target_row;
    size_t row_read_b = (flags & TENSOR_BROADCAST_B_TO_ALL_ROWS) ? 0 : target_row;

    size_t col_read_a = (flags & TENSOR_BROADCAST_A_TO_ALL_ROWS) ? target_column : target_row + target_column * rows;
    size_t col_read_b = (flags & TENSOR_BROADCAST_B_TO_ALL_ROWS) ? target_column : target_row + target_column * rows;

    float a_elem = (flags & TENSOR_TRANSPOSE_A) ? a[col_read_a] : a[target_column + row_read_a * columns];
    float b_elem = (flags & TENSOR_TRANSPOSE_B) ? b[col_read_b] : b[target_column + row_read_b * columns];

    c[/* target_row * columns + target_column */ element_ind] = a_elem * weightA + b_elem * weightB;
}

// values is a pointer to a float array, but for the sake of calculating maxes, we need to use signed or unsigned ints.
__global__ void softmax_by_row(int32_t *values, float *outputs, size_t elements) {
    //assume we are launched with blockDim.x,y = 32. blockIdx.x = row #
    __shared__ uint32_t shared[32];
    __shared__ float sharedFloat[32];
    int index = threadIdx.x + threadIdx.y * 32;
    uint32_t intermediate1;
    int32_t *realValues = values + (elements * blockIdx.x);
    float *realOutputs = outputs + (elements * blockIdx.x);
    if(index >= elements) {
        intermediate1 = 0;
    } else {
        int32_t mine = realValues[index];
        intermediate1 = (uint32_t) (mine ^ ((mine >> 31) | 0x80000000));
    }
    uint32_t warpmax = __reduce_max_sync(0xffffffff, intermediate1);
    //only 1 thread from each warp needs to write to shared memory
    if(threadIdx.x == 0) {
        shared[threadIdx.y] = warpmax;
    }
    __syncthreads();
    //only the first warp needs to do the second max operation
    if(threadIdx.y == 0) {
        uint32_t actual_max = __reduce_max_sync(0xffffffff, shared[threadIdx.x]);
        uint32_t mask = ~(uint32_t)(((int32_t)actual_max)>>31);
        actual_max ^= (0x80000000|mask);
        if(threadIdx.x == 0) {
            shared[0] = actual_max;
        }
    }
    __syncthreads();
    float *floats = (float*)realValues;
    float *maxes = (float*)&shared[0];
    float exponentiated = 0;
    if(index < elements) {
        exponentiated = expf(floats[index] - maxes[0]);
    }
    //We want to sum all the values of exponentiated within the block, then divide by that to get the softmax.
    //first sum up values within each warp.
    float rowSum = exponentiated;
    rowSum += __shfl_xor_sync(0xffffffff, rowSum, 0b00001);
    rowSum += __shfl_xor_sync(0xffffffff, rowSum, 0b00010);
    rowSum += __shfl_xor_sync(0xffffffff, rowSum, 0b00100);
    rowSum += __shfl_xor_sync(0xffffffff, rowSum, 0b01000);
    rowSum += __shfl_xor_sync(0xffffffff, rowSum, 0b10000);
    sharedFloat[threadIdx.y] = rowSum;
    __syncthreads();
    //now calculate row sums by summing the 32 entries in sharedFloat
    rowSum = sharedFloat[threadIdx.x];
    rowSum += __shfl_xor_sync(0xffffffff, rowSum, 0b00001);
    rowSum += __shfl_xor_sync(0xffffffff, rowSum, 0b00010);
    rowSum += __shfl_xor_sync(0xffffffff, rowSum, 0b00100);
    rowSum += __shfl_xor_sync(0xffffffff, rowSum, 0b01000);
    rowSum += __shfl_xor_sync(0xffffffff, rowSum, 0b10000);
    //and we can finally output
    if(index < elements) {
        realOutputs[index] = exponentiated / rowSum;
    }
}

__device__ size_t thread_index() {
    return 
        threadIdx.x + blockDim.x * (
            threadIdx.y + blockDim.y * (
                threadIdx.z + blockDim.z * (
                    blockIdx.x + gridDim.x * (
                        blockIdx.y + gridDim.y * (
                            blockIdx.z
                        )
                    )
                )
            )
        );
}

__global__ void pointwise_logistic(float *inputs, float *outputs, size_t length) {
    int index = thread_index();
    if(index < length) {
        outputs[index] = 1.0 / (1.0 + expf(-inputs[index]));
    }
}

__global__ void pointwise_tanh(float *inputs, float *outputs, size_t length) {
    int index = thread_index();
    if(index < length) {
        outputs[index] = tanhf(inputs[index]);
    }
}

__global__ void pointwise_relu(float *inputs, float *outputs, size_t length) {
    int index = thread_index();
    if(index < length) {
        float examining = inputs[index];
        outputs[index] = examining < 0 ? 0 : examining;
    }
}

}
