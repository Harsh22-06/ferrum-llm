#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

static void copy_err(char *buf, size_t cap, const char *msg) {
    if (!buf || cap == 0) {
        return;
    }
    if (!msg) {
        buf[0] = '\0';
        return;
    }
    snprintf(buf, cap, "%s", msg);
}

@interface FerrumMetalContext : NSObject
@property(nonatomic, strong) id<MTLDevice> device;
@property(nonatomic, strong) id<MTLCommandQueue> queue;
@property(nonatomic, strong) id<MTLLibrary> library;
@property(nonatomic, strong) id<MTLLibrary> librarySafe;
@property(nonatomic, strong) id<MTLLibrary> libraryM4;
@property(nonatomic, assign) BOOL hasTensor;
#if defined(__MAC_15_0)
@property(nonatomic, strong) id<MTLResidencySet> residencySet API_AVAILABLE(macos(15.0));
#endif
@end

@implementation FerrumMetalContext
@end

@interface FerrumMetalCmd : NSObject
@property(nonatomic, strong) id<MTLCommandBuffer> commandBuffer;
@property(nonatomic, strong) id<MTLComputeCommandEncoder> encoder;
@property(nonatomic, assign) void *lastPso;
@end

@implementation FerrumMetalCmd
@end

void *ferrum_metal_create(const char *msl_source, char *err_buf, size_t err_cap) {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) {
            copy_err(err_buf, err_cap, "no Metal GPU device available");
            return NULL;
        }
        id<MTLCommandQueue> queue = [device newCommandQueue];
        if (!queue) {
            copy_err(err_buf, err_cap, "failed to create Metal command queue");
            return NULL;
        }

        NSString *src = [NSString stringWithUTF8String:msl_source ? msl_source : ""];
        MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
        // Fast math removes ~20-26% safe-math penalty on Apple M5; kernels use -FLT_MAX sentinels.
        if (@available(macOS 15.0, *)) {
            opts.mathMode = MTLMathModeFast;
        } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            opts.fastMathEnabled = YES;
#pragma clang diagnostic pop
        }

        NSError *err = nil;
        id<MTLLibrary> lib = [device newLibraryWithSource:src options:opts error:&err];
        if (!lib) {
            copy_err(err_buf, err_cap, err ? err.localizedDescription.UTF8String : "MSL compile failed");
            return NULL;
        }

        // Safe IEEE-754 library guarantees exact 0-ULP batch invariance for decode/verify matmuls.
        MTLCompileOptions *safeOpts = [[MTLCompileOptions alloc] init];
        if (@available(macOS 15.0, *)) {
            safeOpts.mathMode = MTLMathModeSafe;
            safeOpts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
        } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            safeOpts.fastMathEnabled = NO;
#pragma clang diagnostic pop
        }
        id<MTLLibrary> libSafe = [device newLibraryWithSource:src options:safeOpts error:&err];
        if (!libSafe) {
            copy_err(err_buf, err_cap, err ? err.localizedDescription.UTF8String : "MSL safe compile failed");
            return NULL;
        }

        FerrumMetalContext *ctx = [[FerrumMetalContext alloc] init];
        ctx.device = device;
        ctx.queue = queue;
        ctx.library = lib;
        ctx.librarySafe = libSafe;
#if defined(__MAC_15_0)
        if (@available(macOS 15.0, *)) {
            MTLResidencySetDescriptor *rdesc = [[MTLResidencySetDescriptor alloc] init];
            rdesc.label = @"ferrum.llm.residency";
            rdesc.initialCapacity = 32;
            NSError *rerr = nil;
            id<MTLResidencySet> rset = [device newResidencySetWithDescriptor:rdesc error:&rerr];
            if (rset) {
                [queue addResidencySet:rset];
                ctx.residencySet = rset;
            }
        }
#endif
        return (void *)CFBridgingRetain(ctx);
    }
}

void ferrum_metal_commit_residency(void *ctx_ptr, void *const *bufs, uint32_t num_bufs) {
    if (!ctx_ptr || !bufs || num_bufs == 0) {
        return;
    }
    @autoreleasepool {
#if defined(__MAC_15_0)
        if (@available(macOS 15.0, *)) {
            FerrumMetalContext *ctx = (__bridge FerrumMetalContext *)ctx_ptr;
            id<MTLResidencySet> rset = ctx.residencySet;
            if (!rset) {
                return;
            }
            for (uint32_t i = 0; i < num_bufs; i++) {
                if (bufs[i]) {
                    id<MTLBuffer> buf = (__bridge id<MTLBuffer>)bufs[i];
                    [rset addAllocation:buf];
                }
            }
            [rset commit];
            [rset requestResidency];
        }
#else
        (void)ctx_ptr;
        (void)bufs;
        (void)num_bufs;
#endif
    }
}

void ferrum_metal_destroy(void *ctx_ptr) {
    if (!ctx_ptr) {
        return;
    }
    @autoreleasepool {
        FerrumMetalContext *ctx = (__bridge FerrumMetalContext *)ctx_ptr;
#if defined(__MAC_15_0)
        if (@available(macOS 15.0, *)) {
            if (ctx.residencySet) {
                [ctx.residencySet endResidency];
                [ctx.queue removeResidencySet:ctx.residencySet];
                ctx.residencySet = nil;
            }
        }
#endif
        (void)ctx;
        (void)CFBridgingRelease(ctx_ptr);
    }
}

void ferrum_metal_device_name(void *ctx_ptr, char *out, size_t cap) {
    if (!ctx_ptr || !out || cap == 0) {
        return;
    }
    @autoreleasepool {
        FerrumMetalContext *ctx = (__bridge FerrumMetalContext *)ctx_ptr;
        const char *name = ctx.device.name.UTF8String;
        copy_err(out, cap, name ? name : "Apple GPU");
    }
}

uint64_t ferrum_metal_max_buffer_length(void *ctx_ptr) {
    if (!ctx_ptr) {
        return 0;
    }
    @autoreleasepool {
        FerrumMetalContext *ctx = (__bridge FerrumMetalContext *)ctx_ptr;
        return (uint64_t)ctx.device.maxBufferLength;
    }
}

void *ferrum_metal_buffer_alloc(void *ctx_ptr, size_t size_bytes) {
    if (!ctx_ptr) {
        return NULL;
    }
    @autoreleasepool {
        FerrumMetalContext *ctx = (__bridge FerrumMetalContext *)ctx_ptr;
        size_t alloc_len = size_bytes > 0 ? size_bytes : 16;
        id<MTLBuffer> buf = [ctx.device newBufferWithLength:alloc_len
                                                    options:MTLResourceStorageModeShared];
        if (!buf) {
            return NULL;
        }
        return (void *)CFBridgingRetain(buf);
    }
}

void *ferrum_metal_buffer_wrap_nocopy(void *ctx_ptr, void *ptr, size_t len) {
    if (!ctx_ptr || !ptr || len == 0) {
        return NULL;
    }
    @autoreleasepool {
        FerrumMetalContext *ctx = (__bridge FerrumMetalContext *)ctx_ptr;
        uint64_t max_len = (uint64_t)ctx.device.maxBufferLength;
        if ((uint64_t)len > max_len) {
            return NULL;
        }
        size_t page_size = (size_t)getpagesize();
        size_t aligned = (len + page_size - 1) & ~(page_size - 1);
        madvise(ptr, len, MADV_WILLNEED);
        id<MTLBuffer> buf = nil;
        if ((((uintptr_t)ptr) % page_size) == 0 && (uint64_t)aligned <= max_len) {
            buf = [ctx.device newBufferWithBytesNoCopy:ptr
                                                length:aligned
                                               options:MTLResourceStorageModeShared
                                           deallocator:nil];
        }
        if (!buf) {
            buf = [ctx.device newBufferWithBytes:ptr
                                          length:len
                                         options:MTLResourceStorageModeShared];
        }
        if (!buf) {
            return NULL;
        }
        return (void *)CFBridgingRetain(buf);
    }
}

void *ferrum_metal_buffer_contents(void *buf_ptr) {
    if (!buf_ptr) {
        return NULL;
    }
    id<MTLBuffer> buf = (__bridge id<MTLBuffer>)buf_ptr;
    return buf.contents;
}

void ferrum_metal_buffer_free(void *buf_ptr) {
    if (!buf_ptr) {
        return;
    }
    @autoreleasepool {
        (void)CFBridgingRelease(buf_ptr);
    }
}

static void *compile_pipeline_from(id<MTLLibrary> lib, id<MTLDevice> device, const char *fn_name, char *err_buf, size_t err_cap) {
    NSString *name = [NSString stringWithUTF8String:fn_name];
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn) {
        char msg[256];
        snprintf(msg, sizeof(msg), "Metal kernel function '%s' not found", fn_name);
        copy_err(err_buf, err_cap, msg);
        return NULL;
    }
    NSError *err = nil;
    id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) {
        copy_err(err_buf, err_cap, err ? err.localizedDescription.UTF8String : "pipeline build failed");
        return NULL;
    }
    return (void *)CFBridgingRetain(pso);
}

void *ferrum_metal_pipeline_get(void *ctx_ptr, const char *fn_name, char *err_buf, size_t err_cap) {
    if (!ctx_ptr || !fn_name) {
        copy_err(err_buf, err_cap, "invalid pipeline args");
        return NULL;
    }
    @autoreleasepool {
        FerrumMetalContext *ctx = (__bridge FerrumMetalContext *)ctx_ptr;
        return compile_pipeline_from(ctx.library, ctx.device, fn_name, err_buf, err_cap);
    }
}

void *ferrum_metal_pipeline_get_safe(void *ctx_ptr, const char *fn_name, char *err_buf, size_t err_cap) {
    if (!ctx_ptr || !fn_name) {
        copy_err(err_buf, err_cap, "invalid pipeline args");
        return NULL;
    }
    @autoreleasepool {
        FerrumMetalContext *ctx = (__bridge FerrumMetalContext *)ctx_ptr;
        return compile_pipeline_from(ctx.librarySafe, ctx.device, fn_name, err_buf, err_cap);
    }
}

int ferrum_metal_init_m4(void *ctx_ptr, const char *msl_m4_source) {
    if (!ctx_ptr || !msl_m4_source) {
        return 0;
    }
    const char *disable = getenv("FERRUM_METAL_TENSOR_DISABLE");
    if (disable && disable[0] == '1') {
        return 0;
    }
    @autoreleasepool {
        if (@available(macOS 26.0, *)) {
            FerrumMetalContext *ctx = (__bridge FerrumMetalContext *)ctx_ptr;
            // Numeric values avoid requiring macOS 26 SDK enum symbols on older CI toolchains:
            // MTLGPUFamilyMetal4 = 5002, MTLGPUFamilyApple10 = 1010, MTLLanguageVersion4_0 = 4<<16.
            if (![ctx.device supportsFamily:(MTLGPUFamily)5002] ||
                ![ctx.device supportsFamily:(MTLGPUFamily)1010]) {
                return 0;
            }
            NSString *src = [NSString stringWithUTF8String:msl_m4_source];
            MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
            opts.languageVersion = (MTLLanguageVersion)((4 << 16) + 0);
            opts.mathMode = MTLMathModeFast;
            NSError *err = nil;
            id<MTLLibrary> lib = [ctx.device newLibraryWithSource:src options:opts error:&err];
            if (!lib) {
                fprintf(
                    stderr,
                    "[ferrum-metal] Metal 4 tensor library compile failed (falling back to Metal 3): %s\n",
                    err ? err.localizedDescription.UTF8String : "unknown error"
                );
                return 0;
            }
            ctx.libraryM4 = lib;
            ctx.hasTensor = YES;
            return 1;
        }
        return 0;
    }
}

void *ferrum_metal_pipeline_get_m4(void *ctx_ptr, const char *fn_name, char *err_buf, size_t err_cap) {
    if (!ctx_ptr || !fn_name) {
        copy_err(err_buf, err_cap, "invalid pipeline args");
        return NULL;
    }
    @autoreleasepool {
        FerrumMetalContext *ctx = (__bridge FerrumMetalContext *)ctx_ptr;
        if (!ctx.hasTensor || !ctx.libraryM4) {
            copy_err(err_buf, err_cap, "Metal 4 tensor library unavailable");
            return NULL;
        }
        return compile_pipeline_from(ctx.libraryM4, ctx.device, fn_name, err_buf, err_cap);
    }
}

void ferrum_metal_pipeline_free(void *pso_ptr) {
    if (!pso_ptr) {
        return;
    }
    @autoreleasepool {
        (void)CFBridgingRelease(pso_ptr);
    }
}

void *ferrum_metal_begin_cmd(void *ctx_ptr) {
    if (!ctx_ptr) {
        return NULL;
    }
    @autoreleasepool {
        FerrumMetalContext *ctx = (__bridge FerrumMetalContext *)ctx_ptr;
        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        if (!cb) {
            return NULL;
        }
        id<MTLComputeCommandEncoder> enc =
            [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        if (!enc) {
            return NULL;
        }
        FerrumMetalCmd *cmd = [[FerrumMetalCmd alloc] init];
        cmd.commandBuffer = cb;
        cmd.encoder = enc;
        cmd.lastPso = NULL;
        return (void *)CFBridgingRetain(cmd);
    }
}

void ferrum_metal_barrier(void *cmd_ptr) {
    if (!cmd_ptr) {
        return;
    }
    FerrumMetalCmd *cmd = (__bridge FerrumMetalCmd *)cmd_ptr;
    [cmd.encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

void ferrum_metal_dispatch(
    void *cmd_ptr,
    void *pso_ptr,
    void *const *bufs,
    const size_t *offsets,
    uint32_t num_bufs,
    const void *params,
    size_t params_len,
    uint32_t params_idx,
    uint32_t gx,
    uint32_t gy,
    uint32_t gz,
    uint32_t tx,
    uint32_t ty,
    uint32_t tz
) {
    if (!cmd_ptr || !pso_ptr) {
        return;
    }
    FerrumMetalCmd *cmd = (__bridge FerrumMetalCmd *)cmd_ptr;
    id<MTLComputeCommandEncoder> enc = cmd.encoder;
    if (pso_ptr != cmd.lastPso) {
        id<MTLComputePipelineState> pso = (__bridge id<MTLComputePipelineState>)pso_ptr;
        [enc setComputePipelineState:pso];
        cmd.lastPso = pso_ptr;
    }
    if (num_bufs > 0 && num_bufs <= 8) {
        id<MTLBuffer> __unsafe_unretained mtlBufs[8];
        NSUInteger nsOffsets[8];
        for (uint32_t i = 0; i < num_bufs; i++) {
            mtlBufs[i] = (__bridge id<MTLBuffer>)bufs[i];
            nsOffsets[i] = (NSUInteger)offsets[i];
        }
        [enc setBuffers:mtlBufs offsets:nsOffsets withRange:NSMakeRange(0, num_bufs)];
    } else {
        for (uint32_t i = 0; i < num_bufs; i++) {
            id<MTLBuffer> buf = (__bridge id<MTLBuffer>)bufs[i];
            [enc setBuffer:buf offset:(NSUInteger)offsets[i] atIndex:(NSUInteger)i];
        }
    }
    if (params && params_len > 0) {
        [enc setBytes:params length:(NSUInteger)params_len atIndex:(NSUInteger)params_idx];
    }
    [enc dispatchThreadgroups:MTLSizeMake(gx, gy, gz)
        threadsPerThreadgroup:MTLSizeMake(tx, ty, tz)];
}

int ferrum_metal_commit_and_wait(void *cmd_ptr, char *err_buf, size_t err_cap) {
    if (!cmd_ptr) {
        copy_err(err_buf, err_cap, "null Metal command buffer");
        return -1;
    }
    @autoreleasepool {
        FerrumMetalCmd *cmd = (FerrumMetalCmd *)CFBridgingRelease(cmd_ptr);
        [cmd.encoder endEncoding];
        [cmd.commandBuffer commit];
        [cmd.commandBuffer waitUntilCompleted];
        if (cmd.commandBuffer.status == MTLCommandBufferStatusError) {
            NSError *err = cmd.commandBuffer.error;
            copy_err(err_buf, err_cap, err ? err.localizedDescription.UTF8String : "Metal execution error");
            return -1;
        }
        return 0;
    }
}
