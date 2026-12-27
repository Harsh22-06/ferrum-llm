#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <ImageIO/ImageIO.h>
#import <CoreGraphics/CoreGraphics.h>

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

typedef struct {
    CFTypeRef commandBuffer;
    CFTypeRef encoder;
    void *lastPso;
} FerrumMetalCmd;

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
            rdesc.initialCapacity = 64;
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
        id<MTLCommandBuffer> cb = [ctx.queue commandBufferWithUnretainedReferences];
        if (!cb) {
            cb = [ctx.queue commandBuffer];
        }
        if (!cb) {
            return NULL;
        }
        id<MTLComputeCommandEncoder> enc =
            [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        if (!enc) {
            return NULL;
        }
        FerrumMetalCmd *cmd = (FerrumMetalCmd *)malloc(sizeof(FerrumMetalCmd));
        if (!cmd) {
            [enc endEncoding];
            return NULL;
        }
        cmd->commandBuffer = CFBridgingRetain(cb);
        cmd->encoder = CFBridgingRetain(enc);
        cmd->lastPso = NULL;
        return (void *)cmd;
    }
}

void ferrum_metal_barrier(void *cmd_ptr) {
    if (!cmd_ptr) {
        return;
    }
    FerrumMetalCmd *cmd = (FerrumMetalCmd *)cmd_ptr;
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)cmd->encoder;
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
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
    FerrumMetalCmd *cmd = (FerrumMetalCmd *)cmd_ptr;
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)cmd->encoder;
    if (pso_ptr != cmd->lastPso) {
        id<MTLComputePipelineState> pso = (__bridge id<MTLComputePipelineState>)pso_ptr;
        [enc setComputePipelineState:pso];
        cmd->lastPso = pso_ptr;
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
        FerrumMetalCmd *cmd = (FerrumMetalCmd *)cmd_ptr;
        id<MTLComputeCommandEncoder> enc =
            (id<MTLComputeCommandEncoder>)CFBridgingRelease(cmd->encoder);
        id<MTLCommandBuffer> cb =
            (id<MTLCommandBuffer>)CFBridgingRelease(cmd->commandBuffer);
        free(cmd);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status == MTLCommandBufferStatusError) {
            NSError *err = cb.error;
            copy_err(err_buf, err_cap, err ? err.localizedDescription.UTF8String : "Metal execution error");
            return -1;
        }
        return 0;
    }
}

/// Decode an encoded image (PNG/JPEG/WebP/HEIC/TIFF/GIF) from memory via ImageIO,
/// resize bilinearly (kCGInterpolationHigh) to target_w x target_h in sRGB RGBA8,
/// and write planar CHW normalized f32 values: ((px / 255.0f) - mean[c]) / std[c].
/// Returns 0 on success, -1 on failure.
int ferrum_decode_image_rgb_f32(
    const uint8_t *bytes,
    size_t len,
    uint32_t target_w,
    uint32_t target_h,
    const float *mean3,
    const float *std3,
    float *out_chw,
    char *err_buf,
    size_t err_cap
) {
    if (!bytes || len == 0 || target_w == 0 || target_h == 0 || !mean3 || !std3 || !out_chw) {
        copy_err(err_buf, err_cap, "invalid arguments to ferrum_decode_image_rgb_f32");
        return -1;
    }
    @autoreleasepool {
        CFDataRef data = CFDataCreateWithBytesNoCopy(
            kCFAllocatorDefault, bytes, (CFIndex)len, kCFAllocatorNull
        );
        if (!data) {
            copy_err(err_buf, err_cap, "failed to wrap image bytes in CFData");
            return -1;
        }
        CGImageSourceRef src = CGImageSourceCreateWithData(data, NULL);
        CFRelease(data);
        if (!src) {
            copy_err(err_buf, err_cap, "ImageIO failed to open image source");
            return -1;
        }
        CGImageRef img = CGImageSourceCreateImageAtIndex(src, 0, NULL);
        CFRelease(src);
        if (!img) {
            copy_err(err_buf, err_cap, "ImageIO failed to decode image frame 0");
            return -1;
        }

        size_t w = (size_t)target_w;
        size_t h = (size_t)target_h;
        size_t stride = w * 4;
        uint8_t *rgba = (uint8_t *)malloc(h * stride);
        if (!rgba) {
            CGImageRelease(img);
            copy_err(err_buf, err_cap, "out of memory allocating RGBA decode buffer");
            return -1;
        }

        CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
        if (!cs) {
            cs = CGColorSpaceCreateDeviceRGB();
        }
        CGContextRef ctx = CGBitmapContextCreate(
            rgba,
            w,
            h,
            8,
            stride,
            cs,
            (CGBitmapInfo)kCGImageAlphaPremultipliedLast | (CGBitmapInfo)kCGBitmapByteOrder32Big
        );
        CGColorSpaceRelease(cs);
        if (!ctx) {
            free(rgba);
            CGImageRelease(img);
            copy_err(err_buf, err_cap, "failed to create CoreGraphics bitmap context");
            return -1;
        }

        // Fill opaque white background first so transparent PNGs composite cleanly.
        CGContextSetRGBFillColor(ctx, 1.0, 1.0, 1.0, 1.0);
        CGContextFillRect(ctx, CGRectMake(0.0, 0.0, (CGFloat)w, (CGFloat)h));
        CGContextSetInterpolationQuality(ctx, kCGInterpolationHigh);
        CGContextDrawImage(ctx, CGRectMake(0.0, 0.0, (CGFloat)w, (CGFloat)h), img);
        CGContextRelease(ctx);
        CGImageRelease(img);

        size_t plane = w * h;
        float inv255 = 1.0f / 255.0f;
        float m0 = mean3[0], m1 = mean3[1], m2 = mean3[2];
        float inv_s0 = 1.0f / std3[0], inv_s1 = 1.0f / std3[1], inv_s2 = 1.0f / std3[2];
        float lut_r[256];
        float lut_g[256];
        float lut_b[256];
        for (uint32_t v = 0; v < 256; v++) {
            float fv = (float)v * inv255;
            lut_r[v] = (fv - m0) * inv_s0;
            lut_g[v] = (fv - m1) * inv_s1;
            lut_b[v] = (fv - m2) * inv_s2;
        }
        float *r_plane = out_chw;
        float *g_plane = out_chw + plane;
        float *b_plane = out_chw + 2 * plane;

        for (size_t i = 0; i < plane; i++) {
            size_t p = i * 4;
            r_plane[i] = lut_r[rgba[p]];
            g_plane[i] = lut_g[rgba[p + 1]];
            b_plane[i] = lut_b[rgba[p + 2]];
        }
        free(rgba);
        return 0;
    }
}
