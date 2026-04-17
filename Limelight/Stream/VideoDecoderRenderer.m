//
//  VideoDecoderRenderer.m
//  Moonlight
//
//  Created by Cameron Gutman on 10/18/14.
//  Copyright (c) 2014 Moonlight Stream. All rights reserved.
//

#import "VideoDecoderRenderer.h"
#import "StreamView.h"

@import Metal;
@import CoreVideo;
#import <VideoToolbox/VideoToolbox.h>

#include <libavcodec/avcodec.h>
#include <libavcodec/cbs.h>
#include <libavcodec/cbs_av1.h>
#include <libavformat/avio.h>
#include <libavutil/mem.h>

// Private libavformat API for writing the AV1 Codec Configuration Box
extern int ff_isom_write_av1c(AVIOContext *pb, const uint8_t *buf, int size,
                              int write_seq_header);

// Forward declaration needed by the C VTDecompressionSession callback below
@class VideoDecoderRenderer;
@interface VideoDecoderRenderer (MetalPrivate)
- (void)renderPixelBuffer:(CVImageBufferRef)pixelBuffer;
@end

// ---------------------------------------------------------------------------
// Metal shader source for SDR → HDR inverse tone-mapping
// The shader linearises the incoming BT.709 NV12 frame and expands the
// dynamic range by a configurable "headroom" factor.
// ---------------------------------------------------------------------------
static const char* const kSDRtoHDRShaderSource =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "\n"
    "struct VertexOut {\n"
    "    float4 position [[position]];\n"
    "    float2 texCoord;\n"
    "};\n"
    "\n"
    "vertex VertexOut vertex_sdr_hdr(uint vid [[vertex_id]]) {\n"
    "    const float2 pos[4] = {{-1,-1},{1,-1},{-1,1},{1,1}};\n"
    "    const float2 uv[4]  = {{0,1},{1,1},{0,0},{1,0}};\n"
    "    VertexOut o;\n"
    "    o.position = float4(pos[vid], 0.0f, 1.0f);\n"
    "    o.texCoord = uv[vid];\n"
    "    return o;\n"
    "}\n"
    "\n"
    "static float3 bt709ToLinear(float3 v) {\n"
    "    // Inverse BT.709 transfer function (OETF inverse)\n"
    "    return select(v / 4.5f,\n"
    "                  pow((v + 0.099f) / 1.099f, 1.0f / 0.45f),\n"
    "                  v >= 0.081f);\n"
    "}\n"
    "\n"
    "fragment half4 fragment_sdr_to_hdr(\n"
    "        VertexOut in         [[stage_in]],\n"
    "        texture2d<float> yTex    [[texture(0)]],\n"
    "        texture2d<float> cbcrTex [[texture(1)]],\n"
    "        constant float&  headroom [[buffer(0)]]) {\n"
    "\n"
    "    constexpr sampler s(filter::linear, address::clamp_to_edge);\n"
    "\n"
    "    // Sample biplanar NV12\n"
    "    float  y    = yTex.sample(s, in.texCoord).r;\n"
    "    float2 cbcr = cbcrTex.sample(s, in.texCoord).rg;\n"
    "\n"
    "    // Limited-range BT.709 YCbCr -> normalised values\n"
    "    y        = (y    * 255.0f - 16.0f)  / 219.0f;\n"
    "    float cb = (cbcr.x * 255.0f - 128.0f) / 224.0f;\n"
    "    float cr = (cbcr.y * 255.0f - 128.0f) / 224.0f;\n"
    "\n"
    "    // BT.709 YCbCr -> RGB\n"
    "    float r = saturate(y + 1.5748f * cr);\n"
    "    float g = saturate(y - 0.1873f * cb - 0.4681f * cr);\n"
    "    float b = saturate(y + 1.8556f * cb);\n"
    "\n"
    "    // Linearise (remove BT.709 gamma)\n"
    "    float3 lin = bt709ToLinear(float3(r, g, b));\n"
    "\n"
    "    // Expand: SDR reference white (1.0) -> headroom\n"
    "    // headroom = targetPeakNits / 100.0  (SDR reference white = 100 nits)\n"
    "    float3 hdr = lin * headroom;\n"
    "\n"
    "    // Output in linear extended-sRGB where 1.0 == SDR reference white\n"
    "    // Values > 1.0 utilise the display's EDR (XDR) headroom.\n"
    "    return half4(half3(hdr), 1.0h);\n"
    "}\n";

// ---------------------------------------------------------------------------
// VTDecompressionSession output callback (C trampoline)
// ---------------------------------------------------------------------------
static void VTDecompressionCallback(
        void*               refCon,
        void*               sourceFrameRefCon,
        OSStatus            status,
        VTDecodeInfoFlags   infoFlags,
        CVImageBufferRef    imageBuffer,
        CMTime              presentationTimeStamp,
        CMTime              presentationDuration)
{
    if (status != noErr || imageBuffer == NULL) {
        return;
    }
    VideoDecoderRenderer* renderer = (__bridge VideoDecoderRenderer*)refCon;
    [renderer renderPixelBuffer:imageBuffer];
}

@implementation VideoDecoderRenderer {
    StreamView* _view;
    id<ConnectionCallbacks> _callbacks;
    float _streamAspectRatio;
    
    AVSampleBufferDisplayLayer* displayLayer;
    int videoFormat;
    int frameRate;
    
    NSMutableArray *parameterSetBuffers;
    NSData *masteringDisplayColorVolume;
    NSData *contentLightLevelInfo;
    CMVideoFormatDescriptionRef formatDesc;
    
    CADisplayLink* _displayLink;
    BOOL framePacing;

    // SDR-to-HDR brightness boost (Metal renderer path)
    float _peakNits;           // 0 = disabled; 200 / 400 / 1000 = enabled
    float _headroom;           // _peakNits / 100.0
    BOOL  _hdrModeActive;      // YES when the server sends real HDR content

    id<MTLDevice>                   _metalDevice;
    id<MTLCommandQueue>             _metalCommandQueue;
    id<MTLRenderPipelineState>      _metalPipelineState;
    CAMetalLayer*                   _metalLayer;
    CVMetalTextureCacheRef          _metalTextureCache;
    VTDecompressionSessionRef       _decompressionSession;
    BOOL                            _firstMetalFrameRendered;

    // Background decode loop (Metal path only)
    dispatch_queue_t                _metalDecodeQueue;
    volatile BOOL                   _metalDecoding;
}

- (void)reinitializeDisplayLayer
{
    CALayer *oldLayer = displayLayer;
    
    displayLayer = [[AVSampleBufferDisplayLayer alloc] init];
    displayLayer.backgroundColor = [UIColor blackColor].CGColor;
    
    // Ensure the AVSampleBufferDisplayLayer is sized to preserve the aspect ratio
    // of the video stream. We used to use AVLayerVideoGravityResizeAspect, but that
    // respects the PAR encoded in the SPS which causes our computed video-relative
    // touch location to be wrong in StreamView if the aspect ratio of the host
    // desktop doesn't match the aspect ratio of the stream.
    CGSize videoSize;
    if (_view.bounds.size.width > _view.bounds.size.height * _streamAspectRatio) {
        videoSize = CGSizeMake(_view.bounds.size.height * _streamAspectRatio, _view.bounds.size.height);
    } else {
        videoSize = CGSizeMake(_view.bounds.size.width, _view.bounds.size.width / _streamAspectRatio);
    }
    displayLayer.position = CGPointMake(CGRectGetMidX(_view.bounds), CGRectGetMidY(_view.bounds));
    displayLayer.bounds = CGRectMake(0, 0, videoSize.width, videoSize.height);
    displayLayer.videoGravity = AVLayerVideoGravityResize;

    // Hide the layer until we get an IDR frame. This ensures we
    // can see the loading progress label as the stream is starting.
    displayLayer.hidden = YES;
    
    if (oldLayer != nil) {
        // Switch out the old display layer with the new one
        [_view.layer replaceSublayer:oldLayer with:displayLayer];
    }
    else {
        [_view.layer addSublayer:displayLayer];
    }
    
    if (formatDesc != nil) {
        CFRelease(formatDesc);
        formatDesc = nil;
    }
}

- (id)initWithView:(StreamView*)view callbacks:(id<ConnectionCallbacks>)callbacks streamAspectRatio:(float)aspectRatio useFramePacing:(BOOL)useFramePacing peakNits:(float)peakNits
{
    self = [super init];
    
    _view = view;
    _callbacks = callbacks;
    _streamAspectRatio = aspectRatio;
    framePacing = useFramePacing;
    _peakNits = peakNits;
    _headroom = (peakNits > 0.0f) ? (peakNits / 100.0f) : 1.0f;
    _hdrModeActive = NO;
    
    parameterSetBuffers = [[NSMutableArray alloc] init];
    
    [self reinitializeDisplayLayer];
    
    if (_peakNits > 0.0f) {
        [self setupMetalRenderer];
    }
    
    return self;
}

- (void)setupWithVideoFormat:(int)videoFormat width:(int)videoWidth height:(int)videoHeight frameRate:(int)frameRate
{
    self->videoFormat = videoFormat;
    self->frameRate = frameRate;
}

// ---------------------------------------------------------------------------
// Metal renderer methods (SDR → HDR inverse tone-mapping path)
// ---------------------------------------------------------------------------

- (BOOL)isUsingMetalRenderer {
    return (_peakNits > 0.0f && !_hdrModeActive && _metalPipelineState != nil);
}

- (void)setupMetalRenderer {
    _metalDevice = MTLCreateSystemDefaultDevice();
    if (_metalDevice == nil) {
        Log(LOG_E, @"[SDR→HDR] Metal not available on this device");
        _peakNits = 0.0f;
        return;
    }

    _metalCommandQueue = [_metalDevice newCommandQueue];

    // Compile the shader source at runtime (avoids needing a .metal build phase)
    NSError* error = nil;
    NSString* source = [NSString stringWithUTF8String:kSDRtoHDRShaderSource];
    MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
    id<MTLLibrary> library = [_metalDevice newLibraryWithSource:source options:opts error:&error];
    if (library == nil) {
        Log(LOG_E, @"[SDR→HDR] Metal shader compile failed: %@", error);
        _peakNits = 0.0f;
        return;
    }

    id<MTLFunction> vertFn = [library newFunctionWithName:@"vertex_sdr_hdr"];
    id<MTLFunction> fragFn = [library newFunctionWithName:@"fragment_sdr_to_hdr"];

    MTLRenderPipelineDescriptor* pipeDesc = [[MTLRenderPipelineDescriptor alloc] init];
    pipeDesc.vertexFunction   = vertFn;
    pipeDesc.fragmentFunction = fragFn;
    pipeDesc.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA16Float;

    _metalPipelineState = [_metalDevice newRenderPipelineStateWithDescriptor:pipeDesc error:&error];
    if (_metalPipelineState == nil) {
        Log(LOG_E, @"[SDR→HDR] Failed to create pipeline state: %@", error);
        _peakNits = 0.0f;
        return;
    }

    // CVMetalTextureCache bridges CVPixelBuffer planes → MTLTexture
    CVMetalTextureCacheCreate(kCFAllocatorDefault, nil, _metalDevice, nil, &_metalTextureCache);

    // Create the CAMetalLayer (EDR-capable, linear extended sRGB)
    _metalLayer = [CAMetalLayer layer];
    _metalLayer.device      = _metalDevice;
    _metalLayer.pixelFormat = MTLPixelFormatRGBA16Float;
    _metalLayer.framebufferOnly    = YES;
    _metalLayer.maximumDrawableCount = 2;
    _metalLayer.backgroundColor = [UIColor blackColor].CGColor;

    CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceExtendedLinearSRGB);
    _metalLayer.colorspace = cs;
    CGColorSpaceRelease(cs);

    if (@available(iOS 16.0, tvOS 16.0, *)) {
        _metalLayer.wantsExtendedDynamicRangeContent = YES;
    }
    _firstMetalFrameRendered = NO;

    // Size to match the existing display-layer logic
    CGSize videoSize;
    if (_view.bounds.size.width > _view.bounds.size.height * _streamAspectRatio) {
        videoSize = CGSizeMake(_view.bounds.size.height * _streamAspectRatio, _view.bounds.size.height);
    } else {
        videoSize = CGSizeMake(_view.bounds.size.width, _view.bounds.size.width / _streamAspectRatio);
    }
    _metalLayer.position = CGPointMake(CGRectGetMidX(_view.bounds), CGRectGetMidY(_view.bounds));
    _metalLayer.bounds   = CGRectMake(0, 0, videoSize.width, videoSize.height);

    CGFloat scale = [UIScreen mainScreen].scale;
    _metalLayer.drawableSize = CGSizeMake(videoSize.width * scale, videoSize.height * scale);

    // Show the layer immediately so nextDrawable never returns nil on a hidden layer.
    // displayLayer is already hidden (set in reinitializeDisplayLayer).
    _metalLayer.hidden = NO;
    [_view.layer addSublayer:_metalLayer];

    Log(LOG_I, @"[SDR→HDR] Metal renderer ready (headroom %.1fx = %.0f nits)", _headroom, _peakNits);
}

- (void)teardownMetalRenderer {
    // Signal the background decode loop to stop consuming new frames.
    _metalDecoding = NO;
    _metalDecodeQueue = nil;

    if (_decompressionSession != NULL) {
        // Wait for any in-flight async VT decode callbacks to complete before
        // we invalidate the session and release Metal objects they reference.
        VTDecompressionSessionWaitForAsynchronousFrames(_decompressionSession);
        VTDecompressionSessionInvalidate(_decompressionSession);
        CFRelease(_decompressionSession);
        _decompressionSession = NULL;
    }
    if (_metalTextureCache != NULL) {
        CFRelease(_metalTextureCache);
        _metalTextureCache = NULL;
    }
    [_metalLayer removeFromSuperlayer];
    _metalLayer          = nil;
    _metalPipelineState  = nil;
    _metalCommandQueue   = nil;
    _metalDevice         = nil;
}

- (void)recreateDecompressionSession {
    if (_decompressionSession != NULL) {
        VTDecompressionSessionInvalidate(_decompressionSession);
        CFRelease(_decompressionSession);
        _decompressionSession = NULL;
    }

    if (formatDesc == nil) return;

    NSDictionary* outputAttrs = @{
        (__bridge NSString*)kCVPixelBufferPixelFormatTypeKey:
            @(kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange),
        (__bridge NSString*)kCVPixelBufferMetalCompatibilityKey: @YES,
    };

    // Real-time properties: minimise buffering and enforce hardware decode.
    // kVTDecompressionPropertyKey_RealTime stops VT from buffering frames for
    // B-frame reordering / power-efficiency — critical for low-latency streaming.
    NSDictionary* sessionProps = @{
        (__bridge NSString*)kVTDecompressionPropertyKey_RealTime: @YES,
        (__bridge NSString*)kVTVideoDecoderSpecification_EnableHardwareAcceleratedVideoDecoder: @YES,
        (__bridge NSString*)kVTVideoDecoderSpecification_RequireHardwareAcceleratedVideoDecoder: @YES,
    };

    VTDecompressionOutputCallbackRecord cb = { VTDecompressionCallback, (__bridge void*)self };

    OSStatus status = VTDecompressionSessionCreate(
        kCFAllocatorDefault,
        formatDesc,
        (__bridge CFDictionaryRef)sessionProps,
        (__bridge CFDictionaryRef)outputAttrs,
        &cb,
        &_decompressionSession);

    if (status != noErr) {
        Log(LOG_E, @"[SDR→HDR] VTDecompressionSessionCreate failed: %d", (int)status);
        _decompressionSession = NULL;
    }
}

- (void)renderPixelBuffer:(CVPixelBufferRef)pixelBuffer {
    if (_metalLayer == nil || _metalPipelineState == nil || _metalCommandQueue == nil) return;
    if (_metalTextureCache == NULL) return;

    // Signal first-frame visibility (replaces the IDR-based call in submitDecodeBuffer,
    // which is no longer safe to use after switching to async VT decode).
    if (!_firstMetalFrameRendered) {
        _firstMetalFrameRendered = YES;
        id<ConnectionCallbacks> cb = _callbacks;
        dispatch_async(dispatch_get_main_queue(), ^{ [cb videoContentShown]; });
    }

    // With allowsNextDrawableTimeout=NO and maximumDrawableCount=1 the layer returns
    // nil immediately rather than blocking if the previous frame is still on-screen.
    // Drop the frame in that case — the display link will deliver the next one shortly.
    id<CAMetalDrawable> drawable = [_metalLayer nextDrawable];
    if (drawable == nil) return;

    size_t width  = CVPixelBufferGetWidth(pixelBuffer);
    size_t height = CVPixelBufferGetHeight(pixelBuffer);

    // Create Metal textures wrapping the CVPixelBuffer planes (zero-copy)
    CVMetalTextureRef yRef    = NULL;
    CVMetalTextureRef cbcrRef = NULL;

    CVReturn yRet = CVMetalTextureCacheCreateTextureFromImage(
        kCFAllocatorDefault, _metalTextureCache, pixelBuffer, nil,
        MTLPixelFormatR8Unorm, width, height, 0, &yRef);

    CVReturn cbcrRet = CVMetalTextureCacheCreateTextureFromImage(
        kCFAllocatorDefault, _metalTextureCache, pixelBuffer, nil,
        MTLPixelFormatRG8Unorm, width / 2, height / 2, 1, &cbcrRef);

    if (yRet != kCVReturnSuccess || cbcrRet != kCVReturnSuccess || yRef == NULL || cbcrRef == NULL) {
        if (yRef)    CFRelease(yRef);
        if (cbcrRef) CFRelease(cbcrRef);
        return;
    }

    id<MTLTexture> yTex    = CVMetalTextureGetTexture(yRef);
    id<MTLTexture> cbcrTex = CVMetalTextureGetTexture(cbcrRef);

    MTLRenderPassDescriptor* pass = [MTLRenderPassDescriptor renderPassDescriptor];
    pass.colorAttachments[0].texture     = drawable.texture;
    pass.colorAttachments[0].loadAction  = MTLLoadActionClear;
    pass.colorAttachments[0].clearColor  = MTLClearColorMake(0, 0, 0, 1);
    pass.colorAttachments[0].storeAction = MTLStoreActionStore;

    id<MTLCommandBuffer>        cmdBuf  = [_metalCommandQueue commandBuffer];
    id<MTLRenderCommandEncoder> encoder = [cmdBuf renderCommandEncoderWithDescriptor:pass];

    [encoder setRenderPipelineState:_metalPipelineState];
    [encoder setFragmentTexture:yTex    atIndex:0];
    [encoder setFragmentTexture:cbcrTex atIndex:1];
    float h = _headroom;
    [encoder setFragmentBytes:&h length:sizeof(h) atIndex:0];

    // Full-screen quad (triangle strip, 4 vertices generated in vertex shader)
    [encoder drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
    [encoder endEncoding];

    [cmdBuf presentDrawable:drawable];
    [cmdBuf commit];

    CFRelease(yRef);
    CFRelease(cbcrRef);
    CVMetalTextureCacheFlush(_metalTextureCache, 0);
}

- (void)start
{
    _displayLink = [CADisplayLink displayLinkWithTarget:self selector:@selector(displayLinkCallback:)];
    if (@available(iOS 15.0, tvOS 15.0, *)) {
        _displayLink.preferredFrameRateRange = CAFrameRateRangeMake(self->frameRate, self->frameRate, self->frameRate);
    }
    else {
        _displayLink.preferredFramesPerSecond = self->frameRate;
    }
    [_displayLink addToRunLoop:[NSRunLoop mainRunLoop] forMode:NSDefaultRunLoopMode];

    if ([self isUsingMetalRenderer]) {
        // For the Metal path, use a dedicated blocking thread instead of polling
        // from the display link. LiWaitForNextVideoFrame() blocks until a frame
        // arrives, so frames are processed immediately on receipt rather than
        // waiting for the next vsync tick (saving up to one full frame period).
        _metalDecoding = YES;
        _metalDecodeQueue = dispatch_queue_create("com.moonlight.metalDecode",
                                                  dispatch_queue_attr_make_with_qos_class(
                                                      DISPATCH_QUEUE_SERIAL,
                                                      QOS_CLASS_USER_INTERACTIVE, 0));
        dispatch_async(_metalDecodeQueue, ^{
            VIDEO_FRAME_HANDLE handle;
            PDECODE_UNIT du;
            while (self->_metalDecoding && LiWaitForNextVideoFrame(&handle, &du)) {
                LiCompleteVideoFrame(handle, DrSubmitDecodeUnit(du));
            }
        });
    }
}

// TODO: Refactor this
int DrSubmitDecodeUnit(PDECODE_UNIT decodeUnit);

- (void)displayLinkCallback:(CADisplayLink *)sender
{
    // Metal path has its own background blocking-poll thread; nothing to do here.
    if ([self isUsingMetalRenderer]) return;

    VIDEO_FRAME_HANDLE handle;
    PDECODE_UNIT du;
    
    while (LiPollNextVideoFrame(&handle, &du)) {
        LiCompleteVideoFrame(handle, DrSubmitDecodeUnit(du));
        
        if (framePacing) {
            // Calculate the actual display refresh rate
            double displayRefreshRate = 1 / (_displayLink.targetTimestamp - _displayLink.timestamp);
            
            // Only pace frames if the display refresh rate is >= 90% of our stream frame rate.
            // Battery saver, accessibility settings, or device thermals can cause the actual
            // refresh rate of the display to drop below the physical maximum.
            if (displayRefreshRate >= frameRate * 0.9f) {
                // Keep one pending frame to smooth out gaps due to
                // network jitter at the cost of 1 frame of latency
                if (LiGetPendingVideoFrames() == 1) {
                    break;
                }
            }
        }
    }
}

- (void)stop
{
    [_displayLink invalidate];
    if (_peakNits > 0.0f) {
        [self teardownMetalRenderer];
    }
}

#define NALU_START_PREFIX_SIZE 3
#define NAL_LENGTH_PREFIX_SIZE 4

- (void)updateAnnexBBufferForRange:(CMBlockBufferRef)frameBuffer dataBlock:(CMBlockBufferRef)dataBuffer offset:(int)offset length:(int)nalLength
{
    OSStatus status;
    size_t oldOffset = CMBlockBufferGetDataLength(frameBuffer);
    
    // Append a 4 byte buffer to the frame block for the length prefix
    status = CMBlockBufferAppendMemoryBlock(frameBuffer, NULL,
                                            NAL_LENGTH_PREFIX_SIZE,
                                            kCFAllocatorDefault, NULL, 0,
                                            NAL_LENGTH_PREFIX_SIZE, 0);
    if (status != noErr) {
        Log(LOG_E, @"CMBlockBufferAppendMemoryBlock failed: %d", (int)status);
        return;
    }
    
    // Write the length prefix to the new buffer
    const int dataLength = nalLength - NALU_START_PREFIX_SIZE;
    const uint8_t lengthBytes[] = {(uint8_t)(dataLength >> 24), (uint8_t)(dataLength >> 16),
        (uint8_t)(dataLength >> 8), (uint8_t)dataLength};
    status = CMBlockBufferReplaceDataBytes(lengthBytes, frameBuffer,
                                           oldOffset, NAL_LENGTH_PREFIX_SIZE);
    if (status != noErr) {
        Log(LOG_E, @"CMBlockBufferReplaceDataBytes failed: %d", (int)status);
        return;
    }
    
    // Attach the data buffer to the frame buffer by reference
    status = CMBlockBufferAppendBufferReference(frameBuffer, dataBuffer, offset + NALU_START_PREFIX_SIZE, dataLength, 0);
    if (status != noErr) {
        Log(LOG_E, @"CMBlockBufferAppendBufferReference failed: %d", (int)status);
        return;
    }
}

- (NSData*)getAv1CodecConfigurationBox:(NSData*)frameData  {
    AVIOContext* ioctx = NULL;
    int err;
    
    err = avio_open_dyn_buf(&ioctx);
    if (err < 0) {
        Log(LOG_E, @"avio_open_dyn_buf() failed: %d", err);
        return nil;
    }

    // Submit the IDR frame to write the av1C blob
    err = ff_isom_write_av1c(ioctx, (uint8_t*)frameData.bytes, (int)frameData.length, 1);
    if (err < 0) {
        Log(LOG_E, @"ff_isom_write_av1c() failed: %d", err);
        // Fall-through to close and free buffer
    }
    
    // Close the dynbuf and get the underlying buffer back (which we must free)
    uint8_t* av1cBuf = NULL;
    int av1cBufLen = avio_close_dyn_buf(ioctx, &av1cBuf);
    
    Log(LOG_I, @"av1C block is %d bytes", av1cBufLen);
    
    // Only return data if ff_isom_write_av1c() was successful
    NSData* data = nil;
    if (err >= 0 && av1cBufLen > 0) {
        data = [NSData dataWithBytes:av1cBuf length:av1cBufLen];
    }
    else {
        data = nil;
    }
    
    av_free(av1cBuf);
    return data;
}

// Much of this logic comes from Chrome
- (CMVideoFormatDescriptionRef)createAV1FormatDescriptionForIDRFrame:(NSData*)frameData {
    NSMutableDictionary* extensions = [[NSMutableDictionary alloc] init];

    CodedBitstreamContext* cbsCtx = NULL;
    int err = ff_cbs_init(&cbsCtx, AV_CODEC_ID_AV1, NULL);
    if (err < 0) {
        Log(LOG_E, @"ff_cbs_init() failed: %d", err);
        return nil;
    }
    
    AVPacket avPacket = {};
    avPacket.data = (uint8_t*)frameData.bytes;
    avPacket.size = (int)frameData.length;
    
    // Read the sequence header OBU
    CodedBitstreamFragment cbsFrag = {};
    err = ff_cbs_read_packet(cbsCtx, &cbsFrag, &avPacket);
    if (err < 0) {
        Log(LOG_E, @"ff_cbs_read_packet() failed: %d", err);
        ff_cbs_close(&cbsCtx);
        return nil;
    }
    
#define SET_CFSTR_EXTENSION(key, value) extensions[(__bridge NSString*)key] = (__bridge NSString*)(value)
#define SET_EXTENSION(key, value) extensions[(__bridge NSString*)key] = (value)

    SET_EXTENSION(kCMFormatDescriptionExtension_FormatName, @"av01");
    
    // We use the value for YUV without alpha, same as Chrome
    // https://developer.apple.com/library/archive/qa/qa1183/_index.html
    SET_EXTENSION(kCMFormatDescriptionExtension_Depth, @24);
    
    CodedBitstreamAV1Context* bitstreamCtx = (CodedBitstreamAV1Context*)cbsCtx->priv_data;
    AV1RawSequenceHeader* seqHeader = bitstreamCtx->sequence_header;
    if (seqHeader == NULL) {
        Log(LOG_E, @"AV1 sequence header not found in IDR frame!");
        ff_cbs_fragment_free(&cbsFrag);
        ff_cbs_close(&cbsCtx);
        return nil;
    }
    
    switch (seqHeader->color_config.color_primaries) {
        case 1: // CP_BT_709
            SET_CFSTR_EXTENSION(kCMFormatDescriptionExtension_ColorPrimaries,
                                kCMFormatDescriptionColorPrimaries_ITU_R_709_2);
            break;
            
        case 6: // CP_BT_601
            SET_CFSTR_EXTENSION(kCMFormatDescriptionExtension_ColorPrimaries,
                                kCMFormatDescriptionColorPrimaries_SMPTE_C);
            break;
            
        case 9: // CP_BT_2020
            SET_CFSTR_EXTENSION(kCMFormatDescriptionExtension_ColorPrimaries,
                                kCMFormatDescriptionColorPrimaries_ITU_R_2020);
            break;
            
        default:
            Log(LOG_W, @"Unsupported color_primaries value: %d", seqHeader->color_config.color_primaries);
            break;
    }
    
    switch (seqHeader->color_config.transfer_characteristics) {
        case 1: // TC_BT_709
        case 6: // TC_BT_601
            SET_CFSTR_EXTENSION(kCMFormatDescriptionExtension_TransferFunction,
                                kCMFormatDescriptionTransferFunction_ITU_R_709_2);
            break;
            
        case 7: // TC_SMPTE_240
            SET_CFSTR_EXTENSION(kCMFormatDescriptionExtension_TransferFunction,
                                kCMFormatDescriptionTransferFunction_SMPTE_240M_1995);
            break;
            
        case 8: // TC_LINEAR
            SET_CFSTR_EXTENSION(kCMFormatDescriptionExtension_TransferFunction,
                                kCMFormatDescriptionTransferFunction_Linear);
            break;
            
        case 14: // TC_BT_2020_10_BIT
        case 15: // TC_BT_2020_12_BIT
            SET_CFSTR_EXTENSION(kCMFormatDescriptionExtension_TransferFunction,
                                kCMFormatDescriptionTransferFunction_ITU_R_2020);
            break;
            
        case 16: // TC_SMPTE_2084
            SET_CFSTR_EXTENSION(kCMFormatDescriptionExtension_TransferFunction,
                                kCMFormatDescriptionTransferFunction_SMPTE_ST_2084_PQ);
            break;
            
        case 17: // TC_HLG
            SET_CFSTR_EXTENSION(kCMFormatDescriptionExtension_TransferFunction,
                                kCMFormatDescriptionTransferFunction_ITU_R_2100_HLG);
            break;
            
        default:
            Log(LOG_W, @"Unsupported transfer_characteristics value: %d", seqHeader->color_config.transfer_characteristics);
            break;
    }
    
    switch (seqHeader->color_config.matrix_coefficients) {
        case 1: // MC_BT_709
            SET_CFSTR_EXTENSION(kCMFormatDescriptionExtension_YCbCrMatrix,
                                kCMFormatDescriptionYCbCrMatrix_ITU_R_709_2);
            break;
            
        case 6: // MC_BT_601
            SET_CFSTR_EXTENSION(kCMFormatDescriptionExtension_YCbCrMatrix,
                                kCMFormatDescriptionYCbCrMatrix_ITU_R_601_4);
            break;
            
        case 7: // MC_SMPTE_240
            SET_CFSTR_EXTENSION(kCMFormatDescriptionExtension_YCbCrMatrix,
                                kCMFormatDescriptionYCbCrMatrix_SMPTE_240M_1995);
            break;
            
        case 9: // MC_BT_2020_NCL
            SET_CFSTR_EXTENSION(kCMFormatDescriptionExtension_YCbCrMatrix,
                                kCMFormatDescriptionYCbCrMatrix_ITU_R_2020);
            break;
            
        default:
            Log(LOG_W, @"Unsupported matrix_coefficients value: %d", seqHeader->color_config.matrix_coefficients);
            break;
    }
    
    SET_EXTENSION(kCMFormatDescriptionExtension_FullRangeVideo, @(seqHeader->color_config.color_range == 1));
    
    // Progressive content
    SET_EXTENSION(kCMFormatDescriptionExtension_FieldCount, @(1));
    
    switch (seqHeader->color_config.chroma_sample_position) {
        case 1: // CSP_VERTICAL
            SET_CFSTR_EXTENSION(kCMFormatDescriptionExtension_ChromaLocationTopField,
                                kCMFormatDescriptionChromaLocation_Left);
            break;
            
        case 2: // CSP_COLOCATED
            SET_CFSTR_EXTENSION(kCMFormatDescriptionExtension_ChromaLocationTopField,
                                kCMFormatDescriptionChromaLocation_TopLeft);
            break;
            
        default:
            Log(LOG_W, @"Unsupported chroma_sample_position value: %d", seqHeader->color_config.chroma_sample_position);
            break;
    }
    
    if (contentLightLevelInfo) {
        SET_EXTENSION(kCMFormatDescriptionExtension_ContentLightLevelInfo, contentLightLevelInfo);
    }
    
    if (masteringDisplayColorVolume) {
        SET_EXTENSION(kCMFormatDescriptionExtension_MasteringDisplayColorVolume, masteringDisplayColorVolume);
    }
    
    // Referenced the VP9 code in Chrome that performs a similar function
    // https://source.chromium.org/chromium/chromium/src/+/main:media/gpu/mac/vt_config_util.mm;drc=977dc02c431b4979e34c7792bc3d646f649dacb4;l=155
    extensions[(__bridge NSString*)kCMFormatDescriptionExtension_SampleDescriptionExtensionAtoms] =
    @{
        @"av1C" : [self getAv1CodecConfigurationBox:frameData],
    };
    extensions[@"BitsPerComponent"] = @(bitstreamCtx->bit_depth);
    
#undef SET_EXTENSION
#undef SET_CFSTR_EXTENSION
    
    // AV1 doesn't have a special format description function like H.264 and HEVC have, so we just use the generic one
    CMVideoFormatDescriptionRef formatDesc = NULL;
    OSStatus status = CMVideoFormatDescriptionCreate(kCFAllocatorDefault, kCMVideoCodecType_AV1,
                                                     bitstreamCtx->frame_width, bitstreamCtx->frame_height,
                                                     (__bridge CFDictionaryRef)extensions,
                                                     &formatDesc);
    if (status != noErr) {
        Log(LOG_E, @"Failed to create AV1 format description: %d", (int)status);
        formatDesc = NULL;
    }
    
    ff_cbs_fragment_free(&cbsFrag);
    ff_cbs_close(&cbsCtx);
    return formatDesc;
}

// This function must free data for bufferType == BUFFER_TYPE_PICDATA
- (int)submitDecodeBuffer:(unsigned char *)data length:(int)length bufferType:(int)bufferType decodeUnit:(PDECODE_UNIT)du
{
    OSStatus status;
    
    // Construct a new format description object each time we receive an IDR frame
    if (du->frameType == FRAME_TYPE_IDR) {
        if (bufferType != BUFFER_TYPE_PICDATA) {
            if (bufferType == BUFFER_TYPE_VPS || bufferType == BUFFER_TYPE_SPS || bufferType == BUFFER_TYPE_PPS) {
                // Add new parameter set into the parameter set array
                int startLen = data[2] == 0x01 ? 3 : 4;
                [parameterSetBuffers addObject:[NSData dataWithBytes:&data[startLen] length:length - startLen]];
            }
            
            // Data is NOT to be freed here. It's a direct usage of the caller's buffer.
            
            // No frame data to submit for these NALUs
            return DR_OK;
        }
        
        // Create the new format description when we get the first picture data buffer of an IDR frame.
        // This is the only way we know that there is no more CSD for this frame.
        //
        // NB: This logic depends on the fact that we submit all picture data in one buffer!
        
        // Free the old format description
        if (formatDesc != NULL) {
            CFRelease(formatDesc);
            formatDesc = NULL;
        }
        
        if (videoFormat & VIDEO_FORMAT_MASK_H264) {
            // Construct parameter set arrays for the format description
            size_t parameterSetCount = [parameterSetBuffers count];
            const uint8_t* parameterSetPointers[parameterSetCount];
            size_t parameterSetSizes[parameterSetCount];
            for (int i = 0; i < parameterSetCount; i++) {
                NSData* parameterSet = parameterSetBuffers[i];
                parameterSetPointers[i] = parameterSet.bytes;
                parameterSetSizes[i] = parameterSet.length;
            }
            
            Log(LOG_I, @"Constructing new H264 format description");
            status = CMVideoFormatDescriptionCreateFromH264ParameterSets(kCFAllocatorDefault,
                                                                         parameterSetCount,
                                                                         parameterSetPointers,
                                                                         parameterSetSizes,
                                                                         NAL_LENGTH_PREFIX_SIZE,
                                                                         &formatDesc);
            if (status != noErr) {
                Log(LOG_E, @"Failed to create H264 format description: %d", (int)status);
                formatDesc = NULL;
            }
            
            // Free parameter set buffers after submission
            [parameterSetBuffers removeAllObjects];
        }
        else if (videoFormat & VIDEO_FORMAT_MASK_H265) {
            // Construct parameter set arrays for the format description
            size_t parameterSetCount = [parameterSetBuffers count];
            const uint8_t* parameterSetPointers[parameterSetCount];
            size_t parameterSetSizes[parameterSetCount];
            for (int i = 0; i < parameterSetCount; i++) {
                NSData* parameterSet = parameterSetBuffers[i];
                parameterSetPointers[i] = parameterSet.bytes;
                parameterSetSizes[i] = parameterSet.length;
            }
            
            Log(LOG_I, @"Constructing new HEVC format description");
            
            NSMutableDictionary* videoFormatParams = [[NSMutableDictionary alloc] init];
            
            if (contentLightLevelInfo) {
                [videoFormatParams setObject:contentLightLevelInfo forKey:(__bridge NSString*)kCMFormatDescriptionExtension_ContentLightLevelInfo];
            }
            
            if (masteringDisplayColorVolume) {
                [videoFormatParams setObject:masteringDisplayColorVolume forKey:(__bridge NSString*)kCMFormatDescriptionExtension_MasteringDisplayColorVolume];
            }
            
            status = CMVideoFormatDescriptionCreateFromHEVCParameterSets(kCFAllocatorDefault,
                                                                         parameterSetCount,
                                                                         parameterSetPointers,
                                                                         parameterSetSizes,
                                                                         NAL_LENGTH_PREFIX_SIZE,
                                                                         (__bridge CFDictionaryRef)videoFormatParams,
                                                                         &formatDesc);
            
            if (status != noErr) {
                Log(LOG_E, @"Failed to create HEVC format description: %d", (int)status);
                formatDesc = NULL;
            }
            
            // Free parameter set buffers after submission
            [parameterSetBuffers removeAllObjects];
        }
        else if (videoFormat & VIDEO_FORMAT_MASK_AV1) {
            NSData* fullFrameData = [NSData dataWithBytesNoCopy:data length:length freeWhenDone:NO];
            
            Log(LOG_I, @"Constructing new AV1 format description");
            formatDesc = [self createAV1FormatDescriptionForIDRFrame:fullFrameData];
        }
        else {
            // Unsupported codec!
            abort();
        }

        // When the Metal SDR→HDR renderer is active, (re-)create the
        // VTDecompressionSession whenever the format description changes.
        if ([self isUsingMetalRenderer]) {
            [self recreateDecompressionSession];
        }
    }
    
    if (formatDesc == NULL) {
        // Can't decode if we haven't gotten our parameter sets yet
        free(data);
        return DR_NEED_IDR;
    }
    
    // Check for previous decoder errors before doing anything
    // (Only relevant when using the AVSampleBufferDisplayLayer path.)
    if (![self isUsingMetalRenderer] &&
        displayLayer.status == AVQueuedSampleBufferRenderingStatusFailed) {
        Log(LOG_E, @"Display layer rendering failed: %@", displayLayer.error);
        
        // Recreate the display layer. We are already on the main thread,
        // so this is safe to do right here.
        [self reinitializeDisplayLayer];
        
        // Request an IDR frame to initialize the new decoder
        free(data);
        return DR_NEED_IDR;
    }
    
    // Now we're decoding actual frame data here
    CMBlockBufferRef frameBlockBuffer;
    CMBlockBufferRef dataBlockBuffer;
    
    status = CMBlockBufferCreateWithMemoryBlock(NULL, data, length, kCFAllocatorDefault, NULL, 0, length, 0, &dataBlockBuffer);
    if (status != noErr) {
        Log(LOG_E, @"CMBlockBufferCreateWithMemoryBlock failed: %d", (int)status);
        free(data);
        return DR_NEED_IDR;
    }
    
    // From now on, CMBlockBuffer owns the data pointer and will free it when it's dereferenced
    
    status = CMBlockBufferCreateEmpty(NULL, 0, 0, &frameBlockBuffer);
    if (status != noErr) {
        Log(LOG_E, @"CMBlockBufferCreateEmpty failed: %d", (int)status);
        CFRelease(dataBlockBuffer);
        return DR_NEED_IDR;
    }
    
    // H.264 and HEVC formats require NAL prefix fixups from Annex B to length-delimited
    if (videoFormat & (VIDEO_FORMAT_MASK_H264 | VIDEO_FORMAT_MASK_H265)) {
        int lastOffset = -1;
        for (int i = 0; i < length - NALU_START_PREFIX_SIZE; i++) {
            // Search for a NALU
            if (data[i] == 0 && data[i+1] == 0 && data[i+2] == 1) {
                // It's the start of a new NALU
                if (lastOffset != -1) {
                    // We've seen a start before this so enqueue that NALU
                    [self updateAnnexBBufferForRange:frameBlockBuffer dataBlock:dataBlockBuffer offset:lastOffset length:i - lastOffset];
                }
                
                lastOffset = i;
            }
        }
        
        if (lastOffset != -1) {
            // Enqueue the remaining data
            [self updateAnnexBBufferForRange:frameBlockBuffer dataBlock:dataBlockBuffer offset:lastOffset length:length - lastOffset];
        }
    }
    else {
        // For formats that require no length-changing fixups, just append a reference to the raw data block
        status = CMBlockBufferAppendBufferReference(frameBlockBuffer, dataBlockBuffer, 0, length, 0);
        if (status != noErr) {
            Log(LOG_E, @"CMBlockBufferAppendBufferReference failed: %d", (int)status);
            return DR_NEED_IDR;
        }
    }
        
    CMSampleBufferRef sampleBuffer;
    
    CMSampleTimingInfo sampleTiming = {kCMTimeInvalid, CMTimeMake(du->presentationTimeMs, 1000), kCMTimeInvalid};
    
    status = CMSampleBufferCreateReady(kCFAllocatorDefault,
                                  frameBlockBuffer,
                                  formatDesc, 1, 1,
                                  &sampleTiming, 0, NULL,
                                  &sampleBuffer);
    if (status != noErr) {
        Log(LOG_E, @"CMSampleBufferCreate failed: %d", (int)status);
        CFRelease(dataBlockBuffer);
        CFRelease(frameBlockBuffer);
        return DR_NEED_IDR;
    }

    if ([self isUsingMetalRenderer] && self->_decompressionSession != NULL) {
        // Metal path: async VT decode — callback fires on VT's thread, never blocking the display link.
        VTDecodeFrameFlags decodeFlags = kVTDecodeFrame_EnableAsynchronousDecompression |
                                         kVTDecodeFrame_1xRealTimePlayback;
        VTDecodeInfoFlags  infoFlags   = 0;
        OSStatus vtStatus = VTDecompressionSessionDecodeFrame(
            self->_decompressionSession, sampleBuffer,
            decodeFlags, NULL, &infoFlags);

        if (vtStatus != noErr) {
            // Session-level error (session invalidated, etc.)
            Log(LOG_E, @"[SDR→HDR] VTDecompressionSessionDecodeFrame failed: %d — requesting IDR", (int)vtStatus);
            CFRelease(dataBlockBuffer);
            CFRelease(frameBlockBuffer);
            CFRelease(sampleBuffer);
            return DR_NEED_IDR;
        }
        // Frame-level decode results (success or per-frame errors) are handled in the VT callback.
    } else {
        // Standard AVSampleBufferDisplayLayer path
        [self->displayLayer enqueueSampleBuffer:sampleBuffer];

        if (du->frameType == FRAME_TYPE_IDR) {
            self->displayLayer.hidden = NO;
            [self->_callbacks videoContentShown];
        }
    }
    
    // Dereference the buffers
    CFRelease(dataBlockBuffer);
    CFRelease(frameBlockBuffer);
    CFRelease(sampleBuffer);
    
    return DR_OK;
}

- (void)setHdrMode:(BOOL)enabled {
    // When the Metal SDR→HDR renderer is enabled, switch between the Metal layer
    // (SDR content) and the AVSampleBufferDisplayLayer (real HDR content).
    if (_peakNits > 0.0f && _metalLayer != nil) {
        _hdrModeActive = enabled;
        // Real HDR: use the standard displayLayer; SDR: use the Metal layer.
        displayLayer.hidden = !enabled;
        _metalLayer.hidden  = enabled;
        Log(LOG_I, @"[SDR→HDR] HDR mode %@; switching to %@ renderer",
            enabled ? @"ON" : @"OFF",
            enabled ? @"displayLayer" : @"Metal");
    }

    SS_HDR_METADATA hdrMetadata;
    
    BOOL hasMetadata = enabled && LiGetHdrMetadata(&hdrMetadata);
    BOOL metadataChanged = NO;
    
    if (hasMetadata && hdrMetadata.displayPrimaries[0].x != 0 && hdrMetadata.maxDisplayLuminance != 0) {
        // This data is all in big-endian
        struct {
          vector_ushort2 primaries[3];
          vector_ushort2 white_point;
          uint32_t luminance_max;
          uint32_t luminance_min;
        } __attribute__((packed, aligned(4))) mdcv;

        // mdcv is in GBR order while SS_HDR_METADATA is in RGB order
        mdcv.primaries[0].x = __builtin_bswap16(hdrMetadata.displayPrimaries[1].x);
        mdcv.primaries[0].y = __builtin_bswap16(hdrMetadata.displayPrimaries[1].y);
        mdcv.primaries[1].x = __builtin_bswap16(hdrMetadata.displayPrimaries[2].x);
        mdcv.primaries[1].y = __builtin_bswap16(hdrMetadata.displayPrimaries[2].y);
        mdcv.primaries[2].x = __builtin_bswap16(hdrMetadata.displayPrimaries[0].x);
        mdcv.primaries[2].y = __builtin_bswap16(hdrMetadata.displayPrimaries[0].y);

        mdcv.white_point.x = __builtin_bswap16(hdrMetadata.whitePoint.x);
        mdcv.white_point.y = __builtin_bswap16(hdrMetadata.whitePoint.y);

        // These luminance values are in 10000ths of a nit
        mdcv.luminance_max = __builtin_bswap32((uint32_t)hdrMetadata.maxDisplayLuminance * 10000);
        mdcv.luminance_min = __builtin_bswap32(hdrMetadata.minDisplayLuminance);

        NSData* newMdcv = [NSData dataWithBytes:&mdcv length:sizeof(mdcv)];
        if (masteringDisplayColorVolume == nil || ![newMdcv isEqualToData:masteringDisplayColorVolume]) {
            masteringDisplayColorVolume = newMdcv;
            metadataChanged = YES;
        }
    }
    else if (masteringDisplayColorVolume != nil) {
        masteringDisplayColorVolume = nil;
        metadataChanged = YES;
    }
    
    if (hasMetadata && hdrMetadata.maxContentLightLevel != 0 && hdrMetadata.maxFrameAverageLightLevel != 0) {
        // This data is all in big-endian
        struct {
            uint16_t max_content_light_level;
            uint16_t max_frame_average_light_level;
        } __attribute__((packed, aligned(2))) cll;

        cll.max_content_light_level = __builtin_bswap16(hdrMetadata.maxContentLightLevel);
        cll.max_frame_average_light_level = __builtin_bswap16(hdrMetadata.maxFrameAverageLightLevel);

        NSData* newCll = [NSData dataWithBytes:&cll length:sizeof(cll)];
        if (contentLightLevelInfo == nil || ![newCll isEqualToData:contentLightLevelInfo]) {
            contentLightLevelInfo = newCll;
            metadataChanged = YES;
        }
    }
    else if (contentLightLevelInfo != nil) {
        contentLightLevelInfo = nil;
        metadataChanged = YES;
    }
    
    // If the metadata changed, request an IDR frame to re-create the CMVideoFormatDescription
    if (metadataChanged) {
        LiRequestIdrFrame();
    }
}

@end
