// Borrowed current-submission LightSystem packet. No new map, light
// list, texture owner or GPU allocation. Do not retain past the pass.
#pragma once
#include "engine/render/GeometryClipmapLocalLightingShaders.h"
#include "engine/render/Lights.h"
namespace aiverse::render {
static_assert(sizeof(LightUniforms)==2864,"canonical LightU ABI");
struct GeometryClipmapLocalLighting {
    const gfx::Device* device=nullptr;
    uint64_t fence=0;
    gfx::TextureHandle texture{};
    LightUniforms uniforms{};
};
inline bool validGeometryClipmapLocalLighting(gfx::Device& d,const GeometryClipmapLocalLighting& l) {
    if(l.device!=&d||!l.fence||l.fence!=d.gpuSubmissionFence()||!d.gpuHealthy()||
       !l.texture.valid()||!std::isfinite(l.uniforms.gridSize[0])||
       !std::isfinite(l.uniforms.info[0])||l.uniforms.info[0]<0.f||
       l.uniforms.info[0]>float(LightSystem::kMaxPixelLights)||
       l.uniforms.info[1]!=LightSystem::kMapRange||
       l.uniforms.sky[1]!=0.f||l.uniforms.env[0]!=0.f)return false;
    gfx::TextureInfo info{};
    if(!d.textureInfo(l.texture,info)||info.width<=0||info.height<=0)return false;
    const bool grid=l.uniforms.gridSize[0]>0.f;
    return grid?(info.format==gfx::PixelFormat::RGBA32F&&
                 l.uniforms.gridSize[3]==float(info.width)):
                 info.format==gfx::PixelFormat::RGBA8;
}
inline std::optional<GeometryClipmapLocalLighting> captureGeometryClipmapLocalLighting(
        gfx::Device& d,LightSystem& lights) {
    GeometryClipmapLocalLighting next;
    next.device=&d;next.fence=d.gpuSubmissionFence();
    if(!lights.rasterSurfaceSnapshot(d,next.uniforms,next.texture)||
       !validGeometryClipmapLocalLighting(d,next))return {};
    return next;
}
inline void bindGeometryClipmapLocalLighting(gfx::Device& d,
        const GeometryClipmapLocalLighting& l,bool vt,bool far) {
    d.setUniforms(kGeometryClipmapLocalLightUniformSlot,&l.uniforms,sizeof l.uniforms);
    d.setTexture(geometryClipmapLocalLightTextureSlot(vt,far),l.texture);
}
} // namespace aiverse::render
