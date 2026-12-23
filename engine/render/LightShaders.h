// Shader code of the dynamic lights (see Lights.h), kept apart from Shaders.h / ModelShaders.h so
// each lit shader only needs the declarations macro and one line in main().
//
// Light block (slot U2 in the lit shader, U4 in the model shader):
//   vec4 map  (origin.xz, 1/extent, enabled)
//   vec4 info (x per-pixel count, y map range, z flipY, w night emissive boost)
//   vec4 cloud (noise offset.xz, scale, coverage);
//   vec4 sky (x cloud shadow strength, y water reflection strength (0 = none), z/w 1 / view size)
//   vec4 env (x environment reflections from the light map on/off)
//   vec4 pos[8] (xyz, radius); vec4 col[8] (rgb * intensity, spot cosInner);
//   vec4 spot[8] (spot direction, cosOuter; < -1.5 = point light)
//   vec4 interiorInfo (x count), vec4 interior[48] (InteriorVolumes.h: 4 per volume)
// Light map texture: tex1 in the lit shader, tex7 in the model shader (RGBA8, light / range).
#pragma once
#include "engine/gfx/MetalShaderSource.h"

namespace aiverse::render::shaders {

// GLSL: block / sampler names are parameters because each shader has its own slots.
#define AIVERSE_GLSL_LIGHTS_AT(BLOCK, TEX) \
    "#ifndef AIVERSE_LIGHT_SHADOW\n#define AIVERSE_LIGHT_SHADOW(p, l, d) 1.0\n#endif\n" \
    "#ifndef AIVERSE_LAMP_SHADOW\n#define AIVERSE_LAMP_SHADOW(uv, d) 1.0\n#endif\n" \
    "layout(std140) uniform " BLOCK " { vec4 l_map; vec4 l_info; vec4 l_cloud; vec4 l_sky; vec4 l_env; vec4 l_pos[8]; vec4 l_col[8]; vec4 l_gridOrigin; vec4 l_gridSize; vec4 l_giPoint; vec4 l_giSun; vec4 l_giSky; vec4 l_spot[8]; vec4 l_interiorInfo; vec4 l_interior[48]; vec4 l_lampShape[96]; };\n" \
    "uniform highp sampler2D " TEX ";\n" \
    "#ifdef AIVERSE_MOBILE_SINGLE_COMPARE\n" \
    "bool useStaticLightGrid() { return false; }\n" \
    "#else\n" \
    "bool useStaticLightGrid() { return l_gridSize.x > 0.0; }\n" \
    "#endif\n" \
    "vec4 gridFetch(int i) { return texelFetch(" TEX ", ivec2(i % int(l_gridSize.w), i / int(l_gridSize.w)), 0); }\n" \
    "// Baked cube shadows (StaticPointShadows.h): per texel the hit distance and the hit plane normal.\n" \
    "int gridCubeFace(vec3 v, out vec2 uv) {\n" \
    "    vec3 a = abs(v); int face;\n" \
    "    if (a.x >= a.y && a.x >= a.z) {face=v.x>0.0?0:1;uv=vec2(v.x>0.0?-v.z:v.z,v.y)/a.x;}\n" \
    "    else if (a.y >= a.z) {face=v.y>0.0?2:3;uv=vec2(v.x,v.y>0.0?-v.z:v.z)/a.y;}\n" \
    "    else {face=v.z>0.0?4:5;uv=vec2(v.z>0.0?v.x:-v.x,v.y)/a.z;}\n" \
    "    return face;\n" \
    "}\n" \
    "// Unnormalised direction through face coordinates c (StaticShadowGeometry::cubeDirection).\n" \
    "vec3 gridCubeRay(int face, vec2 c) {\n" \
    "    if(face==0)return vec3(1,c.y,-c.x);\n" \
    "    if(face==1)return vec3(-1,c.y,c.x);\n" \
    "    if(face==2)return vec3(c.x,1,-c.y);\n" \
    "    if(face==3)return vec3(c.x,-1,c.y);\n" \
    "    if(face==4)return vec3(c.x,c.y,1);\n" \
    "    return vec3(-c.x,c.y,-1);\n" \
    "}\n" \
    "// A filter texel past a face edge continues on the neighbouring face (no clamped, smeared seams).\n" \
    "void gridCubeWrap(int resolution, inout int face, inout ivec2 pixel) {\n" \
    "    if (pixel.x>=0 && pixel.y>=0 && pixel.x<resolution && pixel.y<resolution) return;\n" \
    "    vec2 uv; face = gridCubeFace(gridCubeRay(face,(vec2(pixel)+0.5)*2.0/float(resolution)-1.0), uv);\n" \
    "    pixel = clamp(ivec2(floor((uv*0.5+0.5)*float(resolution))), ivec2(0), ivec2(resolution-1));\n" \
    "}\n" \
    "// One cube texel compared with the receiver. The stored hit plane is extended to the receiver's ray\n" \
    "// only when it is parallel to the receiver (the same surface or a parallel occluder): extending a\n" \
    "// plane across a convex edge (a box top seen from its side face) cast the sawtooth self-shadow.\n" \
    "float gridShadowCompare(int offset, int resolution, int face, ivec2 pixel, vec3 v, vec3 n, float distance, float bias) {\n" \
    "    gridCubeWrap(resolution, face, pixel);\n" \
    "    vec4 sampleDepth = gridFetch(offset+1+face*resolution*resolution+pixel.y*resolution+pixel.x);\n" \
    "    float depth = sampleDepth.x;\n" \
    "    vec3 ray = normalize(gridCubeRay(face,(vec2(pixel)+0.5)*2.0/float(resolution)-1.0));\n" \
    "    float receiverPlane = dot(sampleDepth.yzw,v);\n" \
    "    float samplePlane = dot(sampleDepth.yzw,ray);\n" \
    "    if(abs(dot(sampleDepth.yzw,n))>0.8 && abs(receiverPlane)>0.01 && receiverPlane*samplePlane>0.0)\n" \
    "        depth *= clamp(samplePlane/receiverPlane,0.5,2.0);\n" \
    "    return distance-bias <= depth ? 1.0 : 0.0;\n" \
    "}\n" \
    "// Cubic B-spline (support |x| < 2): smooth shadow filter weights.\n" \
    "float gridBspline(float x) { x = abs(x); return x < 1.0 ? 2.0/3.0 - x*x + 0.5*x*x*x : (x < 2.0 ? (2.0-x)*(2.0-x)*(2.0-x)/6.0 : 0.0); }\n" \
    "// Visibility of a receiver (direction = receiver - light, n = receiver normal) in a baked cube shadow.\n" \
    "// Normal offset: the lookup point moves off the surface by about one texel footprint (more at grazing\n" \
    "// light), which removes acne and convex-edge self-shadow without a large depth bias. Filter (continued\n" \
    "// across cube seams): taps >= 6 smooth B-spline PCF (6x6 compares); 2..5 tent PCF, 3x3 bilinear taps =\n" \
    "// 4x4 texel compares weighted (1-f,1,1,f) per axis; taps <= 1: plain bilinear PCF (2x2 compares).\n" \
    "float gridVisibility(int offset, vec3 direction, vec3 n, float ndl, int taps) {\n" \
    "    if (offset <= 0) return 1.0;\n" \
    "    vec4 meta = gridFetch(offset);\n" \
    "    int resolution = int(meta.x);\n" \
    "    float texel = 2.0 * length(direction) / float(resolution);\n" \
    "    float sinL = sqrt(max(1.0-ndl*ndl,0.0));\n" \
    "    vec3 p = direction + n * (texel * (0.5 + 1.5*sinL));\n" \
    "    float distance = length(p);\n" \
    "    vec3 v = p / max(distance, 1e-6);\n" \
    "    // Negative packed bias: fast filter requested by the scene (StaticPointShadow::fastFilter).\n" \
    "    if (meta.y < 0.0) taps = min(taps, 4);\n" \
    "    float bias = abs(meta.y) + texel * 0.5 * (1.0-ndl);\n" \
    "    vec2 uv; int face = gridCubeFace(v, uv);\n" \
    "    vec2 t = (uv*0.5+0.5)*float(resolution)-0.5;\n" \
    "    vec2 b = floor(t), f = t-b;\n" \
    "    ivec2 base = ivec2(b);\n" \
    "    if (taps <= 1) {\n" \
    "        return mix(mix(gridShadowCompare(offset,resolution,face,base+ivec2(0,0),v,n,distance,bias),gridShadowCompare(offset,resolution,face,base+ivec2(1,0),v,n,distance,bias),f.x),\n" \
    "                   mix(gridShadowCompare(offset,resolution,face,base+ivec2(0,1),v,n,distance,bias),gridShadowCompare(offset,resolution,face,base+ivec2(1,1),v,n,distance,bias),f.x),f.y);\n" \
    "    }\n" \
    "    float visible = 0.0;\n" \
    "    if (taps >= 6) {\n" \
    "        // Smooth PCF: 6x6 compares, separable cubic B-spline weights over 1.5 texels around the exact\n" \
    "        // lookup point (C2 in the sub-texel position, no tent kinks): the staircase of a magnified\n" \
    "        // texel edge on a grazing wall blends into one soft gradient. Static, no noise.\n" \
    "        // Area source (fract(meta.x) = source radius, StaticLightGrid.h): the filter widens with the\n" \
    "        // penumbra radius * (receiver - blocker) / blocker from a 4x4 blocker search (PCSS), so a\n" \
    "        // shadow is sharp at its contact and soft far from it instead of uniformly hard. The widening stops\n" \
    "        // at 2: 6 taps 4 texels apart printed 4 stacked copies of the edge (museum hall 3, terra-8).\n" \
    "        float spread = 1.0, sourceRadius = fract(meta.x);\n" \
    "        if (sourceRadius > 0.0) {\n" \
    "            float blockers = 0.0, count = 0.0;\n" \
    "            for (int j=-1; j<3; ++j) for (int i=-1; i<3; ++i) {\n" \
    "                int bf = face; ivec2 bp = base+ivec2(i,j); gridCubeWrap(resolution, bf, bp);\n" \
    "                float d = gridFetch(offset+1+bf*resolution*resolution+bp.y*resolution+bp.x).x;\n" \
    "                if (d < distance-bias) { blockers += d; count += 1.0; }\n" \
    "            }\n" \
    "            if (count > 0.0) { float blocker = blockers/count;\n" \
    "                spread = clamp(sourceRadius*(distance-blocker)/max(blocker,1e-3)/max(texel*1.5,1e-6), 1.0, 2.0); }\n" \
    "        }\n" \
    "        float wx[6], wy[6]; float sx = 0.0, sy = 0.0;\n" \
    "        for (int k=0; k<6; ++k) { wx[k] = gridBspline((float(k-2)-f.x)/1.5); wy[k] = gridBspline((float(k-2)-f.y)/1.5); sx += wx[k]; sy += wy[k]; }\n" \
    "        for (int j=0; j<6; ++j) {\n" \
    "            // no continue in this outer loop: with it Chrome on Windows links every lit program for about 30 s\n" \
    "            for (int i=0; i<6; ++i) if (!(wy[j] <= 0.0) && wx[i] > 0.0) {\n" \
    "                if (spread <= 1.0) { visible += wx[i]*wy[j]*gridShadowCompare(offset,resolution,face,base+ivec2(i-2,j-2),v,n,distance,bias); continue; }\n" \
    "                // widened taps fall between texels: bilinear PCF per tap (no blocky penumbra)\n" \
    "                vec2 q = t+(vec2(float(i-2),float(j-2))-f)*spread; vec2 qb = floor(q), qf = q-qb; ivec2 qi = ivec2(qb);\n" \
    "                visible += wx[i]*wy[j]*mix(mix(gridShadowCompare(offset,resolution,face,qi,v,n,distance,bias),gridShadowCompare(offset,resolution,face,qi+ivec2(1,0),v,n,distance,bias),qf.x),\n" \
    "                                           mix(gridShadowCompare(offset,resolution,face,qi+ivec2(0,1),v,n,distance,bias),gridShadowCompare(offset,resolution,face,qi+ivec2(1,1),v,n,distance,bias),qf.x),qf.y);\n" \
    "            }\n" \
    "        }\n" \
    "        return visible/max(sx*sy,1e-6);\n" \
    "    }\n" \
    "    for (int j=0; j<4; ++j) {\n" \
    "        float wy = j==0 ? 1.0-f.y : (j==3 ? f.y : 1.0);\n" \
    "        for (int i=0; i<4; ++i) {\n" \
    "            float wx = i==0 ? 1.0-f.x : (i==3 ? f.x : 1.0);\n" \
    "            visible += wx*wy*gridShadowCompare(offset,resolution,face,base+ivec2(i-1,j-1),v,n,distance,bias);\n" \
    "        }\n" \
    "    }\n" \
    "    return visible/9.0;\n" \
    "}\n" \
    "float probePlaneVisible(vec4 plane, vec3 q, float distance) {\n" \
    "    float normal2=dot(plane.yzw,plane.yzw),ratio=dot(plane.yzw,q);\n" \
    "    // Coplanar receivers remain visible even far from the stored cube-ray hit.\n" \
    "    // Clamping projected depth to twice radial depth creates false grazing-angle shadows.\n" \
    "    if(ratio>0.0 && ratio*ratio>0.0001*normal2*distance*distance)\n" \
    "        return ratio<=1.0+0.03*sqrt(normal2)?1.0:0.0;\n" \
    "    return distance-0.03<=plane.x?1.0:0.0;\n" \
    "}\n" \
    "float probeVisibility(int offset, vec3 q, float distance, bool highQuality, bool moments) {\n" \
    "    vec3 a=abs(q);vec2 uv;int face;\n" \
    "    if(a.x>=a.y && a.x>=a.z){face=q.x>0.0?0:1;uv=vec2(q.x>0.0?-q.z:q.z,q.y)/a.x;}\n" \
    "    else if(a.y>=a.z){face=q.y>0.0?2:3;uv=vec2(q.x,q.y>0.0?-q.z:q.z)/a.y;}\n" \
    "    else{face=q.z>0.0?4:5;uv=vec2(q.z>0.0?q.x:-q.x,q.y)/a.z;}\n" \
    "    vec2 texel=(uv*0.5+0.5)*4.0-0.5;\n" \
    "    vec2 fraction=fract(texel);float visible=0.0;\n" \
    "    if(moments){\n" \
    "        // Chebyshev bound on bilinearly filtered distance moments: soft partial occlusion.\n" \
    "        vec2 m=vec2(0.0);\n" \
    "        for(int tap=0;tap<4;++tap){\n" \
    "            vec2 corner=vec2(float(tap%2),float(tap/2));\n" \
    "            ivec2 pixel=ivec2(clamp(floor(texel)+corner,vec2(0),vec2(3)));\n" \
    "            vec2 w2=mix(vec2(1.0)-fraction,fraction,corner);\n" \
    "            m+=gridFetch(offset+4+face*16+pixel.y*4+pixel.x).xy*(w2.x*w2.y);\n" \
    "        }\n" \
    "        if(distance<=m.x)return 1.0;\n" \
    "        float variance=max(m.y-m.x*m.x,1e-4),excess=distance-m.x;\n" \
    "        float chebyshev=variance/(variance+excess*excess);return chebyshev*chebyshev*chebyshev;\n" \
    "    }\n" \
    "    if(!highQuality){\n" \
    "        // Four corners preserve narrow openings that a triangle footprint misses.\n" \
    "        vec2 base=floor(texel),inverse=vec2(1)-fraction;\n" \
    "        ivec2 p0=ivec2(clamp(base,vec2(0),vec2(3)));\n" \
    "        ivec2 p1=ivec2(clamp(base+vec2(1,0),vec2(0),vec2(3)));\n" \
    "        ivec2 p2=ivec2(clamp(base+vec2(0,1),vec2(0),vec2(3)));\n" \
    "        ivec2 p3=ivec2(clamp(base+vec2(1),vec2(0),vec2(3)));\n" \
    "        return inverse.x*inverse.y*probePlaneVisible(gridFetch(offset+4+face*16+p0.y*4+p0.x),q,distance)\n" \
    "             +fraction.x*inverse.y*probePlaneVisible(gridFetch(offset+4+face*16+p1.y*4+p1.x),q,distance)\n" \
    "             +inverse.x*fraction.y*probePlaneVisible(gridFetch(offset+4+face*16+p2.y*4+p2.x),q,distance)\n" \
    "             +fraction.x*fraction.y*probePlaneVisible(gridFetch(offset+4+face*16+p3.y*4+p3.x),q,distance);\n" \
    "    }\n" \
    "    for(int tap=0;tap<4;++tap){\n" \
    "        vec2 corner=vec2(float(tap%2),float(tap/2));\n" \
    "        ivec2 pixel=ivec2(clamp(floor(texel)+corner,vec2(0),vec2(3)));\n" \
    "        vec4 plane=gridFetch(offset+4+face*16+pixel.y*4+pixel.x);\n" \
    "        vec2 weights=mix(vec2(1.0)-fraction,fraction,corner);\n" \
    "        float weight=weights.x*weights.y;\n" \
    "        visible+=probePlaneVisible(plane,q,distance)*weight;\n" \
    "    }\n" \
    "    return visible;\n" \
    "}\n" \
    "vec3 gridIndirect(vec3 wpos, vec3 n, out float ambientVisibility) {\n" \
    "    ambientVisibility=1.0;\n" \
    "    if(l_giPoint.w<0.5)return vec3(0.0);\n" \
    "    if(gridFetch(0).z<=0.0)return vec3(0.0);\n" \
    "    vec3 coordinate=(wpos-l_gridOrigin.xyz)*l_gridOrigin.w-0.5;\n" \
    "    vec3 base=floor(coordinate),fraction=coordinate-base;\n" \
    "    vec3 result=vec3(0.0);float total=0.0,skyVisible=0.0;\n" \
    "    bool mobile=l_giPoint.w<1.5;\n" \
    "    vec3 fullResult=vec3(0.0);float fullTotal=0.0,fullSky=0.0;\n" \
    "    int first=fraction.x>=fraction.y?(fraction.x>=fraction.z?0:2):(fraction.y>=fraction.z?1:2);\n" \
    "    int last=fraction.x<=fraction.y?(fraction.x<=fraction.z?0:2):(fraction.y<=fraction.z?1:2);\n" \
    "    if(first==last)last=(first+2)%3;\n" \
    "    int middle=3-first-last;\n" \
    "    for(int i=0;i<8;++i){\n" \
    "        if(mobile && i==4 && total>=0.05)break;\n" \
    "        vec3 corner=vec3(float(i%2),float((i/2)%2),float(i/4));\n" \
    "        float tetraWeight=0.0;\n" \
    "        if(mobile){\n" \
    "            corner=vec3(0.0);\n" \
    "            if(i>=1)corner[first]=1.0;\n" \
    "            if(i>=2)corner[middle]=1.0;\n" \
    "            if(i>=3)corner[last]=1.0;\n" \
    "            tetraWeight=i==0?1.0-fraction[first]:i==1?fraction[first]-fraction[middle]:i==2?fraction[middle]-fraction[last]:fraction[last];\n" \
    "        }\n" \
    "        if(mobile && i>=4){\n" \
    "            corner=vec3(0.0);corner[last]=1.0;\n" \
    "            if(i==5){corner[last]=0.0;corner[middle]=1.0;}\n" \
    "            if(i==6)corner[first]=1.0;\n" \
    "            if(i==7)corner[middle]=1.0;\n" \
    "            tetraWeight=0.0;\n" \
    "        }\n" \
    "        vec3 cell=base+corner;\n" \
    "        if(cell.x<0.0||cell.y<0.0||cell.z<0.0||cell.x>=l_gridSize.x||cell.y>=l_gridSize.y||cell.z>=l_gridSize.z)continue;\n" \
    "        int index=int(cell.x+l_gridSize.x*(cell.y+l_gridSize.y*cell.z));\n" \
    "        vec4 cellHeader=gridFetch(index);int offset=int(cellHeader.z);if(offset<=0)continue;\n" \
    "        vec3 weights=mix(vec3(1.0)-fraction,fraction,corner);\n" \
    "        float spatial=weights.x*weights.y*weights.z;float weight=mobile?tetraWeight:spatial;\n" \
    "        if(max(weight,spatial)<=1e-6)continue;\n" \
    "        vec3 position=l_gridOrigin.xyz+(cell+0.5)/l_gridOrigin.w;\n" \
    "        vec3 delta=wpos-position;float distance=length(delta);\n" \
    "        float visible=1.0;\n" \
    "        if(mod(floor(cellHeader.w*0.0625),2.0)>=1.0){\n" \
    "            // Moment caches: receiver offset along the normal, smooth back-facing falloff, weak-weight crush.\n" \
    "            vec3 toProbe=distance>1e-5?-delta/distance:n;float facing=0.5*dot(toProbe,n)+0.5;\n" \
    "            vec3 biased=delta+n*(0.24/l_gridOrigin.w);float reach=length(biased);\n" \
    "            float v=reach>1e-5?max(probeVisibility(offset,biased,reach,!mobile,true),0.05):1.0;\n" \
    "            if(v<0.2)v*=v*v*25.0;\n" \
    "            visible=(facing*facing+0.2)*v;\n" \
    "        }else if(distance>1e-5)visible=probeVisibility(offset,delta,distance,!mobile,false);\n" \
    "        weight*=visible;spatial*=visible;\n" \
    "        if(max(weight,spatial)<=0.0)continue;\n" \
    "        vec4 normal=vec4(1.0,n);\n" \
    "        vec3 value=vec3(0.0);if(mod(cellHeader.w,2.0)>=1.0)value=vec3(dot(gridFetch(offset),normal),dot(gridFetch(offset+1),normal),dot(gridFetch(offset+2),normal));\n" \
    "        value*= l_giPoint.rgb;\n" \
    "        if(mod(floor(cellHeader.w*0.5),2.0)>=1.0 && dot(l_giSun.rgb,l_giSun.rgb)>0.0)value+=vec3(dot(gridFetch(offset+100),normal),dot(gridFetch(offset+101),normal),dot(gridFetch(offset+102),normal))*l_giSun.rgb;\n" \
    "        if(mod(floor(cellHeader.w*0.25),2.0)>=1.0 && dot(l_giSky.rgb,l_giSky.rgb)>0.0)value+=vec3(dot(gridFetch(offset+103),normal),dot(gridFetch(offset+104),normal),dot(gridFetch(offset+105),normal))*l_giSky.rgb;\n" \
    "        float sky=mod(floor(cellHeader.w*0.125),2.0)>=1.0?clamp(dot(gridFetch(offset+106),normal)/max(0.1,0.5+0.5*n.y),0.0,1.0):0.0;\n" \
    "        vec3 light=max(value,vec3(0.0));\n" \
    "        skyVisible+=sky*weight;result+=light*weight;total+=weight;\n" \
    "        if(mobile){fullResult+=light*spatial;fullSky+=sky*spatial;fullTotal+=spatial;}\n" \
    "    }\n" \
    "    vec3 radiance=total>1e-5?result/total:vec3(0.0);\n" \
    "    float ambient=total>1e-5?skyVisible/total:0.0;\n" \
    "    if(mobile && total<0.05){\n" \
    "        float trust=smoothstep(0.005,0.05,total);\n" \
    "        radiance=mix(fullTotal>1e-5?fullResult/fullTotal:vec3(0.0),radiance,trust);\n" \
    "        ambient=mix(fullTotal>1e-5?fullSky/fullTotal:0.0,ambient,trust);\n" \
    "    }\n" \
    "    vec3 location=(wpos-l_gridOrigin.xyz)*l_gridOrigin.w;\n" \
    "    if(mod(floor(gridFetch(0).w*0.125),2.0)>=1.0 && all(greaterThanEqual(location,vec3(0.0))) && all(lessThan(location,l_gridSize.xyz)))ambientVisibility=ambient;\n" \
    "    return radiance;\n" \
    "}\n" \
    "// AIVERSE_NO_LIGHT_GRID: hosts that never set a static light grid keep its code out of the program.\n" \
    "// Mali-T880 spent 24 s building the lit program with it and 1.6 s without (LightSystem refuses a grid then).\n" \
    "void gridLight(vec3 wpos, vec3 n, vec3 V, float rough, out vec3 dd, out vec3 ds, out float ambientVisibility, float indirectOcclusion) {\n" \
    "#ifdef AIVERSE_NO_LIGHT_GRID\n" \
    "    dd = vec3(0.0); ds = vec3(0.0); ambientVisibility = 1.0;\n" \
    "#else\n" \
    "    dd = gridIndirect(wpos,n,ambientVisibility)*indirectOcclusion; ds = vec3(0.0);\n" \
    "    vec3 cell = floor((wpos - l_gridOrigin.xyz) * l_gridOrigin.w);\n" \
    "    if (cell.x < 0.0 || cell.y < 0.0 || cell.z < 0.0 || cell.x >= l_gridSize.x || cell.y >= l_gridSize.y || cell.z >= l_gridSize.z) return;\n" \
    "    int index = int(cell.x + l_gridSize.x * (cell.y + l_gridSize.y * cell.z));\n" \
    "    vec4 header = gridFetch(index);\n" \
    "    float gloss = 1.0 - rough;\n" \
    "    float shin = mix(8.0, 256.0, gloss * gloss);\n" \
    "    for (int i = 0; i < int(header.y); ++i) {\n" \
    "        vec4 source = gridFetch(int(header.x) + i * 2);\n" \
    "        vec3 delta = source.xyz - wpos;\n" \
    "        float d2 = dot(delta, delta);\n" \
    "        if (d2 >= source.w * source.w) continue;\n" \
    "        vec3 L = delta * inversesqrt(max(d2, 1e-6));\n" \
    "        float ndl = max(dot(n, L), 0.0);\n" \
    "        if (ndl <= 0.0) continue;\n" \
    "        float a = 1.0 - d2 / (source.w * source.w);\n" \
    "        vec4 energy = gridFetch(int(header.x) + i * 2 + 1);\n" \
    "        float emission = 1.0, diffuseOnly = 0.0;\n" \
    "        if(energy.w>0.0){\n" \
    "            vec4 meta = gridFetch(int(energy.w));\n" \
    "            if(meta.z>0.5){diffuseOnly=1.0;emission=max(dot(gridFetch(int(meta.w)).xyz,-L),0.0);}\n" \
    "        }\n" \
    "        if(emission<=0.0)continue;\n" \
    "        float visibility = gridVisibility(int(energy.w), -delta, n, ndl, 6);\n" \
    "        if (visibility <= 0.0) continue;\n" \
    "        vec3 radiance = energy.rgb * l_giPoint.rgb * (a * a / (1.0 + d2)) * visibility * emission;\n" \
    "        vec3 H = L + V; H *= inversesqrt(max(dot(H,H),1e-6));\n" \
    "        dd += radiance * ndl;\n" \
    "        ds += radiance * (ndl * pow(max(dot(n,H),0.0),shin) * (shin+8.0)*0.04) * (1.0-diffuseOnly);\n" \
    "    }\n" \
    "#endif\n" \
    "}\n" \
    "void gridLight(vec3 wpos, vec3 n, vec3 V, float rough, out vec3 dd, out vec3 ds, out float ambientVisibility){gridLight(wpos,n,V,rough,dd,ds,ambientVisibility,1.0);}\n" \
    "void gridLight(vec3 wpos,vec3 n,vec3 V,float rough,out vec3 dd,out vec3 ds){float visibility;gridLight(wpos,n,V,rough,dd,ds,visibility);}\n" \
    "float nightGlow() { return l_info.w; }\n" \
    "/* unlit (2D) shaders: day/night tint and the light map at a world point; a block that was never */\n" \
    "/* bound (map range != 4) leaves sprites as they were */\n" \
    "bool lightsBound() { return abs(l_info.y - 4.0) < 0.01; }\n" \
    "vec3 unlitTint() { return lightsBound() ? l_env.yzw : vec3(1.0); }\n" \
    "vec3 mapLight(vec3 wpos) {\n" \
    "    if (!lightsBound() || l_map.w < 0.5) return vec3(0.0);\n" \
    "    vec2 uv = (wpos.xz - l_map.xy) * l_map.z;\n" \
    "    vec2 e = min(uv, 1.0 - uv);\n" \
    "    float fade = clamp(min(e.x, e.y) * 7.0, 0.0, 1.0);\n" \
    "    if (l_info.z > 0.5) uv.y = 1.0 - uv.y;\n" \
    "    return texture(" TEX ", uv).rgb * (l_info.y * fade);\n" \
    "}\n" \
    "float cloudShade(vec3 p) { /* drifting cloud shadows on the sun: a few sines, no texture */\n" \
    "    if (l_sky.x <= 0.0) return 1.0;\n" \
    "    vec2 q = p.xz * l_cloud.z + l_cloud.xy;\n" \
    "    float v = sin(q.x) * sin(q.y * 1.31) + 0.6 * sin(q.x * 2.13 + q.y * 1.71 + 1.7) * sin(q.y * 2.37 - q.x * 0.93);\n" \
    "    v = v * 0.4 + 0.5;\n" \
    "    return 1.0 - smoothstep(1.0 - l_cloud.w, 1.25 - l_cloud.w, v) * l_sky.x;\n" \
    "}\n" \
    "vec3 dynamicLight(vec3 wpos, vec3 n, vec3 V, float specK) {\n" \
    "    if (useStaticLightGrid()) { vec3 dd, ds; gridLight(wpos,n,V,0.5,dd,ds); return dd + ds * specK; }\n" \
    "    vec3 c = vec3(0.0);\n" \
    "    if (l_map.w > 0.5) { /* ground-level light: weaker than the 3D path so the tiers match */\n" \
    "        vec2 uv = (wpos.xz - l_map.xy) * l_map.z;\n" \
    "        vec2 e = min(uv, 1.0 - uv);\n" \
    "        float fade = clamp(min(e.x, e.y) * 7.0, 0.0, 1.0);\n" \
    "        if (l_info.z > 0.5) uv.y = 1.0 - uv.y;\n" \
    "        vec3 m = texture(" TEX ", uv).rgb * (l_info.y * fade);\n" \
    "        c = m * (0.4 + 0.3 * max(n.y, 0.0));\n" \
    "        if (specK > 0.6) { /* water: lights glitter on moving ripples (phase from the wind offset) */\n" \
    "            float r = sin(wpos.x * 3.1 + l_cloud.x * 9.0) * sin(wpos.z * 2.7 - l_cloud.y * 7.0) + 0.6 * sin((wpos.x + wpos.z) * 4.7 - l_cloud.x * 13.0);\n" \
    "            c += m * (specK * (0.25 + 0.35 * r * r));\n" \
    "        }\n" \
    "    }\n" \
    "    int cnt = int(l_info.x);\n" \
    "    for (int i = 0; i < 8; ++i) {\n" \
    "        if (i >= cnt) break;\n" \
    "        vec3 d = l_pos[i].xyz - wpos;\n" \
    "        float d2 = dot(d, d);\n" \
    "        float a = clamp(1.0 - d2 / (l_pos[i].w * l_pos[i].w), 0.0, 1.0);\n" \
    "        a *= a;\n" \
    "        vec3 L = d * inversesqrt(max(d2, 1e-6));\n" \
    "        if (l_spot[i].w > -1.5) { float sp = smoothstep(l_spot[i].w, l_col[i].w, dot(-L, l_spot[i].xyz)); a *= sp * sp; }\n" \
    "        float ndl = (max(dot(n, L), 0.0) - 0.5) * 0.6;   /* detail around the map light */\n" \
    "        float sp = pow(max(dot(n, normalize(L + V)), 0.0), 40.0) * specK;\n" \
    "        c += l_col[i].rgb * (a * (ndl + sp));\n" \
    "    }\n" \
    "    return max(c, vec3(0.0));\n" \
    "}\n" \
    "/* Interior volumes (InteriorVolumes.h): share of the hemisphere ambient a point inside a room sees; */\n" \
    "/* the doorway lets the outside ambient in again on surfaces facing it. 1 outside every volume. */\n" \
    "float interiorSky(vec3 p, vec3 n) {\n" \
    "    float vis = 1.0;\n" \
    "    int count = int(l_interiorInfo.x);\n" \
    "    for (int i = 0; i < 12; ++i) {\n" \
    "        if (i >= count) break;\n" \
    "        vec4 a = l_interior[i*4], b = l_interior[i*4+1], c = l_interior[i*4+2], r4 = l_interior[i*4+3];\n" \
    "        vec3 q = p - a.xyz;\n" \
    "        vec3 o = max(abs(vec3(q.x*r4.x + q.z*r4.y, q.y, -q.x*r4.y + q.z*r4.x)) - b.xyz, vec3(0.0));\n" \
    "        float w = 1.0 - smoothstep(0.0, max(b.w, 1e-3), length(o));\n" \
    "        if (w <= 0.0) continue;\n" \
    "        float inside = a.w;\n" \
    "        if (c.w > 0.0) { vec3 d = c.xyz - p; float r = length(d); float nearP = 1.0 - smoothstep(0.0, c.w, r);\n" \
    "            float facing = 0.5 + 0.5 * (r > 1e-4 ? dot(n, d) / r : 1.0); inside += (1.0 - inside) * nearP * nearP * facing; }\n" \
    "        vis = min(vis, mix(1.0, inside, w));\n" \
    "    }\n" \
    "    return vis;\n" \
    "}\n" \
    "/* Fill volumes (InteriorVolume.fill): a floor under the hemisphere ambient visibility, e.g. sky light */\n" \
    "/* reaching soil under grass that the baked grid sees as closed. 0 outside every volume. */\n" \
    "float interiorFill(vec3 p) {\n" \
    "    float fill = 0.0;\n" \
    "    int count = int(l_interiorInfo.x);\n" \
    "    for (int i = 0; i < 12; ++i) {\n" \
    "        if (i >= count) break;\n" \
    "        vec4 a = l_interior[i*4], b = l_interior[i*4+1], r4 = l_interior[i*4+3];\n" \
    "        if (r4.z <= 0.0) continue;\n" \
    "        vec3 q = p - a.xyz;\n" \
    "        vec3 o = max(abs(vec3(q.x*r4.x + q.z*r4.y, q.y, -q.x*r4.y + q.z*r4.x)) - b.xyz, vec3(0.0));\n" \
    "        fill = max(fill, r4.z * (1.0 - smoothstep(0.0, max(b.w, 1e-3), length(o))));\n" \
    "    }\n" \
    "    return fill;\n" \
    "}\n" \
    "vec3 dynamicLightAmbient(vec3 wpos,vec3 n,vec3 V,float specK,out float visibility){visibility=interiorSky(wpos,n);if(useStaticLightGrid()){vec3 dd,ds;float v;gridLight(wpos,n,V,0.5,dd,ds,v);visibility=max(visibility*v,interiorFill(wpos));return dd+ds*specK;}visibility=max(visibility,interiorFill(wpos));return dynamicLight(wpos,n,V,specK);}\n" \
    "/* PBR materials: diffuse and specular apart, so metals reflect light (F0 tints dd/ds outside). */\n" \
    "void dynLight(vec3 wpos, vec3 n, vec3 V, float rough, out vec3 dd, out vec3 ds, out float ambientVisibility, float indirectOcclusion) {\n" \
    "    ambientVisibility=1.0; if (useStaticLightGrid()) { gridLight(wpos,n,V,rough,dd,ds,ambientVisibility,indirectOcclusion); ambientVisibility=max(ambientVisibility*interiorSky(wpos,n),interiorFill(wpos)); return; }\n" \
    "    ambientVisibility=max(interiorSky(wpos,n),interiorFill(wpos));\n" \
    "    dd = vec3(0.0); ds = vec3(0.0);\n" \
    "    float gloss = 1.0 - rough;\n" \
    "    if (l_map.w > 0.5) {\n" \
    "        vec2 uv = (wpos.xz - l_map.xy) * l_map.z;\n" \
    "        vec2 e = min(uv, 1.0 - uv);\n" \
    "        float fade = clamp(min(e.x, e.y) * 7.0, 0.0, 1.0);\n" \
    "        vec2 uvf = uv; if (l_info.z > 0.5) uvf.y = 1.0 - uvf.y;\n" \
    "        vec3 m = texture(" TEX ", uvf).rgb * (l_info.y * fade);\n" \
    "        dd = m * (0.4 + 0.3 * max(n.y, 0.0));\n" \
    "        if (l_env.x > 0.5 && gloss > 0.35) { /* glossy: the lit ground along the reflected ray */\n" \
    "            vec3 R = reflect(-V, n);\n" \
    "            vec2 ruv = (wpos.xz + R.xz * (1.0 + 2.0 * max(R.y, 0.0)) - l_map.xy) * l_map.z;\n" \
    "            if (l_info.z > 0.5) ruv.y = 1.0 - ruv.y;\n" \
    "            ds += texture(" TEX ", ruv).rgb * (l_info.y * fade * (gloss - 0.35) * 1.6);\n" \
    "        }\n" \
    "    }\n" \
    "    float shin = mix(8.0, 256.0, gloss * gloss);\n" \
    "    int cnt = int(l_info.x);\n" \
    "    for (int i = 0; i < 8; ++i) {\n" \
    "        if (i >= cnt) break;\n" \
    "        vec3 d = l_pos[i].xyz - wpos;\n" \
    "        float d2 = dot(d, d);\n" \
    "        float a = clamp(1.0 - d2 / (l_pos[i].w * l_pos[i].w), 0.0, 1.0);\n" \
    "        a *= a;\n" \
    "        vec3 L = d * inversesqrt(max(d2, 1e-6));\n" \
    "        if (l_spot[i].w > -1.5) { float sp = smoothstep(l_spot[i].w, l_col[i].w, dot(-L, l_spot[i].xyz)); a *= sp * sp; }\n" \
    "        if (a > 0.0) a *= AIVERSE_LIGHT_SHADOW(wpos, L, sqrt(d2));   /* optional occlusion (RT hits); 1.0 in raster */\n" \
    "        float ndl = max(dot(n, L), 0.0);\n" \
    "        dd += l_col[i].rgb * (a * (ndl - 0.5) * 0.6);\n" \
    "        ds += l_col[i].rgb * (a * (ndl * pow(max(dot(n, normalize(L + V)), 0.0), shin) * (shin + 8.0) * 0.04));\n" \
    "    }\n" \
    "    dd = max(dd, vec3(0.0));\n" \
    "}\n" \
    "/* Dominant (key) light at a point for shading models that need a light DIRECTION, not only the */\n" \
    "/* summed irradiance (VIVID skin wrap / hair strand lobes): radiance-weighted mean direction of the */\n" \
    "/* grid or classic point lights, shadowed like gridLight; lights behind the surface count too (back */\n" \
    "/* light for transmission). Returns the summed radiance without the cosine; keyL = unit direction. */\n" \
    "vec3 keyLight(vec3 wpos, vec3 n, out vec3 keyL) {\n" \
    "    vec3 sum = vec3(0.0), dir = vec3(0.0); keyL = n;\n" \
    "    if (useStaticLightGrid()) {\n" \
    "        vec3 cell = floor((wpos - l_gridOrigin.xyz) * l_gridOrigin.w);\n" \
    "        if (cell.x < 0.0 || cell.y < 0.0 || cell.z < 0.0 || cell.x >= l_gridSize.x || cell.y >= l_gridSize.y || cell.z >= l_gridSize.z) return sum;\n" \
    "        vec4 header = gridFetch(int(cell.x + l_gridSize.x * (cell.y + l_gridSize.y * cell.z)));\n" \
    "        for (int i = 0; i < int(header.y); ++i) {\n" \
    "            vec4 source = gridFetch(int(header.x) + i * 2);\n" \
    "            vec3 delta = source.xyz - wpos;\n" \
    "            float d2 = dot(delta, delta);\n" \
    "            if (d2 >= source.w * source.w) continue;\n" \
    "            vec3 L = delta * inversesqrt(max(d2, 1e-6));\n" \
    "            float a = 1.0 - d2 / (source.w * source.w);\n" \
    "            vec4 energy = gridFetch(int(header.x) + i * 2 + 1);\n" \
    "            float emission = 1.0;\n" \
    "            if(energy.w>0.0){ vec4 meta = gridFetch(int(energy.w)); if(meta.z>0.5) emission=max(dot(gridFetch(int(meta.w)).xyz,-L),0.0); }\n" \
    "            if(emission<=0.0)continue;\n" \
    "            float ndl = dot(n, L);\n" \
    "            float visibility = gridVisibility(int(energy.w), -delta, ndl < 0.0 ? -n : n, max(abs(ndl), 0.05), 4);\n" \
    "            vec3 radiance = energy.rgb * l_giPoint.rgb * (a * a / (1.0 + d2)) * visibility * emission;\n" \
    "            sum += radiance; dir += L * dot(radiance, vec3(0.2126, 0.7152, 0.0722));\n" \
    "        }\n" \
    "    } else {\n" \
    "        for (int i = 0; i < 8; ++i) {\n" \
    "            if (i >= int(l_info.x)) break;\n" \
    "            vec3 d = l_pos[i].xyz - wpos;\n" \
    "            float d2 = dot(d, d);\n" \
    "            float a = clamp(1.0 - d2 / (l_pos[i].w * l_pos[i].w), 0.0, 1.0); a *= a;\n" \
    "            vec3 L = d * inversesqrt(max(d2, 1e-6));\n" \
    "            if (l_spot[i].w > -1.5) { float sp = smoothstep(l_spot[i].w, l_col[i].w, dot(-L, l_spot[i].xyz)); a *= sp * sp; }\n" \
    "            sum += l_col[i].rgb * a; dir += L * dot(l_col[i].rgb * a, vec3(0.2126, 0.7152, 0.0722));\n" \
    "        }\n" \
    "    }\n" \
    "    if (dot(dir, dir) > 1e-12) keyL = normalize(dir);\n" \
    "    return sum;\n" \
    "}\n" \
    "/* TOON shading model (hook 15): the sun picks a hard band from N.L (toonBand). Point / spot lights are summed */\n" \
    "/* first (N.L * attenuation^falloff per light, the light map's pools) and the total goes through one stepped ramp */\n" \
    "/* (toonRamp: quarter steps, nothing under shT), so overlapping lamps and near / far lamps share the same visible */\n" \
    "/* steps. Static light grids are not ramped per light: their dominant key light stands for all of them. */\n" \
    "vec3 toonBand(float t, float midT, float shT, vec3 midC, vec3 shC) { return t <= shT ? shC : (t <= midT ? midC : vec3(1.0)); }\n" \
    "float toonRamp(float t, float shT) { return t <= shT ? 0.0 : min(ceil(t * 4.0) * 0.25, 1.5); }\n" \
    "/* the light map has no direction: tops get it all, sides 3/4, undersides (ceilings at the lamps) nothing */\n" \
    "float toonMapFacing(vec3 n) { return n.y >= 0.0 ? 0.75 + 0.25 * n.y : 0.75 * (1.0 + n.y); }\n" \
    "/* Toon lamps (hook 26, LightSystem::setToonLamps): the nearest lamps in l_interior, shaded per pixel by direction and */\n" \
    "/* distance. [0] = centre.xyz, radius of the packed set (beyond it the light map estimate takes over); [i] = position.xyz, */\n" \
    "/* w = 24-bit integer: colour * intensity / 4 (3 x 6 bits), radius / 0.5 m (5 bits), wide spot shining down (1 bit). */\n" \
    "/* The strongest lamp decides the step (a room full of lamps keeps its shape), shade = shadow of the key light. */\n" \
    "/* Hook 29: l_lampShape = per lamp the half sizes of its panel (distance is taken from the nearest point of it) and the room */\n" \
    "/* its light stays in; [0] = the ramp: steps, softness, weight of the surface angle, brightness of the low steps. */\n" \
    "/* Hook 34: steps = 0 is the Unity cel rule (white over midT, midC over shT, else black, per N.L * distance falloff). A lamp */\n" \
    "/* with a shadow tile (l_lampShape[i].z = tile + 1, w = strength) is seen through its own downward map, 2 x 2 tiles in the sun */\n" \
    "/* shadow texture; [1] = tangent of the half angle, near, far, light left in the shadow. The strongest lamp of a pixel decides: */\n" \
    "/* a pixel is in the shadow or it is not. With steps = 0, [0].w is the brightness of full light. */\n" \
    "float lampSeen(vec4 lamp, vec3 from) {\n" \
    "    vec4 view = l_lampShape[1]; float h = -from.y; if (lamp.z < 0.5 || h <= view.y * 1.05) return 1.0;\n" \
    "    vec2 uv = vec2(-from.x, from.z) / (h * view.x); if (max(abs(uv.x), abs(uv.y)) > 0.985) return 1.0;\n" \
    "    float tile = lamp.z - 1.0, row = floor(tile * 0.5); uv = uv * 0.5 + 0.5;\n" \
    "    uv = vec2((tile - row * 2.0 + uv.x) * 0.5, 1.0 - (row + 1.0 - uv.y) * 0.5);\n" \
    "    h *= 0.992; return mix(1.0, step(0.5, AIVERSE_LAMP_SHADOW(uv, view.z * (h - view.y) / ((view.z - view.y) * h))), step(0.05, lamp.w));\n" \
    "}\n" \
    "vec3 toonLamps(vec3 wpos, vec3 n, float midT, float shT, vec3 midC, float shade, vec3 mapLight) {\n" \
    "    vec3 c = vec3(0.0); float strongest = 0.0, total = 0.0, seen = 0.0, weight = 0.0, bright = 1.0; vec3 lit = vec3(0.0); bool cel = l_lampShape[0].x < 0.5;\n" \
    "    int cnt = int(l_interiorInfo.w);\n" \
    "    for (int i = 1; i < 48; ++i) {\n" \
    "        if (i >= cnt) break;\n" \
    "        vec4 walls = l_lampShape[i * 2 + 1]; if (any(lessThan(wpos.xz, walls.xy)) || any(greaterThan(wpos.xz, walls.zw))) continue;\n" \
    "        vec4 lamp = l_interior[i]; vec3 d = lamp.xyz - wpos; vec2 panel = l_lampShape[i * 2].xy; float own = 1.0;\n" \
    "        if (l_lampShape[i * 2].z < 0.0) { own = panel.x; panel = vec2(0.0); } /* hook 50 */\n" \
    "        d.xz += clamp(-d.xz, -panel, panel); float d2 = dot(d, d), ndl = dot(n, d);\n" \
    "        if (ndl <= 0.0 || d2 >= 256.0) continue;\n" \
    "        { float only = -l_lampShape[i * 2].z; if (only > 0.0 && n.y < 0.5 && dot(d.xz, d.xz) > only * only) continue; } /* hook 42 */\n" \
    "        float down = floor(lamp.w / 8388608.0), rest = lamp.w - down * 8388608.0;\n" \
    "        float r = floor(rest / 262144.0) * 0.5; rest = mod(rest, 262144.0);\n" \
    "        float a = 1.0 - d2 / (r * r); if (a <= 0.0) continue;\n" \
    "        float inv = inversesqrt(max(d2, 1e-6));\n" \
    "        a = (cel ? sqrt(a) : a * a) * mix(smoothstep(0.0, 0.12, ndl * inv), ndl * inv, l_lampShape[0].z); if (down > 0.5) a *= cel ? smoothstep(0.34, 0.44, d.y * inv) : smoothstep(0.2, 0.45, d.y * inv);\n" \
    "        vec3 e = vec3(floor(rest / 4096.0), floor(mod(rest, 4096.0) / 64.0), mod(rest, 64.0)) * (4.0 / 63.0) * a;\n" \
    "        float m = max(max(e.r, e.g), e.b); c += e; strongest = max(strongest, m); total += m;\n" \
    "        if (m * own > weight) { weight = m * own; seen = float(i); lit = lamp.xyz; bright = own; }\n" \
    "    }\n" \
    "    float t = cel ? strongest : (strongest * 0.9 + total * 0.1) * 0.8;\n" \
    "    float dark = 1.0;\n" \
    "    if (weight > shT) { vec3 from = wpos - lit; dark = mix(l_lampShape[1].w, 1.0, lampSeen(l_lampShape[int(seen) * 2], from + n * (0.03 + 0.012 * length(from)))); }\n" \
    "    dark *= bright;\n" \
    "    float away = smoothstep(max(l_interior[0].w - 14.0, 0.0), max(l_interior[0].w - 8.0, 1.0), distance(wpos, l_interior[0].xyz));\n" \
    "    float farLight = max(max(mapLight.r, mapLight.g), mapLight.b);\n" \
    "    if (away > 0.0) { t = mix(t, min(farLight * 0.35, 0.75), away); c = mix(c, mapLight, away); }\n" \
    "    t *= shade;\n" \
    "    if (t <= shT) return vec3(0.0);\n" \
    "    if (cel) return c / max(max(max(c.r, c.g), c.b), 1e-5) * mix(midC, vec3(1.0), smoothstep(midT, midT + l_lampShape[0].y, t)) * (smoothstep(shT, shT + l_lampShape[0].y, t) * dark * l_lampShape[0].w);\n" \
    "    /* steps with slightly soft edges; the hue comes from the sum */\n" \
    "    float steps = l_lampShape[0].x, x = min(t, 1.0) * steps, k = ceil(x);\n" \
    "    float level = (k - 1.0 + smoothstep(0.0, l_lampShape[0].y, x - (k - 1.0))) / steps;\n" \
    "    float hue = max(max(c.r, c.g), c.b);\n" \
    "    return hue > 1e-5 ? c / hue * (level * mix(l_lampShape[0].w, 1.3, level) * dark) : vec3(0.0);\n" \
    "}\n" \
    "vec3 toonLights(vec3 wpos, vec3 n, float midT, float shT, float falloff, vec3 midC, float shade) {\n" \
    "    if (useStaticLightGrid()) { vec3 Lk; vec3 Ck = keyLight(wpos, n, Lk); return Ck * toonBand(max(dot(n, Lk), 0.0), midT, shT, midC, vec3(0.0)); }\n" \
    "    vec3 c = vec3(0.0);\n" \
    "    int cnt = l_map.w > 0.5 ? 0 : int(l_info.x);   /* the light map below holds every light, per-pixel ones too */\n" \
    "    for (int i = 0; i < 8; ++i) {\n" \
    "        if (i >= cnt) break;\n" \
    "        vec3 d = l_pos[i].xyz - wpos;\n" \
    "        float d2 = dot(d, d);\n" \
    "        float a = clamp(1.0 - d2 / (l_pos[i].w * l_pos[i].w), 0.0, 1.0);\n" \
    "        vec3 L = d * inversesqrt(max(d2, 1e-6));\n" \
    "        if (l_spot[i].w > -1.5) { float sp = smoothstep(l_spot[i].w, l_col[i].w, dot(-L, l_spot[i].xyz)); a *= sp * sp; }\n" \
    "        if (a <= 0.0) continue;\n" \
    "        c += l_col[i].rgb * (max(dot(n, L), 0.0) * pow(a, falloff));\n" \
    "    }\n" \
    "    if (l_map.w > 0.5) { /* the light map holds every light (the per-pixel loop is skipped while it is on) */\n" \
    "        vec2 uv = (wpos.xz - l_map.xy) * l_map.z; vec2 e = min(uv, 1.0 - uv);\n" \
    "        float fade = clamp(min(e.x, e.y) * 7.0, 0.0, 1.0);\n" \
    "        if (l_info.z > 0.5) uv.y = 1.0 - uv.y;\n" \
    "        vec3 m = texture(" TEX ", uv).rgb * (l_info.y * fade);\n" \
    "        c += m * toonMapFacing(n);\n" \
    "    }\n" \
    "    if (l_interiorInfo.w > 1.5) return toonLamps(wpos, n, midT, shT, midC, shade, c);\n" \
    "    float lum = max(max(c.r, c.g), c.b);\n" \
    "    return lum > 1e-4 ? (c / lum) * toonRamp(lum, shT) : vec3(0.0);\n" \
    "}\n"

#define AIVERSE_GLSL_LIGHTS AIVERSE_GLSL_LIGHTS_AT("U2", "tex1")

// MSL: the block and the texture are function arguments (buffer / texture indices are chosen in
// each fragment function's signature).
// Optional point/spot light occlusion for ray-traced hits (RtReflectionShadersMetal.h): a consumer defines
// AIVERSE_LIGHT_SHADOW_PARAMS (extra dynLight parameters, starting with a comma) and AIVERSE_LIGHT_SHADOW(p, l, d)
// (an expression over those parameters) before the text; raster shaders get 1.0 and no extra parameters.
#define AIVERSE_MSL_LIGHTS AIVERSE_MSL_SOURCE( \
    "#ifndef AIVERSE_LIGHT_SHADOW\n#define AIVERSE_LIGHT_SHADOW(p, l, d) 1.0\n#define AIVERSE_LIGHT_SHADOW_PARAMS\n#endif\n" \
    "struct LightU { float4 map; float4 info; float4 cloud; float4 sky; float4 env; float4 pos[8]; float4 col[8]; float4 gridOrigin; float4 gridSize; float4 giPoint; float4 giSun; float4 giSky; float4 spot[8]; float4 interiorInfo; float4 interior[48]; float4 lampShape[96]; };\n" \
    "static float4 gridFetch(texture2d<float> lm, int i, int width) { return lm.read(uint2(i % width, i / width)); }\n" \
    "// Baked cube shadows (StaticPointShadows.h): per texel the hit distance and the hit plane normal.\n" \
    "static int gridCubeFace(float3 v, thread float2& uv) {\n" \
    "    float3 a = abs(v); int face;\n" \
    "    if (a.x >= a.y && a.x >= a.z) {face=v.x>0.0?0:1;uv=float2(v.x>0.0?-v.z:v.z,v.y)/a.x;}\n" \
    "    else if (a.y >= a.z) {face=v.y>0.0?2:3;uv=float2(v.x,v.y>0.0?-v.z:v.z)/a.y;}\n" \
    "    else {face=v.z>0.0?4:5;uv=float2(v.z>0.0?v.x:-v.x,v.y)/a.z;}\n" \
    "    return face;\n" \
    "}\n" \
    "// Unnormalised direction through face coordinates c (StaticShadowGeometry::cubeDirection).\n" \
    "static float3 gridCubeRay(int face, float2 c) {\n" \
    "    if(face==0)return float3(1,c.y,-c.x);\n" \
    "    if(face==1)return float3(-1,c.y,c.x);\n" \
    "    if(face==2)return float3(c.x,1,-c.y);\n" \
    "    if(face==3)return float3(c.x,-1,c.y);\n" \
    "    if(face==4)return float3(c.x,c.y,1);\n" \
    "    return float3(-c.x,c.y,-1);\n" \
    "}\n" \
    "// A filter texel past a face edge continues on the neighbouring face (no clamped, smeared seams).\n" \
    "static void gridCubeWrap(int resolution, thread int& face, thread int2& pixel) {\n" \
    "    if (pixel.x>=0 && pixel.y>=0 && pixel.x<resolution && pixel.y<resolution) return;\n" \
    "    float2 uv; face = gridCubeFace(gridCubeRay(face,(float2(pixel)+0.5)*2.0/float(resolution)-1.0), uv);\n" \
    "    pixel = clamp(int2(floor((uv*0.5+0.5)*float(resolution))), int2(0), int2(resolution-1));\n" \
    "}\n" \
    "// One cube texel compared with the receiver. The stored hit plane is extended to the receiver's ray\n" \
    "// only when it is parallel to the receiver (the same surface or a parallel occluder): extending a\n" \
    "// plane across a convex edge (a box top seen from its side face) cast the sawtooth self-shadow.\n" \
    "static float gridShadowCompare(texture2d<float> lm, int width, int offset, int resolution, int face, int2 pixel, float3 v, float3 n, float distance, float bias) {\n" \
    "    gridCubeWrap(resolution, face, pixel);\n" \
    "    float4 sampleDepth = gridFetch(lm,offset+1+face*resolution*resolution+pixel.y*resolution+pixel.x,width);\n" \
    "    float depth = sampleDepth.x;\n" \
    "    float3 ray = normalize(gridCubeRay(face,(float2(pixel)+0.5)*2.0/float(resolution)-1.0));\n" \
    "    float receiverPlane = dot(sampleDepth.yzw,v);\n" \
    "    float samplePlane = dot(sampleDepth.yzw,ray);\n" \
    "    if(abs(dot(sampleDepth.yzw,n))>0.8 && abs(receiverPlane)>0.01 && receiverPlane*samplePlane>0.0)\n" \
    "        depth *= clamp(samplePlane/receiverPlane,0.5,2.0);\n" \
    "    return distance-bias <= depth ? 1.0 : 0.0;\n" \
    "}\n" \
    "// Cubic B-spline (support |x| < 2): smooth shadow filter weights.\n" \
    "static float gridBspline(float x) { x = abs(x); return x < 1.0 ? 2.0/3.0 - x*x + 0.5*x*x*x : (x < 2.0 ? (2.0-x)*(2.0-x)*(2.0-x)/6.0 : 0.0); }\n" \
    "// Visibility of a receiver (direction = receiver - light, n = receiver normal) in a baked cube shadow.\n" \
    "// Normal offset: the lookup point moves off the surface by about one texel footprint (more at grazing\n" \
    "// light), which removes acne and convex-edge self-shadow without a large depth bias. Filter (continued\n" \
    "// across cube seams): taps >= 6 smooth B-spline PCF (6x6 compares); 2..5 tent PCF, 3x3 bilinear taps =\n" \
    "// 4x4 texel compares weighted (1-f,1,1,f) per axis; taps <= 1: plain bilinear PCF (2x2 compares).\n" \
    "static float gridVisibility(texture2d<float> lm, int width, int offset, float3 direction, float3 n, float ndl, int taps) {\n" \
    "    if (offset <= 0) return 1.0;\n" \
    "    float4 meta = gridFetch(lm,offset,width);\n" \
    "    int resolution = int(meta.x);\n" \
    "    float texel = 2.0 * length(direction) / float(resolution);\n" \
    "    float sinL = sqrt(max(1.0-ndl*ndl,0.0));\n" \
    "    float3 p = direction + n * (texel * (0.5 + 1.5*sinL));\n" \
    "    float distance = length(p);\n" \
    "    float3 v = p / max(distance, 1e-6);\n" \
    "    // Negative packed bias: fast filter requested by the scene (StaticPointShadow::fastFilter).\n" \
    "    if (meta.y < 0.0) taps = min(taps, 4);\n" \
    "    float bias = abs(meta.y) + texel * 0.5 * (1.0-ndl);\n" \
    "    float2 uv; int face = gridCubeFace(v, uv);\n" \
    "    float2 t = (uv*0.5+0.5)*float(resolution)-0.5;\n" \
    "    float2 b = floor(t), f = t-b;\n" \
    "    int2 base = int2(b);\n" \
    "    if (taps <= 1) {\n" \
    "        return mix(mix(gridShadowCompare(lm,width,offset,resolution,face,base+int2(0,0),v,n,distance,bias),gridShadowCompare(lm,width,offset,resolution,face,base+int2(1,0),v,n,distance,bias),f.x),\n" \
    "                   mix(gridShadowCompare(lm,width,offset,resolution,face,base+int2(0,1),v,n,distance,bias),gridShadowCompare(lm,width,offset,resolution,face,base+int2(1,1),v,n,distance,bias),f.x),f.y);\n" \
    "    }\n" \
    "    float visible = 0.0;\n" \
    "    if (taps >= 6) {\n" \
    "        // Smooth PCF (GLSL gridVisibility twin): 6x6 compares, separable cubic B-spline weights over 1.5 texels.\n" \
    "        float spread = 1.0, sourceRadius = fract(meta.x);   // area source: PCSS width (GLSL twin)\n" \
    "        if (sourceRadius > 0.0) {\n" \
    "            float blockers = 0.0, count = 0.0;\n" \
    "            for (int j=-1; j<3; ++j) for (int i=-1; i<3; ++i) {\n" \
    "                int bf = face; int2 bp = base+int2(i,j); gridCubeWrap(resolution, bf, bp);\n" \
    "                float d = gridFetch(lm,offset+1+bf*resolution*resolution+bp.y*resolution+bp.x,width).x;\n" \
    "                if (d < distance-bias) { blockers += d; count += 1.0; }\n" \
    "            }\n" \
    "            if (count > 0.0) { float blocker = blockers/count;\n" \
    "                spread = clamp(sourceRadius*(distance-blocker)/max(blocker,1e-3)/max(texel*1.5,1e-6), 1.0, 2.0); }\n" \
    "        }\n" \
    "        float wx[6], wy[6]; float sx = 0.0, sy = 0.0;\n" \
    "        for (int k=0; k<6; ++k) { wx[k] = gridBspline((float(k-2)-f.x)/1.5); wy[k] = gridBspline((float(k-2)-f.y)/1.5); sx += wx[k]; sy += wy[k]; }\n" \
    "        for (int j=0; j<6; ++j) {\n" \
    "            if (wy[j] <= 0.0) continue;\n" \
    "            for (int i=0; i<6; ++i) if (wx[i] > 0.0) {\n" \
    "                if (spread <= 1.0) { visible += wx[i]*wy[j]*gridShadowCompare(lm,width,offset,resolution,face,base+int2(i-2,j-2),v,n,distance,bias); continue; }\n" \
    "                float2 q = t+(float2(float(i-2),float(j-2))-f)*spread; float2 qb = floor(q), qf = q-qb; int2 qi = int2(qb);   // bilinear tap (GLSL twin)\n" \
    "                visible += wx[i]*wy[j]*mix(mix(gridShadowCompare(lm,width,offset,resolution,face,qi,v,n,distance,bias),gridShadowCompare(lm,width,offset,resolution,face,qi+int2(1,0),v,n,distance,bias),qf.x),\n" \
    "                                           mix(gridShadowCompare(lm,width,offset,resolution,face,qi+int2(0,1),v,n,distance,bias),gridShadowCompare(lm,width,offset,resolution,face,qi+int2(1,1),v,n,distance,bias),qf.x),qf.y);\n" \
    "            }\n" \
    "        }\n" \
    "        return visible/max(sx*sy,1e-6);\n" \
    "    }\n" \
    "    for (int j=0; j<4; ++j) {\n" \
    "        float wy = j==0 ? 1.0-f.y : (j==3 ? f.y : 1.0);\n" \
    "        for (int i=0; i<4; ++i) {\n" \
    "            float wx = i==0 ? 1.0-f.x : (i==3 ? f.x : 1.0);\n" \
    "            visible += wx*wy*gridShadowCompare(lm,width,offset,resolution,face,base+int2(i-1,j-1),v,n,distance,bias);\n" \
    "        }\n" \
    "    }\n" \
    "    return visible/9.0;\n" \
    "}\n" \
    "static float probePlaneVisible(float4 plane, float3 q, float distance) {\n" \
    "    float normal2=dot(plane.yzw,plane.yzw),ratio=dot(plane.yzw,q);\n" \
    "    // Coplanar receivers remain visible even far from the stored cube-ray hit.\n" \
    "    // Clamping projected depth to twice radial depth creates false grazing-angle shadows.\n" \
    "    if(ratio>0.0 && ratio*ratio>0.0001*normal2*distance*distance)\n" \
    "        return ratio<=1.0+0.03*sqrt(normal2)?1.0:0.0;\n" \
    "    return distance-0.03<=plane.x?1.0:0.0;\n" \
    "}\n" \
    "static float probeVisibility(texture2d<float> lm, int width, int offset, float3 q, float distance, bool highQuality, bool moments) {\n" \
    "    float3 a=abs(q);float2 uv;int face;\n" \
    "    if(a.x>=a.y && a.x>=a.z){face=q.x>0.0?0:1;uv=float2(q.x>0.0?-q.z:q.z,q.y)/a.x;}\n" \
    "    else if(a.y>=a.z){face=q.y>0.0?2:3;uv=float2(q.x,q.y>0.0?-q.z:q.z)/a.y;}\n" \
    "    else{face=q.z>0.0?4:5;uv=float2(q.z>0.0?q.x:-q.x,q.y)/a.z;}\n" \
    "    float2 texel=(uv*0.5+0.5)*4.0-0.5;\n" \
    "    float2 fraction=fract(texel);float visible=0.0;\n" \
    "    if(moments){\n" \
    "        float2 m=float2(0.0);\n" \
    "        for(int tap=0;tap<4;++tap){\n" \
    "            float2 corner=float2(float(tap%2),float(tap/2));\n" \
    "            int2 pixel=int2(clamp(floor(texel)+corner,float2(0),float2(3)));\n" \
    "            float2 w2=mix(float2(1.0)-fraction,fraction,corner);\n" \
    "            m+=gridFetch(lm,offset+4+face*16+pixel.y*4+pixel.x,width).xy*(w2.x*w2.y);\n" \
    "        }\n" \
    "        if(distance<=m.x)return 1.0;\n" \
    "        float variance=max(m.y-m.x*m.x,1e-4),excess=distance-m.x;\n" \
    "        float chebyshev=variance/(variance+excess*excess);return chebyshev*chebyshev*chebyshev;\n" \
    "    }\n" \
    "    if(!highQuality){\n" \
    "        // Four corners preserve narrow openings that a triangle footprint misses.\n" \
    "        float2 base=floor(texel),inverse=float2(1)-fraction;\n" \
    "        int2 p0=int2(clamp(base,float2(0),float2(3)));\n" \
    "        int2 p1=int2(clamp(base+float2(1,0),float2(0),float2(3)));\n" \
    "        int2 p2=int2(clamp(base+float2(0,1),float2(0),float2(3)));\n" \
    "        int2 p3=int2(clamp(base+float2(1),float2(0),float2(3)));\n" \
    "        return inverse.x*inverse.y*probePlaneVisible(gridFetch(lm,offset+4+face*16+p0.y*4+p0.x,width),q,distance)\n" \
    "             +fraction.x*inverse.y*probePlaneVisible(gridFetch(lm,offset+4+face*16+p1.y*4+p1.x,width),q,distance)\n" \
    "             +inverse.x*fraction.y*probePlaneVisible(gridFetch(lm,offset+4+face*16+p2.y*4+p2.x,width),q,distance)\n" \
    "             +fraction.x*fraction.y*probePlaneVisible(gridFetch(lm,offset+4+face*16+p3.y*4+p3.x,width),q,distance);\n" \
    "    }\n" \
    "    for(int tap=0;tap<4;++tap){\n" \
    "        float2 corner=float2(float(tap%2),float(tap/2));\n" \
    "        int2 pixel=int2(clamp(floor(texel)+corner,float2(0),float2(3)));\n" \
    "        float4 plane=gridFetch(lm,offset+4+face*16+pixel.y*4+pixel.x,width);\n" \
    "        float2 weights=mix(float2(1.0)-fraction,fraction,corner);\n" \
    "        float weight=weights.x*weights.y;\n" \
    "        visible+=probePlaneVisible(plane,q,distance)*weight;\n" \
    "    }\n" \
    "    return visible;\n" \
    "}\n" \
    "static float3 gridIndirect(constant LightU& l, texture2d<float> lm, float3 wpos, float3 n, thread float& ambientVisibility) {\n" \
    "    ambientVisibility=1.0;\n" \
    "    if(l.giPoint.w<0.5)return float3(0.0);\n" \
    "    if(gridFetch(lm,0,int(l.gridSize.w)).z<=0.0)return float3(0.0);\n" \
    "    float3 coordinate=(wpos-l.gridOrigin.xyz)*l.gridOrigin.w-0.5;\n" \
    "    float3 base=floor(coordinate),fraction=coordinate-base;\n" \
    "    float3 result=float3(0.0);float total=0.0,skyVisible=0.0;\n" \
    "    bool mobile=l.giPoint.w<1.5;\n" \
    "    float3 fullResult=float3(0.0);float fullTotal=0.0,fullSky=0.0;\n" \
    "    int first=fraction.x>=fraction.y?(fraction.x>=fraction.z?0:2):(fraction.y>=fraction.z?1:2);\n" \
    "    int last=fraction.x<=fraction.y?(fraction.x<=fraction.z?0:2):(fraction.y<=fraction.z?1:2);\n" \
    "    if(first==last)last=(first+2)%3;\n" \
    "    int middle=3-first-last;\n" \
    "    for(int i=0;i<8;++i){\n" \
    "        if(mobile && i==4 && total>=0.05)break;\n" \
    "        float3 corner=float3(float(i%2),float((i/2)%2),float(i/4));\n" \
    "        float tetraWeight=0.0;\n" \
    "        if(mobile){\n" \
    "            corner=float3(0.0);\n" \
    "            if(i>=1)corner[first]=1.0;\n" \
    "            if(i>=2)corner[middle]=1.0;\n" \
    "            if(i>=3)corner[last]=1.0;\n" \
    "            tetraWeight=i==0?1.0-fraction[first]:i==1?fraction[first]-fraction[middle]:i==2?fraction[middle]-fraction[last]:fraction[last];\n" \
    "        }\n" \
    "        if(mobile && i>=4){\n" \
    "            corner=float3(0.0);corner[last]=1.0;\n" \
    "            if(i==5){corner[last]=0.0;corner[middle]=1.0;}\n" \
    "            if(i==6)corner[first]=1.0;\n" \
    "            if(i==7)corner[middle]=1.0;\n" \
    "            tetraWeight=0.0;\n" \
    "        }\n" \
    "        float3 cell=base+corner;\n" \
    "        if(cell.x<0.0||cell.y<0.0||cell.z<0.0||cell.x>=l.gridSize.x||cell.y>=l.gridSize.y||cell.z>=l.gridSize.z)continue;\n" \
    "        int index=int(cell.x+l.gridSize.x*(cell.y+l.gridSize.y*cell.z));\n" \
    "        float4 cellHeader=gridFetch(lm,index,int(l.gridSize.w));int offset=int(cellHeader.z);if(offset<=0)continue;\n" \
    "        float3 weights=mix(float3(1.0)-fraction,fraction,corner);\n" \
    "        float spatial=weights.x*weights.y*weights.z;float weight=mobile?tetraWeight:spatial;\n" \
    "        if(max(weight,spatial)<=1e-6)continue;\n" \
    "        float3 position=l.gridOrigin.xyz+(cell+0.5)/l.gridOrigin.w;\n" \
    "        float3 delta=wpos-position;float distance=length(delta);\n" \
    "        float visible=1.0;\n" \
    "        if(fmod(floor(cellHeader.w*0.0625),2.0)>=1.0){\n" \
    "            float3 toProbe=distance>1e-5?-delta/distance:n;float facing=0.5*dot(toProbe,n)+0.5;\n" \
    "            float3 biased=delta+n*(0.24/l.gridOrigin.w);float reach=length(biased);\n" \
    "            float v=reach>1e-5?max(probeVisibility(lm,int(l.gridSize.w),offset,biased,reach,!mobile,true),0.05):1.0;\n" \
    "            if(v<0.2)v*=v*v*25.0;\n" \
    "            visible=(facing*facing+0.2)*v;\n" \
    "        }else if(distance>1e-5)visible=probeVisibility(lm,int(l.gridSize.w),offset,delta,distance,!mobile,false);\n" \
    "        weight*=visible;spatial*=visible;\n" \
    "        if(max(weight,spatial)<=0.0)continue;\n" \
    "        float4 normal=float4(1.0,n);\n" \
    "        float3 value=float3(0.0);if(fmod(cellHeader.w,2.0)>=1.0)value=float3(dot(gridFetch(lm,offset,int(l.gridSize.w)),normal),dot(gridFetch(lm,offset+1,int(l.gridSize.w)),normal),dot(gridFetch(lm,offset+2,int(l.gridSize.w)),normal));\n" \
    "        value*= l.giPoint.rgb;\n" \
    "        if(fmod(floor(cellHeader.w*0.5),2.0)>=1.0 && dot(l.giSun.rgb,l.giSun.rgb)>0.0)value+=float3(dot(gridFetch(lm,offset+100,int(l.gridSize.w)),normal),dot(gridFetch(lm,offset+101,int(l.gridSize.w)),normal),dot(gridFetch(lm,offset+102,int(l.gridSize.w)),normal))*l.giSun.rgb;\n" \
    "        if(fmod(floor(cellHeader.w*0.25),2.0)>=1.0 && dot(l.giSky.rgb,l.giSky.rgb)>0.0)value+=float3(dot(gridFetch(lm,offset+103,int(l.gridSize.w)),normal),dot(gridFetch(lm,offset+104,int(l.gridSize.w)),normal),dot(gridFetch(lm,offset+105,int(l.gridSize.w)),normal))*l.giSky.rgb;\n" \
    "        float sky=fmod(floor(cellHeader.w*0.125),2.0)>=1.0?clamp(dot(gridFetch(lm,offset+106,int(l.gridSize.w)),normal)/max(0.1,0.5+0.5*n.y),0.0,1.0):0.0;\n" \
    "        float3 light=max(value,float3(0.0));\n" \
    "        skyVisible+=sky*weight;result+=light*weight;total+=weight;\n" \
    "        if(mobile){fullResult+=light*spatial;fullSky+=sky*spatial;fullTotal+=spatial;}\n" \
    "    }\n" \
    "    float3 radiance=total>1e-5?result/total:float3(0.0);\n" \
    "    float ambient=total>1e-5?skyVisible/total:0.0;\n" \
    "    if(mobile && total<0.05){\n" \
    "        float trust=smoothstep(0.005,0.05,total);\n" \
    "        radiance=mix(fullTotal>1e-5?fullResult/fullTotal:float3(0.0),radiance,trust);\n" \
    "        ambient=mix(fullTotal>1e-5?fullSky/fullTotal:0.0,ambient,trust);\n" \
    "    }\n" \
    "    float3 location=(wpos-l.gridOrigin.xyz)*l.gridOrigin.w;\n" \
    "    if(fmod(floor(gridFetch(lm,0,int(l.gridSize.w)).w*0.125),2.0)>=1.0 && all(location>=float3(0.0)) && all(location<l.gridSize.xyz))ambientVisibility=ambient;\n" \
    "    return radiance;\n" \
    "}\n" \
    "static void gridLight(constant LightU& l, texture2d<float> lm, float3 wpos, float3 n, float3 V, float rough, thread float3& dd, thread float3& ds, thread float& ambientVisibility, float indirectOcclusion) {\n" \
    "    dd = gridIndirect(l,lm,wpos,n,ambientVisibility)*indirectOcclusion; ds = float3(0.0);\n" \
    "    float3 cell = floor((wpos - l.gridOrigin.xyz) * l.gridOrigin.w);\n" \
    "    if (cell.x < 0.0 || cell.y < 0.0 || cell.z < 0.0 || cell.x >= l.gridSize.x || cell.y >= l.gridSize.y || cell.z >= l.gridSize.z) return;\n" \
    "    int index = int(cell.x + l.gridSize.x * (cell.y + l.gridSize.y * cell.z));\n" \
    "    float4 header = gridFetch(lm,index,int(l.gridSize.w));\n" \
    "    float gloss = 1.0 - rough;\n" \
    "    float shin = mix(8.0, 256.0, gloss * gloss);\n" \
    "    for (int i = 0; i < int(header.y); ++i) {\n" \
    "        float4 source = gridFetch(lm,int(header.x)+i*2,int(l.gridSize.w));\n" \
    "        float3 delta = source.xyz - wpos;\n" \
    "        float d2 = dot(delta, delta);\n" \
    "        if (d2 >= source.w * source.w) continue;\n" \
    "        float3 L = delta * rsqrt(max(d2, 1e-6));\n" \
    "        float ndl = max(dot(n, L), 0.0);\n" \
    "        if (ndl <= 0.0) continue;\n" \
    "        float a = 1.0 - d2 / (source.w * source.w);\n" \
    "        float4 energy = gridFetch(lm,int(header.x)+i*2+1,int(l.gridSize.w));\n" \
    "        float emission = 1.0, diffuseOnly = 0.0;\n" \
    "        if(energy.w>0.0){\n" \
    "            float4 meta = gridFetch(lm,int(energy.w),int(l.gridSize.w));\n" \
    "            if(meta.z>0.5){diffuseOnly=1.0;emission=max(dot(gridFetch(lm,int(meta.w),int(l.gridSize.w)).xyz,-L),0.0);}\n" \
    "        }\n" \
    "        if(emission<=0.0)continue;\n" \
    "        float visibility = gridVisibility(lm,int(l.gridSize.w),int(energy.w),-delta,n,ndl,6);\n" \
    "        if (visibility <= 0.0) continue;\n" \
    "        float3 radiance = energy.rgb * l.giPoint.rgb * (a * a / (1.0 + d2)) * visibility * emission;\n" \
    "        float3 H = L + V; H *= rsqrt(max(dot(H,H),1e-6));\n" \
    "        dd += radiance * ndl;\n" \
    "        ds += radiance * (ndl * pow(max(dot(n,H),0.0),shin) * (shin+8.0)*0.04) * (1.0-diffuseOnly);\n" \
    "    }\n" \
    "}\n" \
    "static bool lightsBound(constant LightU& l) { return abs(l.info.y - 4.0) < 0.01; }\n" \
    "static float3 unlitTint(constant LightU& l) { return lightsBound(l) ? l.env.yzw : float3(1.0); }\n" \
    "static void gridLight(constant LightU& l, texture2d<float> lm, float3 wpos, float3 n, float3 V, float rough, thread float3& dd, thread float3& ds, thread float& ambientVisibility){gridLight(l,lm,wpos,n,V,rough,dd,ds,ambientVisibility,1.0);}\n" \
    "static void gridLight(constant LightU& l,texture2d<float> lm,float3 wpos,float3 n,float3 V,float rough,thread float3& dd,thread float3& ds){float visibility;gridLight(l,lm,wpos,n,V,rough,dd,ds,visibility);}\n" \
    "static float3 mapLight(constant LightU& l, texture2d<float> lm, sampler ls, float3 wpos) {\n" \
    "    if (!lightsBound(l) || l.map.w < 0.5) return float3(0.0);\n" \
    "    float2 uv = (wpos.xz - l.map.xy) * l.map.z;\n" \
    "    float2 e = min(uv, 1.0 - uv);\n" \
    "    float fade = clamp(min(e.x, e.y) * 7.0, 0.0, 1.0);\n" \
    "    if (l.info.z > 0.5) uv.y = 1.0 - uv.y;\n" \
    "    return lm.sample(ls, uv).rgb * (l.info.y * fade);\n" \
    "}\n" \
    "static float cloudShade(constant LightU& l, float3 p) {\n" \
    "    if (l.sky.x <= 0.0) return 1.0;\n" \
    "    float2 q = p.xz * l.cloud.z + l.cloud.xy;\n" \
    "    float v = sin(q.x) * sin(q.y * 1.31) + 0.6 * sin(q.x * 2.13 + q.y * 1.71 + 1.7) * sin(q.y * 2.37 - q.x * 0.93);\n" \
    "    v = v * 0.4 + 0.5;\n" \
    "    return 1.0 - smoothstep(1.0 - l.cloud.w, 1.25 - l.cloud.w, v) * l.sky.x;\n" \
    "}\n" \
    "static float3 dynamicLight(constant LightU& l, texture2d<float> lm, sampler ls, float3 wpos, float3 n, float3 V, float specK) {\n" \
    "    if (l.gridSize.x > 0.0) { float3 dd, ds; gridLight(l,lm,wpos,n,V,0.5,dd,ds); return dd + ds * specK; }\n" \
    "    float3 c = float3(0.0);\n" \
    "    if (l.map.w > 0.5) {\n" \
    "        float2 uv = (wpos.xz - l.map.xy) * l.map.z;\n" \
    "        float2 e = min(uv, 1.0 - uv);\n" \
    "        float fade = clamp(min(e.x, e.y) * 7.0, 0.0, 1.0);\n" \
    "        if (l.info.z > 0.5) uv.y = 1.0 - uv.y;\n" \
    "        float3 m = lm.sample(ls, uv).rgb * (l.info.y * fade);\n" \
    "        c = m * (0.4 + 0.3 * max(n.y, 0.0));\n" \
    "        if (specK > 0.6) {\n" \
    "            float r = sin(wpos.x * 3.1 + l.cloud.x * 9.0) * sin(wpos.z * 2.7 - l.cloud.y * 7.0) + 0.6 * sin((wpos.x + wpos.z) * 4.7 - l.cloud.x * 13.0);\n" \
    "            c += m * (specK * (0.25 + 0.35 * r * r));\n" \
    "        }\n" \
    "    }\n" \
    "    int cnt = int(l.info.x);\n" \
    "    for (int i = 0; i < 8; ++i) {\n" \
    "        if (i >= cnt) break;\n" \
    "        float3 d = l.pos[i].xyz - wpos;\n" \
    "        float d2 = dot(d, d);\n" \
    "        float a = clamp(1.0 - d2 / (l.pos[i].w * l.pos[i].w), 0.0, 1.0);\n" \
    "        a *= a;\n" \
    "        float3 L = d * rsqrt(max(d2, 1e-6));\n" \
    "        if (l.spot[i].w > -1.5) { float sp = smoothstep(l.spot[i].w, l.col[i].w, dot(-L, l.spot[i].xyz)); a *= sp * sp; }\n" \
    "        float ndl = (max(dot(n, L), 0.0) - 0.5) * 0.6;   /* detail around the map light */\n" \
    "        float sp = pow(max(dot(n, normalize(L + V)), 0.0), 40.0) * specK;\n" \
    "        c += l.col[i].rgb * (a * (ndl + sp));\n" \
    "    }\n" \
    "    return max(c, float3(0.0));\n" \
    "}\n" \
    "/* Interior volumes (InteriorVolumes.h): share of the hemisphere ambient a point inside a room sees; */\n" \
    "/* the doorway lets the outside ambient in again on surfaces facing it. 1 outside every volume. */\n" \
    "static float interiorSky(constant LightU& l, float3 p, float3 n) {\n" \
    "    float vis = 1.0;\n" \
    "    int count = int(l.interiorInfo.x);\n" \
    "    for (int i = 0; i < 12; ++i) {\n" \
    "        if (i >= count) break;\n" \
    "        float4 a = l.interior[i*4], b = l.interior[i*4+1], c = l.interior[i*4+2], r4 = l.interior[i*4+3];\n" \
    "        float3 q = p - a.xyz;\n" \
    "        float3 o = max(abs(float3(q.x*r4.x + q.z*r4.y, q.y, -q.x*r4.y + q.z*r4.x)) - b.xyz, float3(0.0));\n" \
    "        float w = 1.0 - smoothstep(0.0, max(b.w, 1e-3), length(o));\n" \
    "        if (w <= 0.0) continue;\n" \
    "        float inside = a.w;\n" \
    "        if (c.w > 0.0) { float3 d = c.xyz - p; float r = length(d); float nearP = 1.0 - smoothstep(0.0, c.w, r);\n" \
    "            float facing = 0.5 + 0.5 * (r > 1e-4 ? dot(n, d) / r : 1.0); inside += (1.0 - inside) * nearP * nearP * facing; }\n" \
    "        vis = min(vis, mix(1.0, inside, w));\n" \
    "    }\n" \
    "    return vis;\n" \
    "}\n" \
    "static float interiorFill(constant LightU& l, float3 p) {\n" \
    "    float fill = 0.0;\n" \
    "    int count = int(l.interiorInfo.x);\n" \
    "    for (int i = 0; i < 12; ++i) {\n" \
    "        if (i >= count) break;\n" \
    "        float4 a = l.interior[i*4], b = l.interior[i*4+1], r4 = l.interior[i*4+3];\n" \
    "        if (r4.z <= 0.0) continue;\n" \
    "        float3 q = p - a.xyz;\n" \
    "        float3 o = max(abs(float3(q.x*r4.x + q.z*r4.y, q.y, -q.x*r4.y + q.z*r4.x)) - b.xyz, float3(0.0));\n" \
    "        fill = max(fill, r4.z * (1.0 - smoothstep(0.0, max(b.w, 1e-3), length(o))));\n" \
    "    }\n" \
    "    return fill;\n" \
    "}\n" \
    "static float3 dynamicLightAmbient(constant LightU& l,texture2d<float> lm,sampler ls,float3 wpos,float3 n,float3 V,float specK,thread float& visibility){visibility=interiorSky(l,wpos,n);if(l.gridSize.x>0.0){float3 dd,ds;float v;gridLight(l,lm,wpos,n,V,0.5,dd,ds,v);visibility=max(visibility*v,interiorFill(l,wpos));return dd+ds*specK;}visibility=max(visibility,interiorFill(l,wpos));return dynamicLight(l,lm,ls,wpos,n,V,specK);}\n" \
    "static void dynLight(constant LightU& l, texture2d<float> lm, sampler ls, float3 wpos, float3 n, float3 V, float rough, thread float3& dd, thread float3& ds, thread float& ambientVisibility, float indirectOcclusion AIVERSE_LIGHT_SHADOW_PARAMS) {\n" \
    "    ambientVisibility=1.0; if (l.gridSize.x > 0.0) { gridLight(l,lm,wpos,n,V,rough,dd,ds,ambientVisibility,indirectOcclusion); ambientVisibility=max(ambientVisibility*interiorSky(l,wpos,n),interiorFill(l,wpos)); return; }\n" \
    "    ambientVisibility=max(interiorSky(l,wpos,n),interiorFill(l,wpos));\n" \
    "    dd = float3(0.0); ds = float3(0.0);\n" \
    "    float gloss = 1.0 - rough;\n" \
    "    if (l.map.w > 0.5) {\n" \
    "        float2 uv = (wpos.xz - l.map.xy) * l.map.z;\n" \
    "        float2 e = min(uv, 1.0 - uv);\n" \
    "        float fade = clamp(min(e.x, e.y) * 7.0, 0.0, 1.0);\n" \
    "        float2 uvf = uv; if (l.info.z > 0.5) uvf.y = 1.0 - uvf.y;\n" \
    "        float3 m = lm.sample(ls, uvf).rgb * (l.info.y * fade);\n" \
    "        dd = m * (0.4 + 0.3 * max(n.y, 0.0));\n" \
    "        if (l.env.x > 0.5 && gloss > 0.35) {\n" \
    "            float3 R = reflect(-V, n);\n" \
    "            float2 ruv = (wpos.xz + R.xz * (1.0 + 2.0 * max(R.y, 0.0)) - l.map.xy) * l.map.z;\n" \
    "            if (l.info.z > 0.5) ruv.y = 1.0 - ruv.y;\n" \
    "            ds += lm.sample(ls, ruv).rgb * (l.info.y * fade * (gloss - 0.35) * 1.6);\n" \
    "        }\n" \
    "    }\n" \
    "    float shin = mix(8.0, 256.0, gloss * gloss);\n" \
    "    int cnt = int(l.info.x);\n" \
    "    for (int i = 0; i < 8; ++i) {\n" \
    "        if (i >= cnt) break;\n" \
    "        float3 d = l.pos[i].xyz - wpos;\n" \
    "        float d2 = dot(d, d);\n" \
    "        float a = clamp(1.0 - d2 / (l.pos[i].w * l.pos[i].w), 0.0, 1.0);\n" \
    "        a *= a;\n" \
    "        float3 L = d * rsqrt(max(d2, 1e-6));\n" \
    "        if (l.spot[i].w > -1.5) { float sp = smoothstep(l.spot[i].w, l.col[i].w, dot(-L, l.spot[i].xyz)); a *= sp * sp; }\n" \
    "        if (a > 0.0) a *= AIVERSE_LIGHT_SHADOW(wpos, L, sqrt(d2));   /* optional occlusion (RT hits); 1.0 in raster */\n" \
    "        float ndl = max(dot(n, L), 0.0);\n" \
    "        dd += l.col[i].rgb * (a * (ndl - 0.5) * 0.6);\n" \
    "        ds += l.col[i].rgb * (a * (ndl * pow(max(dot(n, normalize(L + V)), 0.0), shin) * (shin + 8.0) * 0.04));\n" \
    "    }\n" \
    "    dd = max(dd, float3(0.0));\n" \
    "}\n" \
    "/* Dominant (key) light, same as the GLSL keyLight: radiance-weighted direction, back lights included. */\n" \
    "static float3 keyLight(constant LightU& l, texture2d<float> lm, float3 wpos, float3 n, thread float3& keyL) {\n" \
    "    float3 sum = float3(0.0), dir = float3(0.0); keyL = n;\n" \
    "    if (l.gridSize.x > 0.0) {\n" \
    "        float3 cell = floor((wpos - l.gridOrigin.xyz) * l.gridOrigin.w);\n" \
    "        if (cell.x < 0.0 || cell.y < 0.0 || cell.z < 0.0 || cell.x >= l.gridSize.x || cell.y >= l.gridSize.y || cell.z >= l.gridSize.z) return sum;\n" \
    "        int width = int(l.gridSize.w);\n" \
    "        float4 header = gridFetch(lm,int(cell.x + l.gridSize.x * (cell.y + l.gridSize.y * cell.z)),width);\n" \
    "        for (int i = 0; i < int(header.y); ++i) {\n" \
    "            float4 source = gridFetch(lm,int(header.x)+i*2,width);\n" \
    "            float3 delta = source.xyz - wpos;\n" \
    "            float d2 = dot(delta, delta);\n" \
    "            if (d2 >= source.w * source.w) continue;\n" \
    "            float3 L = delta * rsqrt(max(d2, 1e-6));\n" \
    "            float a = 1.0 - d2 / (source.w * source.w);\n" \
    "            float4 energy = gridFetch(lm,int(header.x)+i*2+1,width);\n" \
    "            float emission = 1.0;\n" \
    "            if(energy.w>0.0){ float4 meta = gridFetch(lm,int(energy.w),width); if(meta.z>0.5) emission=max(dot(gridFetch(lm,int(meta.w),width).xyz,-L),0.0); }\n" \
    "            if(emission<=0.0)continue;\n" \
    "            float ndl = dot(n, L);\n" \
    "            float visibility = gridVisibility(lm,width,int(energy.w),-delta,ndl < 0.0 ? -n : n,max(abs(ndl),0.05),4);\n" \
    "            float3 radiance = energy.rgb * l.giPoint.rgb * (a * a / (1.0 + d2)) * visibility * emission;\n" \
    "            sum += radiance; dir += L * dot(radiance, float3(0.2126, 0.7152, 0.0722));\n" \
    "        }\n" \
    "    } else {\n" \
    "        for (int i = 0; i < 8; ++i) {\n" \
    "            if (i >= int(l.info.x)) break;\n" \
    "            float3 d = l.pos[i].xyz - wpos;\n" \
    "            float d2 = dot(d, d);\n" \
    "            float a = clamp(1.0 - d2 / (l.pos[i].w * l.pos[i].w), 0.0, 1.0); a *= a;\n" \
    "            float3 L = d * rsqrt(max(d2, 1e-6));\n" \
    "            if (l.spot[i].w > -1.5) { float sp = smoothstep(l.spot[i].w, l.col[i].w, dot(-L, l.spot[i].xyz)); a *= sp * sp; }\n" \
    "            sum += l.col[i].rgb * a; dir += L * dot(l.col[i].rgb * a, float3(0.2126, 0.7152, 0.0722));\n" \
    "        }\n" \
    "    }\n" \
    "    if (dot(dir, dir) > 1e-12) keyL = normalize(dir);\n" \
    "    return sum;\n" \
    "}\n" \
    "/* TOON shading model (hook 15): same as the GLSL toonBand / toonLights. */\n" \
    "static float3 toonBand(float t, float midT, float shT, float3 midC, float3 shC) { return t <= shT ? shC : (t <= midT ? midC : float3(1.0)); }\n" \
    "static float toonRamp(float t, float shT) { return t <= shT ? 0.0 : min(ceil(t * 4.0) * 0.25, 1.5); }\n" \
    "static float toonMapFacing(float3 n) { return n.y >= 0.0 ? 0.75 + 0.25 * n.y : 0.75 * (1.0 + n.y); }\n" \
    "/* Toon lamps (hook 26): same as the GLSL toonLamps, without the lamp shadows of hook 34. */\n" \
    "static float3 toonLamps(constant LightU& l, float3 wpos, float3 n, float midT, float shT, float3 midC, float shade, float3 mapLight) {\n" \
    "    float3 c = float3(0.0); float strongest = 0.0, total = 0.0, weight = 0.0, bright = 1.0; bool cel = l.lampShape[0].x < 0.5;\n" \
    "    int cnt = int(l.interiorInfo.w);\n" \
    "    for (int i = 1; i < 48; ++i) {\n" \
    "        if (i >= cnt) break;\n" \
    "        float4 walls = l.lampShape[i * 2 + 1]; if (any(wpos.xz < walls.xy) || any(wpos.xz > walls.zw)) continue;\n" \
    "        float4 lamp = l.interior[i]; float3 d = lamp.xyz - wpos; float2 panel = l.lampShape[i * 2].xy; float own = 1.0;\n" \
    "        if (l.lampShape[i * 2].z < 0.0) { own = panel.x; panel = float2(0.0); } /* hook 50 */\n" \
    "        d.xz += clamp(-d.xz, -panel, panel); float d2 = dot(d, d), ndl = dot(n, d);\n" \
    "        if (ndl <= 0.0 || d2 >= 256.0) continue;\n" \
    "        { float only = -l.lampShape[i * 2].z; if (only > 0.0 && n.y < 0.5 && dot(d.xz, d.xz) > only * only) continue; } /* hook 42 */\n" \
    "        float down = floor(lamp.w / 8388608.0), rest = lamp.w - down * 8388608.0;\n" \
    "        float r = floor(rest / 262144.0) * 0.5; rest = fmod(rest, 262144.0);\n" \
    "        float a = 1.0 - d2 / (r * r); if (a <= 0.0) continue;\n" \
    "        float inv = rsqrt(max(d2, 1e-6));\n" \
    "        a = (cel ? sqrt(a) : a * a) * mix(smoothstep(0.0, 0.12, ndl * inv), ndl * inv, l.lampShape[0].z); if (down > 0.5) a *= cel ? smoothstep(0.34, 0.44, d.y * inv) : smoothstep(0.2, 0.45, d.y * inv);\n" \
    "        float3 e = float3(floor(rest / 4096.0), floor(fmod(rest, 4096.0) / 64.0), fmod(rest, 64.0)) * (4.0 / 63.0) * a;\n" \
    "        float m = max(max(e.r, e.g), e.b); c += e; strongest = max(strongest, m); total += m;\n" \
    "        if (m * own > weight) { weight = m * own; bright = own; }\n" \
    "    }\n" \
    "    float t = cel ? strongest : (strongest * 0.9 + total * 0.1) * 0.8;\n" \
    "    float away = smoothstep(max(l.interior[0].w - 14.0, 0.0), max(l.interior[0].w - 8.0, 1.0), distance(wpos, l.interior[0].xyz));\n" \
    "    float farLight = max(max(mapLight.r, mapLight.g), mapLight.b);\n" \
    "    if (away > 0.0) { t = mix(t, min(farLight * 0.35, 0.75), away); c = mix(c, mapLight, away); }\n" \
    "    t *= shade;\n" \
    "    if (t <= shT) return float3(0.0);\n" \
    "    if (cel) return c / max(max(max(c.r, c.g), c.b), 1e-5) * mix(midC, float3(1.0), smoothstep(midT, midT + l.lampShape[0].y, t)) * (smoothstep(shT, shT + l.lampShape[0].y, t) * bright * l.lampShape[0].w);\n" \
    "    /* steps with slightly soft edges; the hue comes from the sum */\n" \
    "    float steps = l.lampShape[0].x, x = min(t, 1.0) * steps, k = ceil(x);\n" \
    "    float level = (k - 1.0 + smoothstep(0.0, l.lampShape[0].y, x - (k - 1.0))) / steps;\n" \
    "    float hue = max(max(c.r, c.g), c.b);\n" \
    "    return hue > 1e-5 ? c / hue * (level * mix(l.lampShape[0].w, 1.3, level) * bright) : float3(0.0);\n" \
    "}\n" \
    "static float3 toonLights(constant LightU& l, texture2d<float> lm, sampler ls, float3 wpos, float3 n, float midT, float shT, float falloff, float3 midC, float shade) {\n" \
    "    if (l.gridSize.x > 0.0) { float3 Lk; float3 Ck = keyLight(l, lm, wpos, n, Lk); return Ck * toonBand(max(dot(n, Lk), 0.0), midT, shT, midC, float3(0.0)); }\n" \
    "    float3 c = float3(0.0);\n" \
    "    int cnt = l.map.w > 0.5 ? 0 : int(l.info.x);\n" \
    "    for (int i = 0; i < 8; ++i) {\n" \
    "        if (i >= cnt) break;\n" \
    "        float3 d = l.pos[i].xyz - wpos;\n" \
    "        float d2 = dot(d, d);\n" \
    "        float a = clamp(1.0 - d2 / (l.pos[i].w * l.pos[i].w), 0.0, 1.0);\n" \
    "        float3 L = d * rsqrt(max(d2, 1e-6));\n" \
    "        if (l.spot[i].w > -1.5) { float sp = smoothstep(l.spot[i].w, l.col[i].w, dot(-L, l.spot[i].xyz)); a *= sp * sp; }\n" \
    "        if (a <= 0.0) continue;\n" \
    "        c += l.col[i].rgb * (max(dot(n, L), 0.0) * pow(a, falloff));\n" \
    "    }\n" \
    "    if (l.map.w > 0.5) {\n" \
    "        float2 uv = (wpos.xz - l.map.xy) * l.map.z; float2 e = min(uv, 1.0 - uv);\n" \
    "        float fade = clamp(min(e.x, e.y) * 7.0, 0.0, 1.0);\n" \
    "        if (l.info.z > 0.5) uv.y = 1.0 - uv.y;\n" \
    "        float3 m = lm.sample(ls, uv).rgb * (l.info.y * fade);\n" \
    "        c += m * toonMapFacing(n);\n" \
    "    }\n" \
    "    if (l.interiorInfo.w > 1.5) return toonLamps(l, wpos, n, midT, shT, midC, shade, c);\n" \
    "    float lum = max(max(c.r, c.g), c.b);\n" \
    "    return lum > 1e-4 ? (c / lum) * toonRamp(lum, shT) : float3(0.0);\n" \
    "}\n")

// Planar water reflection (lit shader only; REFL = reflection texture rendered mirrored and flipped
// in x, sampled at the fragment's screen position with a ripple wobble). c: scene colour (linear in HDR, display-space in LDR).
#define AIVERSE_GLSL_WATER_REFLECT(REFL) \
    "uniform mediump sampler2D " REFL ";\n" \
    "#ifdef AIVERSE_NEREID_DUAL_REFLECTION\n" \
    "uniform mediump sampler2D tex7;\n" \
    "#endif\n" \
    "vec3 waterReflect(vec3 c, vec3 wpos, vec3 n, vec3 V, float specK, bool resolvedNormal) {\n" \
    "    if (specK < 0.85 || l_sky.y <= 0.0) return c;\n" \
    "    vec2 uv = gl_FragCoord.xy * l_sky.zw;\n" \
    "    uv.x = 1.0 - uv.x;\n" \
    "    uv += resolvedNormal ? n.xz*0.012 : vec2(sin(wpos.z * 3.0 + l_cloud.x * 11.0), sin(wpos.x * 2.6 - l_cloud.y * 9.0)) * (wpos.y < 0.04 ? 0.0015 : 0.006) + n.xz * (wpos.y < 0.04 ? 0.012 : 0.0);\n" \
    "    vec3 r = texture(" REFL ", uv).rgb;\n" \
    "#ifdef AIVERSE_NEREID_DUAL_REFLECTION\n" \
    "    if(resolvedNormal && l_interiorInfo.z>0.0) r=mix(r,texture(tex7,uv).rgb,clamp(l_interiorInfo.z,0.0,1.0));\n" \
    "#endif\n" \
    "    float fres = resolvedNormal ? 0.02+0.98*pow(1.0-max(dot(n,V),0.0),5.0) : (wpos.y < 0.04 ? 0.12 : 0.08) + 0.45 * pow(1.0 - max(dot(n, V), 0.0), 3.0);   /* stylised: top-down cameras look down */\n" \
    "    float planarWeight = resolvedNormal ? 1.0-clamp(l_interiorInfo.y,0.0,1.0) : 1.0;\n" \
    "    return mix(c, r, fres * l_sky.y * planarWeight);\n" \
    "}\n" \
    "vec3 waterReflect(vec3 c, vec3 wpos, vec3 n, vec3 V, float specK) { return waterReflect(c,wpos,n,V,specK,false); }\n"
#define AIVERSE_MSL_WATER_REFLECT AIVERSE_MSL_SOURCE( \
    "static float3 waterReflect(constant LightU& l, texture2d<float> rt, sampler rs, float2 fragCoord, float3 c, float3 wpos, float3 n, float3 V, float specK, bool resolvedNormal) {\n" \
    "    if (specK < 0.85 || l.sky.y <= 0.0) return c;\n" \
    "    float2 uv = fragCoord * l.sky.zw;\n" \
    "    uv.x = 1.0 - uv.x;\n" \
    "    uv += resolvedNormal ? n.xz*0.012 : float2(sin(wpos.z * 3.0 + l.cloud.x * 11.0), sin(wpos.x * 2.6 - l.cloud.y * 9.0)) * (wpos.y < 0.04 ? 0.0015 : 0.006) + n.xz * (wpos.y < 0.04 ? 0.012 : 0.0);\n" \
    "    float3 r = rt.sample(rs, uv).rgb;\n" \
    "    float fres = resolvedNormal ? 0.02+0.98*pow(1.0-max(dot(n,V),0.0),5.0) : (wpos.y < 0.04 ? 0.12 : 0.08) + 0.45 * pow(1.0 - max(dot(n, V), 0.0), 3.0);   /* stylised: top-down cameras look down */\n" \
    "    float planarWeight = resolvedNormal ? 1.0-clamp(l.interiorInfo.y,0.0,1.0) : 1.0;\n" \
    "    return mix(c, r, fres * l.sky.y * planarWeight);\n" \
    "}\n" \
    "static float3 waterReflect(constant LightU& l, texture2d<float> rt, sampler rs, float2 fragCoord, float3 c, float3 wpos, float3 n, float3 V, float specK) { return waterReflect(l,rt,rs,fragCoord,c,wpos,n,V,specK,false); }\n")

// Light map splat: clip-space quads, radial falloff (1 - r^2)^2, additive. Spots are cut to their
// cone: the ground point under the texel is seen from the light (height h above the ground).
inline const char* kLightMapVS = R"(
layout(location = 0) in vec2 a_pos;
layout(location = 1) in vec2 a_uv;
layout(location = 2) in vec4 a_col;
layout(location = 3) in vec4 a_dir;
layout(location = 4) in vec4 a_cone;
layout(location = 5) in vec4 a_src;
out vec2 v_uv;
out vec3 v_col;
out vec4 v_dir;
out vec4 v_cone;
out vec4 v_src;
void main() { v_uv = a_uv; v_col = a_col.rgb; v_dir = a_dir; v_cone = a_cone; v_src = a_src; gl_Position = vec4(a_pos, 0.0, 1.0); }
)";
inline const char* kLightMapFS = R"(
layout(std140) uniform U0 { mat4 u_spotVP; vec4 u_spotInfo; };   // depth scale, offset, flipY, texel
uniform highp sampler2DShadow tex0;
in vec2 v_uv;
in vec3 v_col;
in vec4 v_dir;
in vec4 v_cone;
in vec4 v_src;
out vec4 o_color;
void main() {
    float f = clamp(1.0 - dot(v_uv, v_uv), 0.0, 1.0);
    if (v_cone.x > -1.5) {   // spot: brightest near the light, soft cone edge
        vec3 p = vec3(v_uv.x * v_cone.z, -v_dir.w, v_uv.y * v_cone.z);
        float k = clamp(1.0 - length(p) / v_cone.z, 0.0, 1.0);
        float edge = smoothstep(v_cone.x, v_cone.y, dot(normalize(p), v_dir.xyz));
        f = k * sqrt(k) * edge * edge;
        if (v_src.w > 0.5 && f > 0.0) {   // the shadowed spot: ground point seen from the lamp
            vec4 lp = u_spotVP * vec4(v_src.x + v_uv.x * v_cone.z, v_src.z + 0.05, v_src.y + v_uv.y * v_cone.z, 1.0);
            vec3 q = lp.xyz / lp.w;
            vec2 uv = q.xy * 0.5 + 0.5;
            if (u_spotInfo.z > 0.5) uv.y = 1.0 - uv.y;
            float d = q.z * u_spotInfo.x + u_spotInfo.y - 0.0015;
            float t = u_spotInfo.w * 1.5;
            float s = texture(tex0, vec3(uv + vec2(-t, -t), d)) + texture(tex0, vec3(uv + vec2(t, -t), d))
                    + texture(tex0, vec3(uv + vec2(-t, t), d)) + texture(tex0, vec3(uv + vec2(t, t), d));
            f *= s * 0.25;
        }
    } else {
        f *= f;
    }
    o_color = vec4(v_col * f, 1.0);
}
)";
inline const char* kLightMapMSL = AIVERSE_MSL_SOURCE(R"(#include <metal_stdlib>
using namespace metal;
struct MapU { float4x4 spotVP; float4 spotInfo; };
struct VIn { float2 pos [[attribute(0)]]; float2 uv [[attribute(1)]]; float4 col [[attribute(2)]]; float4 dir [[attribute(3)]]; float4 cone [[attribute(4)]]; float4 src [[attribute(5)]]; };
struct VOut { float4 pos [[position]]; float2 uv; float3 col; float4 dir; float4 cone; float4 src; };
vertex VOut vs_main(VIn in [[stage_in]]) {
    VOut o; o.pos = float4(in.pos, 0.0, 1.0); o.uv = in.uv; o.col = in.col.rgb; o.dir = in.dir; o.cone = in.cone; o.src = in.src; return o;
}
fragment float4 fs_main(VOut in [[stage_in]], constant MapU& u [[buffer(1)]], depth2d<float> tex0 [[texture(0)]], sampler s0 [[sampler(0)]]) {
    float f = clamp(1.0 - dot(in.uv, in.uv), 0.0, 1.0);
    if (in.cone.x > -1.5) {
        float3 p = float3(in.uv.x * in.cone.z, -in.dir.w, in.uv.y * in.cone.z);
        float k = clamp(1.0 - length(p) / in.cone.z, 0.0, 1.0);
        float edge = smoothstep(in.cone.x, in.cone.y, dot(normalize(p), in.dir.xyz));
        f = k * sqrt(k) * edge * edge;
        if (in.src.w > 0.5 && f > 0.0) {
            float4 lp = u.spotVP * float4(in.src.x + in.uv.x * in.cone.z, in.src.z + 0.05, in.src.y + in.uv.y * in.cone.z, 1.0);
            float3 q = lp.xyz / lp.w;
            float2 uv = q.xy * 0.5 + 0.5;
            if (u.spotInfo.z > 0.5) uv.y = 1.0 - uv.y;
            float d = q.z * u.spotInfo.x + u.spotInfo.y - 0.0015;
            float t = u.spotInfo.w * 1.5;
            float s = tex0.sample_compare(s0, uv + float2(-t, -t), d) + tex0.sample_compare(s0, uv + float2(t, -t), d)
                    + tex0.sample_compare(s0, uv + float2(-t, t), d) + tex0.sample_compare(s0, uv + float2(t, t), d);
            f *= s * 0.25;
        }
    } else {
        f *= f;
    }
    return float4(in.col * f, 1.0);
}
)");

// Halos: camera-facing quads (corners built on the CPU), soft core + wide falloff, additive,
// depth-tested against the scene but not written. Drawn in display space (after tonemapping).
// U0: mat4 viewProj
inline const char* kHaloVS = R"(
layout(std140) uniform U0 { mat4 u_viewProj; };
layout(location = 0) in vec3 a_pos;
layout(location = 1) in vec2 a_uv;
layout(location = 2) in vec4 a_col;
out vec2 v_uv;
out vec4 v_col;
void main() { v_uv = a_uv; v_col = a_col; gl_Position = u_viewProj * vec4(a_pos, 1.0); }
)";
inline const char* kHaloFS = R"(
in vec2 v_uv;
in vec4 v_col;
out vec4 o_color;
void main() {
    float d2 = dot(v_uv, v_uv);
    float f = clamp(1.0 - d2, 0.0, 1.0);
    float g = f * f * 0.55 + exp(-d2 * 18.0) * 0.6;   // wide glow + bright core
    o_color = rtsDisplay(vec4(v_col.rgb * (g * v_col.a), 1.0));
}
)";
inline const char* kHaloMSL = AIVERSE_MSL_SOURCE(R"(#include <metal_stdlib>
using namespace metal;
struct HU0 { float4x4 viewProj; };
struct VIn { float3 pos [[attribute(0)]]; float2 uv [[attribute(1)]]; float4 col [[attribute(2)]]; };
struct VOut { float4 pos [[position]]; float2 uv; float4 col; };
vertex VOut vs_main(VIn in [[stage_in]], constant HU0& u [[buffer(1)]]) {
    VOut o; o.pos = u.viewProj * float4(in.pos, 1.0); o.uv = in.uv; o.col = in.col; return o;
}
fragment float4 fs_main(VOut in [[stage_in]]) {
    float d2 = dot(in.uv, in.uv);
    float f = clamp(1.0 - d2, 0.0, 1.0);
    float g = f * f * 0.55 + exp(-d2 * 18.0) * 0.6;
    return rtsDisplay(float4(in.col.rgb * (g * in.col.a), 1.0));
}
)");

// Contact shadows / ambient occlusion decals on the ground: same vertex layout as the halos, alpha
// blended black. col.r: shape (0 ellipse, 1 rounded box), col.g: edge softness, col.a: strength.
inline const char* kDecalFS = R"(
in vec2 v_uv;
in vec4 v_col;
out vec4 o_color;
void main() {
    float f;
    if (v_col.r < 0.5) { float d2 = dot(v_uv, v_uv); f = clamp(1.0 - d2, 0.0, 1.0); f *= f; }
    else { vec2 a = abs(v_uv); f = 1.0 - smoothstep(1.0 - v_col.g, 1.0, max(a.x, a.y)); f *= 1.0 - 0.35 * dot(a, a) * 0.5; }
    o_color = vec4(0.0, 0.0, 0.0, f * v_col.a);
}
)";
inline const char* kDecalMSL = AIVERSE_MSL_SOURCE(R"(#include <metal_stdlib>
using namespace metal;
struct HU0 { float4x4 viewProj; };
struct VIn { float3 pos [[attribute(0)]]; float2 uv [[attribute(1)]]; float4 col [[attribute(2)]]; };
struct VOut { float4 pos [[position]]; float2 uv; float4 col; };
vertex VOut vs_main(VIn in [[stage_in]], constant HU0& u [[buffer(1)]]) {
    VOut o; o.pos = u.viewProj * float4(in.pos, 1.0); o.uv = in.uv; o.col = in.col; return o;
}
fragment float4 fs_main(VOut in [[stage_in]]) {
    float f;
    if (in.col.r < 0.5) { float d2 = dot(in.uv, in.uv); f = clamp(1.0 - d2, 0.0, 1.0); f *= f; }
    else { float2 a = abs(in.uv); f = 1.0 - smoothstep(1.0 - in.col.g, 1.0, max(a.x, a.y)); f *= 1.0 - 0.35 * dot(a, a) * 0.5; }
    return float4(0.0, 0.0, 0.0, f * in.col.a);
}
)");

// Spot light shafts: a camera-facing strip from the light along its beam (halo vertex layout;
// uv.x across -1..1, uv.y along 0..1), additive, fading across and along. col.a = strength.
inline const char* kBeamFS = R"(
in vec2 v_uv;
in vec4 v_col;
out vec4 o_color;
void main() {
    float across = 1.0 - abs(v_uv.x);
    float g = across * (0.35 + 0.65 * (1.0 - v_uv.y)) * smoothstep(0.0, 0.1, v_uv.y) * smoothstep(1.0, 0.7, v_uv.y);   // reaches the pool
    o_color = rtsDisplay(vec4(v_col.rgb * (g * v_col.a), 1.0));
}
)";
inline const char* kBeamMSL = AIVERSE_MSL_SOURCE(R"(#include <metal_stdlib>
using namespace metal;
struct HU0 { float4x4 viewProj; };
struct VIn { float3 pos [[attribute(0)]]; float2 uv [[attribute(1)]]; float4 col [[attribute(2)]]; };
struct VOut { float4 pos [[position]]; float2 uv; float4 col; };
vertex VOut vs_main(VIn in [[stage_in]], constant HU0& u [[buffer(1)]]) {
    VOut o; o.pos = u.viewProj * float4(in.pos, 1.0); o.uv = in.uv; o.col = in.col; return o;
}
fragment float4 fs_main(VOut in [[stage_in]]) {
    float across = 1.0 - abs(in.uv.x);
    float g = across * (0.35 + 0.65 * (1.0 - in.uv.y)) * smoothstep(0.0, 0.1, in.uv.y) * smoothstep(1.0, 0.7, in.uv.y);
    return rtsDisplay(float4(in.col.rgb * (g * in.col.a), 1.0));
}
)");

} // namespace aiverse::render::shaders
