// Offline rendering of a fixed binary scene on a Mac. No network or device control.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <vector>
#include <chrono>
#include <simd/simd.h>
using namespace std;
using namespace simd;
using Clock=chrono::steady_clock;
struct V { float4 a,n; };
static void check(id<MTLCommandBuffer> b){[b commit];[b waitUntilCompleted];if(b.error){NSLog(@"%@",b.error);exit(1);}}
static void get(void *p,size_t size,FILE *f){if(fread(p,1,size,f)!=size){fprintf(stderr,"unexpected EOF\n");exit(1);}}
int main(int argc, char **argv) {
 @autoreleasepool{
 if(argc!=5){fprintf(stderr,"usage: metal shader geometry shot output.rgb\n");return 1;}
 auto dev=MTLCreateSystemDefaultDevice();
 if(!dev || !dev.supportsRaytracing){fprintf(stderr,"Needs Metal with ray tracing\n");return 2;}
 auto queue=[dev newCommandQueue];NSError *err=nil;
 auto source=[NSString stringWithContentsOfFile:@(argv[1]) encoding:NSUTF8StringEncoding error:&err];
 auto lib=[dev newLibraryWithSource:source options:nil error:&err];
 if(!lib){NSLog(@"%@",err);return 3;}if(err){NSLog(@"%@",err);}
 auto fn=[&](NSString* label){
  auto fun=[lib newFunctionWithName:label];NSError *e=nil;
  auto p=[dev newComputePipelineStateWithFunction:fun error:&e];
  if(!p){NSLog(@"%@",e);exit(4);}return p;
 };
 auto primary=fn(@"primary"),finish=fn(@"finish"),skin=fn(@"skin");
 FILE *mesh=fopen(argv[2],"rb"),*scene=fopen(argv[3],"rb"), *out=string(argv[4])=="-"?stdout:fopen(argv[4],"wb");
 if (!mesh||!scene||!out) {perror("Open input files");return 1;}
 int n,w,h,count; get(&n,4,mesh);get(&w,4,scene);get(&h,4,scene);get(&count,4,scene);
 if(n<=0||n>3000000||w<1||h<1||w>4096||h>4096) return 1;
 fprintf(stderr,"%s  %d triangles  %dx%d  %d frames\n",dev.name.UTF8String,n/3,w,h,count);
 auto buf=[&](size_t size){return [dev newBufferWithLength:size options:MTLResourceStorageModeShared];};
 auto orig=buf(n*sizeof(V)), pos=buf(n*16), norms=buf(n*16);
 get(orig.contents,n*sizeof(V),mesh);fclose(mesh);
 auto tri=[MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
 tri.vertexBuffer=pos;tri.vertexStride=16;tri.triangleCount=n/3;tri.opaque=YES;
 auto gd=[MTLPrimitiveAccelerationStructureDescriptor descriptor];
 gd.geometryDescriptors=@[tri];gd.usage=MTLAccelerationStructureUsageRefit;
 auto sizes=[dev accelerationStructureSizesWithDescriptor:gd];
 auto accel=[dev newAccelerationStructureWithSize:sizes.accelerationStructureSize];
 auto scratch=buf(std::max(sizes.buildScratchBufferSize,sizes.refitScratchBufferSize));
 auto color=buf(w*h*16), feat=buf(w*h*16), target=buf(w*h*3);
 auto start=Clock::now();
 for(int j=0;j<count;j++){@autoreleasepool{
   float4x4 matrices[8]; float4 cam[12];
   get(matrices,sizeof(matrices),scene);get(cam,sizeof(cam),scene);
   auto cb=[queue commandBuffer];
   auto e=[cb computeCommandEncoder];[e setComputePipelineState:skin];
   [e setBuffer:orig offset:0 atIndex:0];[e setBuffer:pos offset:0 atIndex:1];[e setBuffer:norms offset:0 atIndex:2];[e setBytes:matrices length:sizeof(matrices) atIndex:3];
   [e dispatchThreads:MTLSizeMake(n,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];[e endEncoding];
   auto a=[cb accelerationStructureCommandEncoder];
   if(j==0)[a buildAccelerationStructure:accel descriptor:gd scratchBuffer:scratch scratchBufferOffset:0];
   else [a refitAccelerationStructure:accel descriptor:gd destination:accel scratchBuffer:scratch scratchBufferOffset:0];
   [a endEncoding];
   auto d=[cb computeCommandEncoder];[d setComputePipelineState:primary];
   [d setAccelerationStructure:accel atBufferIndex:0];[d setBuffer:norms offset:0 atIndex:1];[d setBuffer:color offset:0 atIndex:2];[d setBuffer:feat offset:0 atIndex:3];[d setBytes:cam length:sizeof(cam) atIndex:4];
   [d dispatchThreads:MTLSizeMake(w,h,1) threadsPerThreadgroup:MTLSizeMake(16,8,1)];[d endEncoding];
   auto f=[cb computeCommandEncoder];[f setComputePipelineState:finish];
   [f setBuffer:color offset:0 atIndex:0];[f setBuffer:feat offset:0 atIndex:1];[f setBuffer:target offset:0 atIndex:2];[f setBytes:cam length:sizeof(cam) atIndex:3];
   [f dispatchThreads:MTLSizeMake(w,h,1) threadsPerThreadgroup:MTLSizeMake(16,8,1)];[f endEncoding];
   check(cb);
   if(fwrite(target.contents,1,w*h*3,out)!=size_t(w*h*3))return 1;
   if(j==0||(j+1)%48==0||j+1==count){double t=chrono::duration<double>(Clock::now()-start).count();fprintf(stderr,"%d/%d  %.2fs  %.1f fps\n",j+1,count,t,(j+1)/t);}
 }}
 fclose(out);fclose(scene);
 }
}
