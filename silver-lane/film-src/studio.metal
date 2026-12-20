#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal;
using namespace metal::raytracing;
struct V { float4 a,n; };
kernel void skin(device const V *src [[buffer(0)]],device float4 *pos [[buffer(1)]],device float4 *nr [[buffer(2)]],constant float4x4 *m [[buffer(3)]], uint i [[thread_position_in_grid]]){
 V v=src[i];float4x4 a=m[uint(v.a.w)];pos[i]=a*float4(v.a.xyz,1);nr[i]=float4((a*float4(v.n.xyz,0)).xyz,v.n.w);
}
float2 r2(float i){return fract(float2(.754877666f,.569840296f)*i+.5f);}
uint hash32(uint x){x=(x^(x>>16))*0x7feb352du;x=(x^(x>>15))*0x846ca68bu;return x^(x>>16);}
float rnd(uint x){return float(hash32(x))*(1.0f/4294967296.0f);}
float hash3(float3 p){p=fract(p*float3(.1031,.1030,.0973));p+=dot(p,p.yxz+33.33f);return fract((p.x+p.y)*p.z);}
float2 disk(float2 u){float a=6.2831853f*u.y;return sqrt(u.x)*float2(cos(a),sin(a));}
float sq(float x){return x*x;}
float ss(float lo,float hi,float x){return smoothstep(lo,hi,x);}
float band(float x,float w,float aa){return 1.f-ss(max(0.f,w-aa),w+aa,abs(x));}
float3 unit3(float3 p){return p*rsqrt(max(1e-9f,dot(p,p)));}
float sphere(float3 ro,float3 rd,float4 b){
 float3 to=b.xyz-ro;float p=dot(to,rd);float d=b.w*b.w-dot(to-p*rd,to-p*rd);
 return (d>0 && p>.00001f)?p-sqrt(max(d,0.f)):100.f;
}
constant float3 ice=float3(.64f,.84f,1.f);
constant float3 sun=float3(1.f,.95f,.86f);
constant float3 orange=float3(1.f,.136f,.016f);
constant float3 key=float3(-.512f,-.485f,.709f);
constant float3 top=float3(.116f,.756f,.644f);
constant float3 side=float3(.939f,-.306f,.156f);
float3 environment(float3 rd,float3 ro){
 float2 rv=ro.xy-float2(.25f,0.f);
 float2 hv=rd.xy/max(.00001f,length(rd.xy));float k=dot(rv,hv);
 float3 endp=ro+rd*((sqrt(max(.005f,2.89f-dot(rv,rv)+k*k))-k)/max(.0001f,length(rd.xy)));
 float u=atan2(endp.x-.25f,endp.y),v=endp.z;
 float g=exp(-sq((v-.29f)*1.45f));
 float3 col=float3(.006,.009,.014)+g*float3(.033,.061,.093)*(.35f+.7f*sq(cos(3.f*u+.7f)));
 col+=float3(.095,.14,.19)*exp(-sq((u+.36f)*3.f)-sq((v-.18f)*2.1f));
 col+=(.075f+.22f*ss(.28f,.85f,sin(u*8.f)))*ice*band(v-.071f,.008f,.012f);
 col+=.21f*ice*band(v-.72f,.013f,.012f)*ss(.16f,.55f,sin(4.f*u+.4f));
 col+=.12f*ice*band(v-.77f,.004f,.01f)*ss(.16f,.55f,sin(4.f*u+.4f));
 col+=ice*.27f*exp(-sq((u-.68f)*28.f)-sq((v-.46f)*1.9f));
 return col*.48f;
}
float3 ground(float3 p,float3 ro,float3 rd,float4 ball,float4 goal,float aa,float sh,float occ){
 float2 v=p.xy, o=v-goal.xy;
 float r=length(o),x=v.x,y=abs(v.y);
 float a=atan2(o.y,o.x);
 float l=length((v-float2(.33,0))*float2(.72,1.38));
 float edge=band(y,.216,aa)*ss(-.15f,-.148f,x)*(1.f-ss(.867f,.869f,x));
 float lam=.25f+.84f*exp(-sq(l*2.1f))+.26f*exp(-4.f*abs(x-.09f));
 float3 table=float3(.010,.016,.024)*lam;
 float3 lane=float3(.021,.033,.044)*lam;
 float3 col=mix(table,lane,edge);
 float wid=aa*.65f;
 float minor=band(fract((x+.005f)*100.f)-.5f,.018f,100.f*wid);
 float major=band(fract((x+.025f)*20.f)-.5f,.009f,20.f*wid);
 float rule=band(y-.2f,.00044f,wid)+minor*band(y-.195f,.0023f,wid)+major*band(y-.192f,.0052f,wid);
 rule*=ss(-.116f,-.113f,x)*(1.f-ss(.83f,.832f,x));
 float2 grid=abs(fract(p.xy*20.f+.5f)-.5f)*.05f;
 float dots=band(length(grid),.00065f,wid);
 float dash=band(v.y,.00038f,wid)*band(fract(50.f*x)-.5f,.16f,wid*50.f)*ss(.105f,.132f,x)*(1.f-ss(.491f,.496f,x));
 float2 b=abs(o)-float2(.139f,.139f);
 float corner=max(band(b.x,.00095f,wid)*band(b.y+.009f,.01f,wid),band(b.y,.00095f,wid)*band(b.x+.009f,.01f,wid));
 float2 lpin=abs(v-float2(.03f,0));
 float base=band(length(lpin),.094f,wid);
 col*=1.f-.34f*base;
 float dis=abs(length(lpin)-.094f);
 col+=ice*(.17f*band(dis,.00042f,wid)+edge*(.13f*rule+.12f*dots+.25f*dash)+.46f*corner);
 float lines=band(r-.114f,.00131f,wid)+band(r-.082f,.0007f,wid)+band(r-.051f,.00073f,wid);
 float marks=band(r-.120f,.00255f,wid)*band(fract(a*15.2788745f+.5f)-.5f,.058f,wid*128.f);
 float majorTicks=band(r-.1215f,.0055f,wid)*band(fract(a*2.546479f+.5f)-.5f,.016f,wid*21.f);
 float midline=band(min(abs(o.x),abs(o.y)),.0005f,wid)*band(r-.076f,.041f,wid);
 col+=ice*(marks*.33f+majorTicks*.52f+midline*.15f);
 col=mix(col,col*1.55f+.009f*ice,band(r-.067f,.016f,wid));
 col=mix(col,col*1.23f+.009f*ice,band(r-.025f,.025f,wid));
 col=mix(col,float3(.63,.75,.78),saturate(lines)*.78f);
 col=mix(col,orange*.88f,band(r-.026f,.0021f,wid));
 col=mix(col,orange,band(r,.0075f,wid));
 float3 spectral=ice*exp(-sq((x-.03f)*2.65f)-sq((p.y-.32f)*5.1f))*.095f;
 spectral+=ice*.047f*exp(-sq((x-.7f)*3.2f)-sq((p.y-.25f)*4.f));
 float3 re=reflect(rd,float3(0,0,1));
 col=(col+spectral+.03f*ice*pow(saturate(dot(re,top)),8.f))*(1.f-.77f*sh)*occ;
 float2 dv=v-ball.xy; float z=max(ball.z-.017f,0.f);
 col*=1.f-.87f*exp(-dot(dv,dv)/(.00042f+.012f*z)-45.f*z);
 col+=.033f*orange*exp(-dot(dv,dv)/(.00065f+.03f*z)-24.f*z);
 col*=1.f-.52f*exp(-sq(length(lpin*float2(.8f,1.f))/.069f));
 float3 pt=ball.xyz-key*(ball.z/key.z);
 col*=1.f-.45f*exp(-sq(length((pt.xy-v)*float2(.86f,.96f))/(.019f+.28f*z)))*.04f/(.04f+z);
 col+=goal.z*(orange*exp(-r*12.f)*.21f+.67f*ice*band(r-.114f,.002f,wid)+orange*band(r-.05f,.0016f,wid));
 float grain=hash3(floor(p*2600.f));
 col*=.946f+grain*.108f;
 float far=ss(.43f,1.72f,length((p.xy-float2(.3f,0))*float2(.8f,1.0f)));
 return mix(col,environment(rd,ro),far);
}
float3 finishArm(float3 p,float3 n,float3 rd,float4 ball,float mat,float ao,float k,float t){
 float3 r=reflect(rd,n);
 float f=pow(saturate(1.f+dot(n,rd)),4.f);
 float l1=saturate(dot(n,key)),l2=saturate(dot(n,top)),l3=saturate(dot(n,side));
 float3 amb=(.082f+.08f*n.z)*ice+.057f*float3(1,.94,.81)*saturate(-n.z)+.028f;
 float3 dif=amb+.85f*l1*sun*k+.79f*l2*ice*t+.18f*l3*sun;
 float3 sp=1.0f*sun*pow(saturate(dot(r,key)),14.f)*k+2.2f*ice*pow(saturate(dot(r,top)),18.f)*t;
 sp+=.58f*sun*pow(saturate(dot(r,side)),21.f);
 sp+=1.9f*ice*exp(-sq((r.z-.44f)*12.f))*ss(.1f,.75f,r.y);
 sp+=1.5f*sun*exp(-sq((r.x+.75f)*13.f))*ss(-.6f,.9f,r.z);
 float3 b=ball.xyz-p;
 float refl=saturate(dot(n,unit3(b)))*(.00055f/(.00046f+dot(b,b)));
 dif+=.87f*refl*orange;
 float3 plastic=float3(.79f,.815f,.8f),motor=float3(.024f,.032f,.044f);
 float3 color=mat<1.5f?plastic:motor;
 float3 spec=sp*(mat<1.5f?.135f:.195f)+f*ice*(.27f+.46f*saturate(n.z));
 return (color*dif+spec)*ao;
}
float3 foam(float3 n,float3 p,float3 rd,float ang,float ao,float k,float t){
 float3 u=float3(cos(ang)*n.x+sin(ang)*n.z,n.y,-sin(ang)*n.x+cos(ang)*n.z);
 float tex=hash3(floor(u*74.f))*.7f+hash3(floor(u*28.f))*.3f;
 float hl=ss(.88f,.96f,tex);
 float f=pow(saturate(1.f+dot(n,rd)),2.8f);
 float l1=.23f+.9f*saturate(dot(n,key))*k+.31f*saturate(dot(n,side));
 float l2=1.12f*saturate(dot(n,top))*t;
 float3 albedo=float3(1.0f,.093f,.004f);
 float3 shade=float3(.14f,.006f,.0004f);
 float3 col=shade+albedo*float3(l1+l2,l1+.63f*l2,l1);
 float seam=abs(u.x*.37f+u.z*.929f);
 col*=1.f-.21f*band(seam,.010f,.008f);
 col+=float3(.26f,.092f,.015f)*band(seam-.018f,.006f,.005f);
 col+=float3(1.f,.44f,.105f)*(l2*l2*.42f+.43f*f);
 col+=float3(.15,.12,.09)*pow(saturate(dot(reflect(rd,n),key)),6.f)*k;
 return col*(.76f+.48f*tex-.25f*hl)*ao;
}
kernel void primary(primitive_acceleration_structure accel [[buffer(0)]],device const float4 *nr [[buffer(1)]],device float4 *color [[buffer(2)]],device float4 *feat [[buffer(3)]],constant float4 *c [[buffer(4)]],uint2 id [[thread_position_in_grid]]){
 uint w=uint(c[6].x),h=uint(c[6].y),ns=uint(c[6].z),i=id.x+id.y*w;
 float3 ro=c[0].xyz;float4 ball=c[4];
 float2 uv=float2(id)+.5f-.5f*float2(w,h);
 float2 rbase=float2(rnd(i),rnd(i+339191u));
 intersector<triangle_data> trace;
 trace.assume_geometry_type(geometry_type::triangle);
 trace.force_opacity(forced_opacity::opaque);
 float3 rgb=0.f,fn=0.f;float depth=0.f;
 for(uint s=0;s<ns;s++){
  float2 jit=ns==1?float2(0):fract(r2(float(s))+.38f*rbase)-.5f;
  float3 rd=unit3(c[1].xyz+((uv.x+jit.x)*c[2].xyz-(uv.y+jit.y)*c[3].xyz)/(float(w)*c[0].w));
  float floorD=rd.z<-.00001f?-ro.z/rd.z:200.f;
  float db=sphere(ro,rd,ball);
  float d=min(min(db,floorD),8.f);
  float3 n=float3(0,0,1);
  float mat=db<min(floorD,8.f)?3.f:0.f;
  auto hit=trace.intersect(ray(ro,rd,.0001f,d),accel);
  if(hit.type!=intersection_type::none){
   d=hit.distance;uint j=3*hit.primitive_id;float2 bary=hit.triangle_barycentric_coord;
   n=unit3(nr[j].xyz*(1.f-bary.x-bary.y)+bary.x*nr[j+1].xyz+bary.y*nr[j+2].xyz);
   if(dot(n,rd)>0.f)n=-n;
   mat=nr[j].w;
  }else if(mat==3.f){n=unit3(ro+rd*d-ball.xyz);}
  float3 p=ro+rd*d;float3 col;
  float aa=min(.003f,.55f*d/(float(w)*c[0].w*max(.27f,abs(rd.z))));
  if(d>=7.99f)col=environment(rd,ro);
  else {
   float3 po=p+.00007f*n;
   float ao=1.f,sh=0.f,sh2=0.f;
   float2 sample=fract(rbase+r2(float(s)));
   float2 jitter=disk(sample);
   float3 ld=unit3(key+.41f*float3(jitter.x,jitter.y,.63f*jitter.x+.56f*jitter.y));
   if(mat!=0.f || (p.x>-.14f && p.x<.97f && p.y>-.18f && p.y<.78f)){
    auto occ=trace.intersect(ray(po,ld,.00003f,1.2f),accel);
    sh=occ.type!=intersection_type::none?1.f:0.f;
    if(mat==1.f||mat==2.f)sh=max(sh,float(sphere(po,ld,ball)<1.f));
   }
   if(mat!=0.f || (abs(p.x-.065f)<.19f && abs(p.y)<.17f)){
    float2 u=fract(rbase.yx+float2(.28f,.2f)+r2(3.f*float(s)));
    float3 raydir=unit3(n+float3(disk(float2(saturate(1.f-sq(u.x*2.f-1.f)),u.y)),u.x*2.f-1.f));
    auto amb=trace.intersect(ray(po,raydir,.00002f,.108f),accel);
    if(amb.type!=intersection_type::none)ao-=.87f*exp(-amb.distance*25.f);
    if(mat!=0.f){
     float3 lt=unit3(top+.38f*float3(jitter.y,jitter.x,-jitter.x));
     auto hit2=trace.intersect(ray(po,lt,.00003f,.55f),accel);
     sh2=hit2.type==intersection_type::none?0.f:1.f;
     ao*=1.f-.55f*exp(-p.z*76.f)*saturate(.75f-.45f*n.z);
    }
   }
   if(mat==0.f)col=ground(p,ro,rd,ball,c[5],aa,sh,ao);
   else if(mat==3.f)col=foam(n,p,rd,c[3].w,ao,1.f-sh,1.f-sh2);
   else col=finishArm(p,n,rd,ball,mat,ao,1.f-sh,1.f-sh2);
  }
  rgb+=col;fn+=n;depth+=max(.004f,dot(p-ro,c[1].xyz));
 }
 color[i]=float4(rgb,depth)/float(ns);
 feat[i]=float4(fn/float(ns),0.f);
}
float3 film(float3 x){
 x=max(float3(0),x-.004f);
 float3 a=x*(2.1f*x+.18f)/(x*(2.01f*x+.82f)+.18f);
 return pow(saturate(a),float3(.52f));
}
kernel void finish(device const float4 *col [[buffer(0)]],device const float4 *feat [[buffer(1)]],device packed_uchar3 *rgb [[buffer(2)]],constant float4 *c [[buffer(3)]],uint2 id [[thread_position_in_grid]]){
 int w=int(c[6].x),h=int(c[6].y),i=int(id.x+id.y*w);
 float4 b=col[i];float3 n=feat[i].xyz,acc=b.xyz;
 float cnt=1.f;
 float coc=clamp(abs(1.f-c[1].w/b.w)*c[2].w*w/1920.f,0.f,28.f);
 bool blur=coc>1.2f;
 if(blur){
  float angle=rnd(i+39u)*6.28318f;
  float2 a=float2(cos(angle),sin(angle));
  for(int j=0;j<47;j++){
   float radius=coc*sqrt((float(j)+.5f)/47.f);
   int2 q=clamp(int2(round(a*radius))+int2(id),int2(0),int2(w-1,h-1));int idx=q.x+w*q.y;
   float4 nb=col[idx];
   float k=1.f-ss(.01f,.035f,b.w-nb.w);
   acc+=k*nb.xyz;cnt+=k;
   a=float2(-.737369f*a.x-.67549f*a.y,.67549f*a.x-.737369f*a.y);
  }
 }else{
  for(int y=-2;y<=2;y++)for(int x=-2;x<=2;x++){
   int j=clamp(int(id.y)+y,0,h-1)*w+clamp(int(id.x)+x,0,w-1);
   float4 nb=col[j];
   float3 diff=abs(nb.xyz-b.xyz)/(b.xyz+nb.xyz+.08f);
   float k=exp(-.36f*float(x*x+y*y)-sq((nb.w-b.w)*300.f)-dot(diff,diff)*3.f-24.f*distance_squared(n,feat[j].xyz));
   acc+=k*nb.xyz;cnt+=k;
  }
 }
 acc/=cnt;
 float2 q=float2(id)/float2(w,h)-.5f;
 float v=1.03f-.97f*dot(q,q);
 float3 o=film(acc*c[5].w*v);
 o+=float3(.019f,.024f,.033f)*(1.f-o);
 float j=(rnd(i+uint(c[6].w)*87124u)-.5f)*.012f;
 rgb[i]=packed_uchar3(saturate(o+j)*255.f+.5f);
}
