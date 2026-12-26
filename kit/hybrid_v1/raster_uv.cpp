// Orthographic z-buffer with per-pixel textures. Companion of raster.cpp, which stays unchanged.
// In a straight view, texture scale is constant inside a triangle, so one exact mip level per triangle is enough.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
struct Level{int w,h;std::vector<float> p;};
struct Tex{int ws,wt;std::vector<Level> m;};
static std::vector<Tex> T;
static int wrap(int i,int n,int mode){if(mode==0)return std::clamp(i,0,n-1);if(mode==1){i%=n;return i<0?i+n:i;}int k=2*n;i%=k;if(i<0)i+=k;return i<n?i:k-1-i;}
extern "C" void textures_clear(){T.clear();}
extern "C" void texture_add(const float*rgb,int w,int h,int ws,int wt){Tex t;t.ws=ws;t.wt=wt;t.m.push_back({w,h,std::vector<float>(rgb,rgb+3*size_t(w)*h)});
 while(t.m.back().w>1||t.m.back().h>1){const Level&a=t.m.back();Level b;b.w=std::max(1,a.w/2);b.h=std::max(1,a.h/2);b.p.resize(3*size_t(b.w)*b.h);
  for(int y=0;y<b.h;y++)for(int x=0;x<b.w;x++){int x0=int(int64_t(x)*a.w/b.w),x1=std::max(x0+1,int(int64_t(x+1)*a.w/b.w)),y0=int(int64_t(y)*a.h/b.h),y1=std::max(y0+1,int(int64_t(y+1)*a.h/b.h));float s[3]={0,0,0};for(int j=y0;j<y1;j++)for(int i=x0;i<x1;i++)for(int k=0;k<3;k++)s[k]+=a.p[3*(size_t(j)*a.w+i)+k];for(int k=0;k<3;k++)b.p[3*(size_t(y)*b.w+x)+k]=s[k]/((x1-x0)*(y1-y0));}
  t.m.push_back(std::move(b));}
 T.push_back(std::move(t));}
static void bilinear(const Tex&t,int level,float u,float v,float*o){const Level&m=t.m[level];if(t.ws==0)u=std::clamp(u,0.f,1.f);if(t.wt==0)v=std::clamp(v,0.f,1.f);float x=u*m.w-.5f,y=v*m.h-.5f,fx=std::floor(x),fy=std::floor(y);x-=fx;y-=fy;int x0=wrap(int(fx),m.w,t.ws),x1=wrap(int(fx)+1,m.w,t.ws),y0=wrap(int(fy),m.h,t.wt),y1=wrap(int(fy)+1,m.h,t.wt);
 const float*a=&m.p[3*(size_t(y0)*m.w+x0)],*b=&m.p[3*(size_t(y0)*m.w+x1)],*c=&m.p[3*(size_t(y1)*m.w+x0)],*d=&m.p[3*(size_t(y1)*m.w+x1)];for(int k=0;k<3;k++)o[k]=(a[k]*(1-x)+b[k]*x)*(1-y)+(c[k]*(1-x)+d[k]*x)*y;}
// q: x,y in pixels and depth. tint: linear color per point. tex: texture number per point or -1. light: brightness per point (clay: tint white)
extern "C" void draw_uv(int w,int h,const float*q,const uint32_t*faces,int count,float*z,const float*tint,const float*uv,const int*tex,const float*light,float*image){
 for(int k=0;k<count;k++){const uint32_t*f=faces+3*k;const float*a=q+3*f[0],*b=q+3*f[1],*c=q+3*f[2];float ax=a[0]-.5f,ay=a[1]-.5f,bx=b[0]-a[0],by=b[1]-a[1],cx=c[0]-a[0],cy=c[1]-a[1],det=bx*cy-cx*by;if(std::abs(det)<1e-10f)continue;
  int xmin=int(std::ceil(std::max(0.f,ax+std::min({0.f,bx,cx})))),xmax=int(std::floor(std::min(float(w-1),ax+std::max({0.f,bx,cx})))),ymin=int(std::ceil(std::max(0.f,ay+std::min({0.f,by,cy})))),ymax=int(std::floor(std::min(float(h-1),ay+std::max({0.f,by,cy}))));if(xmin>xmax||ymin>ymax)continue;
  int id=tex[f[0]];const Tex*t=id>=0?&T[id]:nullptr;int l0=0,l1=0;float lf=0;const float*A=uv+2*f[0],*B=uv+2*f[1],*C=uv+2*f[2];
  if(t){float W=t->m[0].w,H=t->m[0].h,u1=(B[0]-A[0])*W,v1=(B[1]-A[1])*H,u2=(C[0]-A[0])*W,v2=(C[1]-A[1])*H;float ux=(u1*cy-u2*by)/det,uy=(u2*bx-u1*cx)/det,vx=(v1*cy-v2*by)/det,vy=(v2*bx-v1*cx)/det;
   float s1=std::sqrt(ux*ux+vx*vx),s2=std::sqrt(uy*uy+vy*vy),lod=std::log2(std::max(1e-6f,std::sqrt(std::max(s1*s2,.25f*std::max(s1,s2)*std::max(s1,s2)))));lod=std::clamp(lod,0.f,float(t->m.size()-1));l0=int(lod);l1=std::min(l0+1,int(t->m.size())-1);lf=lod-l0;}
  for(int y=ymin;y<=ymax;y++)for(int x=xmin;x<=xmax;x++){float u=((x-ax)*cy-(y-ay)*cx)/det,v=((y-ay)*bx-(x-ax)*by)/det,s=1-u-v;if(std::min({s,u,v})<-1e-5f)continue;int j=y*w+x;float d=a[2]*s+b[2]*u+c[2]*v;if(d<=z[j])continue;z[j]=d;float o[3]={1,1,1};
   if(t){float U=A[0]*s+B[0]*u+C[0]*v,V=A[1]*s+B[1]*u+C[1]*v,e[3];bilinear(*t,l0,U,V,o);if(lf>0){bilinear(*t,l1,U,V,e);for(int i=0;i<3;i++)o[i]=o[i]*(1-lf)+e[i]*lf;}}
   float g=light[f[0]]*s+light[f[1]]*u+light[f[2]]*v;for(int i=0;i<3;i++){float c0=o[i]*(tint[3*f[0]+i]*s+tint[3*f[1]+i]*u+tint[3*f[2]+i]*v);c0=std::clamp(c0,0.f,1.f);c0=c0<=.0031308f?12.92f*c0:1.055f*std::pow(c0,1/2.4f)-.055f;image[3*j+i]=std::clamp(c0*g,0.f,1.f)*255.f;}}}
}
