"""水素原子の波動関数の体積描画。wR, wT, wF は各因子をどれだけ掛けるか (0〜1)。"""
VS = "#version 330\nin vec2 p;void main(){gl_Position=vec4(p,0,1);}"
FS = """#version 330
out vec4 o;uniform vec2 S;uniform vec3 X,Y,Z,L;uniform float a[5],b[5],n,B,Rm,Tm,mm,pv,wR,wT,wF,cut;uniform int l,am,pk;
float amp(vec3 p){float q=length(p),A=smoothstep(.93,.84,q);
 if(wR>0.){float x=2.*q*B/n,s=0.,w=1.;for(int k=0;k<5;k++){s+=a[k]*w;w*=x;}w=exp(-x/2.);for(int k=0;k<l;k++)w*=x;A=mix(A,s*w/Rm,wR);}
 if(wT>0.){float c=p.z/max(q,1e-5),z=(1.-c)/2.,s=0.,w=1.;for(int k=0;k<5;k++){s+=b[k]*w;w*=z;}w=1.;for(int k=0;k<am;k++)w*=length(p.xy)/max(q,1e-5);A*=mix(1.,s*w/Tm,wT);}
 return A;}
float den(vec3 p){if(dot(p,p)>1.||(cut>0.&&(p.x-p.y)*.70710678>length(p.xy)*cos(.78539816*cut)))return 0.;
 float A=amp(p);return pow(A*A,mix(.8,l==0?.42:.7,wR));}
void main(){vec2 p=(2.*gl_FragCoord.xy-S)/min(S.x,S.y);vec3 O=-4.*Z,d=normalize(p.x*X+p.y*Y+3.5*Z);
 float h=dot(O,d),D=h*h-15.,t0=0.,t1=0.,G=mix(7.,l==0?11.:17.,wR);if(D>0.){t0=-h-sqrt(D);t1=-h+sqrt(D);}
 vec3 col=vec3(0);float T=1.,ta=(d.z*O.z-h)/max(1.-d.z*d.z,1e-4);vec3 q=O+ta*d;
 float ax=(1.-smoothstep(.003,.008,length(q.xy)))*step(abs(q.z),1.08)*.8;bool done=false;
 if(D>0.){if(ta<t0){col=vec3(ax);T=1.-ax;done=true;}
  const int N=130;float ds=(t1-t0)/float(N);vec3 e=vec3(cos(pv),sin(pv),0);float s0=0.;
  for(int i=0;i<N;i++){float t=t0+(float(i)+.5)*ds;vec3 x=O+t*d;float r=length(x);
   if(!done&&t>ta){col+=T*ax;T*=1.-ax;done=true;}
   if(pk>0){float s=pk==1?r-pv:pk==2?acos(x.z/r)-pv:dot(x.xy,vec2(-e.y,e.x));vec3 N3=pk==1?x/r:vec3(-e.y,e.x,0);
    if(i>0&&s*s0<0.&&(pk<3||dot(x.xy,e.xy)>0.)){float g=pk==2?.22:1.-exp(-.14/max(abs(dot(N3,d)),.05));col+=T*g;T*=1.-g;}s0=s;}
   float v=den(x);if(v>.002){float sh=.5+.6*exp(-1.6*(den(x+L*.1)+den(x+L*.22)));float A=amp(x),s=A<0.?3.14159265:0.,f=mod(atan(x.y,x.x)+6.2831853,6.2831853);
    vec3 k=vec3(0,-2.0943951,2.0943951),c=mix(.5+.5*cos(s+k),.5+.5*cos(s+mm*f+k),wF);c=mix(c,vec3(1),.06)*sh;float g=1.-exp(-G*v*ds);col+=T*g*c;T*=1.-g;}
   if(T<.01)break;}}
 if(!done){col+=T*ax;T*=1.-ax;}
 o=vec4(col+T*vec3(.043,.043,.063),1);}"""
