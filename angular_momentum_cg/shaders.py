"""GLSL。長さの単位は画面上のもの、z 軸が上。"""
HEAD = """
#version 330
uniform vec2 res, off; uniform vec3 ro; uniform mat3 cam; uniform float foc, time;
out vec4 O;
#define PI 3.14159265
float h13(vec3 p){p=fract(p*.1031);p+=dot(p,p.zyx+31.32);return fract((p.x+p.y)*p.z);}
float vn(vec3 p){vec3 i=floor(p),f=fract(p);f=f*f*(3.-2.*f);
 return mix(mix(mix(h13(i),h13(i+vec3(1,0,0)),f.x),mix(h13(i+vec3(0,1,0)),h13(i+vec3(1,1,0)),f.x),f.y),
            mix(mix(h13(i+vec3(0,0,1)),h13(i+vec3(1,0,1)),f.x),mix(h13(i+vec3(0,1,1)),h13(i+vec3(1,1,1)),f.x),f.y),f.z);}
float fbm(vec3 p){return .5*vn(p)+.25*vn(p*2.03)+.125*vn(p*4.1)+.0625*vn(p*8.2);}
vec3 hue(float a){ // 位相 -> 色 (周期 2π)
 vec3 c=.5+.5*cos(a-vec3(0.,2.1,4.2)); return mix(c*c*(1.6-.6*c),vec3(1.),.03)*vec3(1.05,.92,1.2);}
vec3 bg(vec3 rd,float st){
 vec3 c=mix(vec3(.0025,.004,.010),vec3(.006,.006,.018),.5+.5*rd.z);
 if(st>0.){vec3 q=rd*170.,i=floor(q);float h=h13(i);if(h>.988){vec3 o=vec3(h13(i+7.),h13(i+13.),h13(i+29.))*.5+.25;
  float d=length(q-i-o);c+=st*vec3(.8,.88,1.)*exp(-d*d*28.)*(h-.985)*70.;}}
 return c;}
vec3 ray(){vec2 uv=(gl_FragCoord.xy-off-.5*res)/res.y;return normalize(cam*vec3(uv,foc));}
float segd(vec3 ro,vec3 rd,vec3 a,vec3 b){ // 視線と線分の距離
 vec3 u=b-a,w=ro-a;float B=dot(rd,u),C=dot(u,u),D=dot(rd,w),E=dot(u,w);
 float s=clamp((E-B*D)/max(C-B*B,1e-5),0.,1.);float t=max(dot(rd,a+u*s-ro),0.);return length(ro+rd*t-a-u*s);}
vec3 tone(vec3 c){c=max(c,0.);c=c*(2.51*c+.03)/(c*(2.43*c+.59)+.14);return pow(clamp(c,0.,1.),vec3(1./2.2));}
"""
# --- 太陽と惑星 ---
PLANET = HEAD + """
uniform float ang, R;
void main(){vec3 rd=ray(),col=bg(rd,1.);vec3 P=R*vec3(cos(ang),sin(ang),0.);
 float tb=1e9;
 float b=dot(ro,rd),c=dot(ro,ro)-.30,h=b*b-c;                                  // 太陽 r=.55
 float ds=length(ro-rd*b);
 if(h>0.){float t=-b-sqrt(h);vec3 n=(ro+rd*t)/.548;float f=fbm(n*5.+time*.12);float mu=-dot(n,rd);
  col=mix(vec3(.75,.14,.015),vec3(1.35,.62,.16),smoothstep(.25,.75,f))*(.35+.75*mu);tb=t;}
 col+=vec3(1.,.55,.2)*(.030/(ds*ds+.02)*smoothstep(3.2,.4,ds)*(h>0.?.10:.55));
 vec3 q=ro-P;b=dot(q,rd);c=dot(q,q)-.0484;h=b*b-c;                               // 惑星 r=.22
 float tp=1e9;
 if(h>0.){float t=-b-sqrt(h);if(t<tb){tp=t;vec3 X=ro+rd*t,n=(X-P)/.22,L=normalize(-X);
  float s=time*.5;vec3 m=vec3(cos(s)*n.x+sin(s)*n.y,-sin(s)*n.x+cos(s)*n.y,n.z);
  float f=fbm(m*2.6+4.),cl=smoothstep(.46,.75,fbm(m*3.+11.));
  vec3 al=mix(vec3(.03,.12,.38),vec3(.12,.30,.10),smoothstep(.44,.56,f));al=mix(al,vec3(.85),cl*.7);
  float di=max(dot(n,L),0.),rim=pow(1.-max(-dot(n,rd),0.),3.);
  col=al*(di*2.2+.05)+vec3(.25,.5,1.)*rim*(di*1.3+.12);tb=t;}}
 else{float d=length(q-rd*b);col+=vec3(.2,.45,1.)*.0012/(max(d-.2,.0)*max(d-.2,0.)+.004)*step(0.,-b)*.35;}
 float t=-ro.z/rd.z;                                                             // 軌道と尾
 if(t>0.&&t<tb){vec3 X=ro+rd*t;float d=abs(length(X.xy)-R);float px=t/(foc*res.y)*1.3/max(abs(rd.z),.25);
  float a=mod(ang-atan(X.y,X.x),2.*PI);
  col+=vec3(.35,.6,1.)*(exp(-d*d/(px*px))*.28+exp(-d*d/(px*px*9.))*1.0*exp(-a*1.3));}
 O=vec4(tone(col),1.);}
"""
# --- 水素原子の波動関数 (n,l,m) の体積描画 ---
CLOUD = HEAD + """
uniform int l,m; uniform float nq,scale,norm,gam,gain,colr,Rb,axis,nuc,stars; uniform float slab; uniform vec4 lag; uniform vec4 tr; // tr=(半径,角度,向き,強さ)
float leg(int l,int m,float c,float s){
 if(l==0)return 1.; if(l==1)return m==0?c:s;
 if(l==2)return m==0?.5*(3.*c*c-1.):(m==1?s*c:s*s);
 return m==0?.5*c*(5.*c*c-3.):(m==1?s*(5.*c*c-1.):(m==2?s*s*c:s*s*s));}
float psi(vec3 p,out float r){r=length(p)+1e-5;float rho=2.*r*scale/nq,c=p.z/r,s=sqrt(max(1.-c*c,0.));
 float rad=exp(-.5*rho)*(lag.x+rho*(lag.y+rho*(lag.z+rho*lag.w)));for(int k=0;k<l;k++)rad*=rho;return rad*leg(l,abs(m),c,s);}
void main(){vec3 rd=ray(),back=bg(rd,stars),col=vec3(0);float T=1.;
 float b=dot(ro,rd),h=b*b-dot(ro,ro)+Rb*Rb;int am=abs(m);
 float dn=length(ro-rd*b);
 if(h>0.){float t0=max(-b-sqrt(h),0.),t1=-b+sqrt(h);if(slab>0.){t0=max(t0,(slab-ro.z)/rd.z);t1=max(t0,min(t1,(-slab-ro.z)/rd.z));}
  const int N=52;float dt=(t1-t0)/float(N);
  float j=fract(52.9829189*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715))));
  for(int i=0;i<N;i++){vec3 p=ro+rd*(t0+(float(i)+j)*dt);float r,r2;float f=psi(p,r),d=f*f/norm;
   if(d>2e-4){float e=pow(d,gam)*gain*smoothstep(Rb,Rb*.8,r);float ph=float(m)*atan(p.y,p.x)+(f<0.?PI:0.);
    vec3 em=mix(vec3(1.0,.66,.32),hue(ph),colr);
    if(slab<=0.){float g=psi(p+vec3(.10,-.12,.22),r2);em*=clamp(.60+1.5*(pow(d,gam)-pow(g*g/norm,gam)),.16,1.7);}float a=1.-exp(-e*dt);col+=T*a*em;T*=1.-a;if(T<.01)break;}}}
 vec3 c2=back*mix(1.,.6,1.-T)*T+col;
 c2+=nuc*vec3(1.,.9,.75)*(.0009/(dn*dn+.0007))*mix(T,1.,.35);
 if(axis>0.){float d=segd(ro,rd,vec3(0,0,-Rb*1.0),vec3(0,0,Rb*1.0));c2+=axis*vec3(.75,.85,1.)*exp(-d*d*9000.)*mix(T,1.,.35)*.8;}
 if(tr.w>0.){for(int k=0;k<3;k++)for(int q=0;q<12;q++){float a=tr.z*(tr.y-float(q)*.042)+float(k)*2.*PI/3.;vec3 X=tr.x*vec3(cos(a),sin(a),0.);
   float w=1.-float(q)/12.;float d=length(cross(rd,X-ro));c2+=tr.w*vec3(1.)*w*w*exp(-d*d*(q==0?700.:1100.))*(q==0?1.5:.75);}}
 O=vec4(tone(c2),1.);}
"""
# --- 輪の上の波 ---
RING = HEAD + """
uniform float mw,amp,phs,gap; const float R=1.5;
float H(float a){return amp*cos(mw*a-phs);}
vec2 map(vec3 p){float a=atan(p.y,p.x);if(a<0.)a+=2.*PI;float q=length(p.xy);
 float hp=amp*mw*sin(mw*a-phs)/max(q,.4);
 float d=length(vec2(q-R,(p.z-H(a))/sqrt(1.+hp*hp)))-.075;
 float cut=1e9;
 if(gap>0.){vec3 A=vec3(R,0.,H(0.)),B=vec3(R,0.,H(2.*PI));cut=min(length(p-A),length(p-B))-.075-.03*gap;}
 float g=length(vec2(q-R,p.z))-.012;
 if(cut<d&&cut<g)return vec2(cut,2.); return g<d?vec2(g,1.):vec2(d,0.);}
vec3 nor(vec3 p){vec2 e=vec2(.002,0);return normalize(vec3(map(p+e.xyy).x-map(p-e.xyy).x,map(p+e.yxy).x-map(p-e.yxy).x,map(p+e.yyx).x-map(p-e.yyx).x));}
float march(vec3 o,vec3 d,int n,out float id){float t=0.;
 float b=dot(o,d),h=b*b-dot(o,o)+4.6;if(h<0.)return -1.;h=sqrt(h);t=max(-b-h,0.);float tm=-b+h;
 for(int i=0;i<n;i++){vec2 q=map(o+d*t);if(q.x<.0025){id=q.y;return t;}t+=q.x*.62;if(t>tm)break;}return -1.;}
vec3 shade(vec3 p,vec3 rd,float id){vec3 n=nor(p),L=normalize(vec3(.5,-.4,1.)),L2=normalize(vec3(-.6,.5,.3));
 float a=atan(p.y,p.x);if(a<0.)a+=2.*PI;vec3 al=id>1.5?vec3(1.6,1.5,1.2):(id>.5?vec3(.35,.4,.5):hue(mw*a-phs));
 float d=max(dot(n,L),0.),d2=max(dot(n,L2),0.),s=pow(max(dot(reflect(rd,n),L),0.),60.),f=pow(1.-max(-dot(n,rd),0.),4.);
 return al*(.35+.85*d+.30*d2)+vec3(1.)*s*.7+al*f*.5;}
void main(){vec3 rd=ray(),col=bg(rd,.5);float id=0.,t=march(ro,rd,80,id);
 if(t>0.)col=shade(ro+rd*t,rd,id);
 else{float tf=(-1.15-ro.z)/rd.z;if(tf>0.){vec3 p=ro+rd*tf;float r=length(p.xy);vec3 f=vec3(.020,.026,.050);
   vec3 q=reflect(rd,vec3(0,0,1));float t2=march(p,q,48,id);if(t2>0.)f+=shade(p+q*t2,q,id)*.20;
   float rg=abs(fract(r*2.)-.5);f+=vec3(.05,.08,.15)*smoothstep(.485,.5,rg)*.6;
   col=mix(col,f,exp(-r*r*.055));}}
 O=vec4(tone(col),1.);}
"""
# --- 円軌道状態の重ね合わせ (波束)。赤道面の密度 (r,φ) はテクスチャ、θ方向は sin^{2l}θ ---
PACKET = HEAD + """
uniform sampler2D den; uniform float L0,r0,r1,Rp,gain;
void main(){vec3 rd=ray(),back=bg(rd,1.),col=vec3(0);float T=1.;
 float hz=.62;float ta=(hz-ro.z)/rd.z,tb=(-hz-ro.z)/rd.z;float t0=max(min(ta,tb),0.),t1=max(ta,tb);
 float R1=r1*Rp,b=dot(ro,rd),h=b*b-dot(ro,ro)+R1*R1;
 if(h>0.&&t1>t0){h=sqrt(h);t0=max(t0,-b-h);t1=min(t1,-b+h);const int N=56;float dt=(t1-t0)/float(N);
  float j=fract(52.9829189*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715))));
  if(dt>0.)for(int i=0;i<N;i++){vec3 p=ro+rd*(t0+(float(i)+j)*dt);float r=length(p),x=(r/Rp-r0)/(r1-r0);
   if(x>0.&&x<1.){float s2=1.-p.z*p.z/(r*r);float d=texture(den,vec2(atan(p.y,p.x)/(2.*PI),x)).r*pow(max(s2,0.),L0);
    if(d>1e-3){float a=1.-exp(-d*gain*dt);col+=T*a*mix(vec3(.05,.16,.60),vec3(1.5,.85,.35),smoothstep(0.,.8,d));T*=1.-a;}}}}
 vec3 c=back*T+col;float dn=length(ro-rd*b);
 c+=vec3(1.,.75,.4)*(.0045/(dn*dn+.0025));
 float t=-ro.z/rd.z;if(t>0.){vec3 X=ro+rd*t;float d=abs(length(X.xy)-Rp),px=t/(foc*res.y)*1.3/max(abs(rd.z),.25);c+=vec3(.3,.5,.9)*exp(-d*d/(px*px))*.16;}
 O=vec4(tone(c),1.);}
"""
