"""ラスタ描画エンジン: 発光する線分 (残像つき)、立体、波の面、床の格子、にじみ (bloom)。"""
import numpy as np, moderngl
W, H = 1920, 1080; SW, SH = 1600, 900      # 出力と内部解像度
ctx = moderngl.create_standalone_context(backend="egl", libgl="libGL.so.1", libegl="libEGL.so.1")
FOG = "uniform float uF;vec3 bg(){return vec3(.006,.008,.018);}float fog(float d){return exp(-d*d/(uF*uF));}"
def P(v, f): return ctx.program(vertex_shader="#version 330\n"+v, fragment_shader="#version 330\n"+f)
seg = P("""uniform mat4 V0,V1;uniform float foc;uniform vec2 res;in vec2 q;in vec3 a,b;in vec4 col;in float w0;out vec2 u;out float len;out vec4 c;out float dist;
void main(){float w=abs(w0);vec4 A=(w0<0.?V1:V0)*vec4(a,1),B=V1*vec4(b,1);float n=.05;c=col;gl_Position=vec4(2,2,2,1);u=vec2(0);len=0.;dist=0.;if(A.w<n&&B.w<n)return;
 if(A.w<n)A=mix(A,B,(n-A.w)/(B.w-A.w));if(B.w<n)B=mix(B,A,(n-B.w)/(A.w-B.w));
 vec2 s=A.xy/A.w*res*.5,t=B.xy/B.w*res*.5;vec2 d=t-s;float l=length(d);d=l>1e-3?d/l:vec2(1,0);vec2 m=vec2(-d.y,d.x);
 float r0=w*foc*res.y*.5/A.w,r1=w*foc*res.y*.5/B.w,r=mix(r0,r1,step(0.,q.x)),g=max(r,1.1);c.a*=min(1.,r/1.1);r=min(g,140.)*2.6;c.a*=min(1.,45./max(g,1.));
 vec2 p=(q.x<0.?s-d*r:t+d*r)+m*q.y*r;vec4 C=q.x<0.?A:B;gl_Position=vec4(p/(res*.5)*C.w,C.z-.0006*C.w,C.w);u=vec2(q.x<0.?-r:l+r,q.y*r)/(r/2.6);len=l/(r/2.6);c.a/=1.+.12*len;dist=C.w;u*=1.;}""",
FOG+"""in vec2 u;in float len;in vec4 c;in float dist;out vec4 o;void main(){float x=u.x<0.?u.x:max(0.,u.x-len);float d=x*x+u.y*u.y;float g=exp(-d*2.2)+.16*exp(-d*.55);o=vec4(c.rgb*c.a*g*fog(dist),0);}""")
mesh = P("uniform mat4 V1,M;in vec3 p,n;out vec3 x,N;void main(){vec4 q=M*vec4(p,1);x=q.xyz;N=mat3(M)*n;gl_Position=V1*q;}",
FOG+"""uniform vec3 eye,base,rim;uniform float alpha,emi,ref;in vec3 x,N;out vec4 o;void main(){vec3 n=normalize(N),v=normalize(eye-x);if(dot(n,v)<0.)n=-n;vec3 l=normalize(vec3(-.4,-.55,.8)),h=normalize(l+v);
 float d=max(dot(n,l),0.),s=pow(max(dot(n,h),0.),40.),f=pow(1.-max(dot(n,v),0.),3.),k=max(dot(n,normalize(v+vec3(0,0,.4))),0.);
 vec3 r=reflect(-v,n);float env=smoothstep(.05,.0,abs(r.z-.25))*.5+smoothstep(.0,.9,r.z)*.12;
 vec3 c=base*(.10+.55*d+.25*k)+vec3(.8,.9,1)*s*.5+rim*(f*.9+env*ref)+base*emi;o=vec4(mix(bg(),c,fog(length(eye-x))),alpha);}""")
grid = P("uniform mat4 V1;uniform float z;uniform vec2 c;in vec2 q;out vec3 x;void main(){x=vec3(c+q*160.,z);gl_Position=V1*vec4(x,1);}",
FOG+"""uniform vec3 eye,col;uniform float bright;uniform vec2 mv;in vec3 x;out vec4 o;float ln(vec2 p,float w,vec2 m){vec2 f=fwidth(p)*1.3+m,g=abs(fract(p-.5)-.5);vec2 a=smoothstep(f+w,vec2(w),g)*min(vec2(1),.08/f+w)*(w*2.+f-m)/(w*2.+f);return max(a.x,a.y);}
void main(){float d=length(eye-x);float k=ln(x.xy/2.,.006,mv/2.)*.7+ln(x.xy/10.,.004,mv/10.);o=vec4((bg()*.6+col*k*bright)*fog(d),1);}""")
wave = P("""uniform mat4 V1;uniform float K,SIG,A,h,yc,wy,on;in vec2 q;out vec3 x;out float amp;
vec2 cx(vec2 a,vec2 b){return vec2(a.x*b.x-a.y*b.y,a.x*b.y+a.y*b.x);}
vec2 psi(vec2 r){if(r.y<0.){return vec2(.62*exp(-r.x*r.x/8.),0);}float t=r.y/(2.*K*SIG*SIG),m=1.+t*t,s=4.*SIG*SIG*m;vec2 z=vec2(cos(-.5*atan(t)),sin(-.5*atan(t)))/pow(m,.25);vec2 S=vec2(0);
 for(int i=-1;i<2;i+=2){float e=r.x-float(i)*A,g=exp(-e*e/s),ph=t*e*e/s;S+=g*vec2(cos(ph),sin(ph));}return cx(z,S);}
void main(){float w=exp(-(q.y-yc)*(q.y-yc)/(4.*wy*wy));amp=length(psi(q))*w*on;x=vec3(q,h*amp);gl_Position=V1*vec4(x+vec3(0,0,-.55),1);}""",
FOG+"""uniform vec3 eye;uniform float K,SIG,A,om,yc,wy,on,mono;in vec3 x;in float amp;out vec4 o;
vec2 cx(vec2 a,vec2 b){return vec2(a.x*b.x-a.y*b.y,a.x*b.y+a.y*b.x);}
vec2 psi(vec2 r){if(r.y<0.){return vec2(.62*exp(-r.x*r.x/8.),0);}float t=r.y/(2.*K*SIG*SIG),m=1.+t*t,s=4.*SIG*SIG*m;vec2 z=vec2(cos(-.5*atan(t)),sin(-.5*atan(t)))/pow(m,.25);vec2 S=vec2(0);
 for(int i=-1;i<2;i+=2){float e=r.x-float(i)*A,g=exp(-e*e/s),ph=t*e*e/s;S+=g*vec2(cos(ph),sin(ph));}return cx(z,S);}
void main(){vec2 s=psi(x.xy);float w=exp(-(x.y-yc)*(x.y-yc)/(4.*wy*wy))*on,a=length(s)*w;if(a<.012)discard;float ph=K*x.y-om,af=clamp(1.6-fwidth(ph)*.55,0.,1.);
 float k=.5+.5*cos(ph+(a>1e-5?atan(s.y,s.x):0.));k=mix(.5,k,af);vec3 c=mix(vec3(.02,.10,.55),vec3(.55,1.05,1.15),k*k*(3.-2.*k));
 vec3 n=normalize(cross(dFdx(x),dFdy(x)));vec3 v=normalize(eye-x-vec3(0,0,-.55));if(dot(n,v)<0.)n=-n;float d=.35+.65*max(dot(n,normalize(vec3(-.5,-.3,.8))),0.),sp=pow(max(dot(n,normalize(v+vec3(-.5,-.3,.8))),0.),30.);
 c=c*d*(.12+1.5*a)+sp*.35*a;o=vec4(c*fog(length(eye-x)),smoothstep(.012,.12,a));}""")
QV = "in vec2 q;out vec2 u;void main(){u=q*.5+.5;gl_Position=vec4(q,0,1);}"
down = P(QV, "uniform sampler2D t;uniform float th;in vec2 u;out vec4 o;void main(){vec2 p=1./vec2(textureSize(t,0));vec3 c=vec3(0);for(int i=-1;i<2;i+=2)for(int j=-1;j<2;j+=2)c+=min(texture(t,u+p*vec2(i,j)).rgb,vec3(8));c*=.25;float l=max(c.r,max(c.g,c.b));o=vec4(c*smoothstep(th,th+.5,l),1);}")
blur = P(QV, "uniform sampler2D t;uniform vec2 d;in vec2 u;out vec4 o;void main(){vec3 c=vec3(0);float s=0.;for(int i=-7;i<8;i++){float w=exp(-float(i*i)/18.);c+=w*texture(t,u+d*float(i)).rgb;s+=w;}o=vec4(c/s,1);}")
post = P(QV, """uniform sampler2D t,b1,b2;uniform float rush,flash,dim;in vec2 u;out vec4 o;void main(){vec2 c=u-.5;vec3 s;float k=rush*.010*dot(c,c)*2.;
 s.r=texture(t,u-c*k).r;s.g=texture(t,u).g;s.b=texture(t,u+c*k).b;s+=texture(b1,u).rgb*.55+texture(b2,u).rgb*.75;s*=1.-.75*dot(c,c);s=s*dim+flash;s*=1.15;s=s*(2.51*s+.03)/(s*(2.43*s+.59)+.14);o=vec4(pow(clamp(s,0.,1.),vec3(1./2.2)),1);}""")
acc = P(QV, "uniform sampler2D t;uniform float k;in vec2 u;out vec4 o;void main(){o=vec4(texture(t,u).rgb*k,1);}")
Q = ctx.buffer(np.array([-1, -1, 1, -1, -1, 1, 1, 1], "f4").tobytes())
ms = ctx.framebuffer([ctx.renderbuffer((SW, SH), 4, samples=4, dtype="f2")], ctx.depth_renderbuffer((SW, SH), samples=4))
def tex(w, h): t = ctx.texture((w, h), 4, dtype="f2"); t.repeat_x = t.repeat_y = False; return t, ctx.framebuffer([t])
T0, F0 = tex(SW, SH); TA, FA = tex(SW, SH); B = [tex(SW//4, SH//4) for _ in range(2)]+[tex(SW//16, SH//16) for _ in range(2)]
OUT = ctx.simple_framebuffer((W, H), 3); QA = {p: ctx.vertex_array(p, [(Q, "2f", "q")]) for p in (down, blur, post, acc, grid)}
MAXS = 30000; IB = ctx.buffer(reserve=MAXS*44, dynamic=True); SA = ctx.vertex_array(seg, [(Q, "2f", "q"), (IB, "3f 3f 4f 1f/i", "a", "b", "col", "w0")])
_x, _y = np.meshgrid(np.linspace(-6, 6, 300), np.r_[np.linspace(-9, 0, 90), np.linspace(1e-3, 2, 130), np.linspace(2.02, 12, 260)]); _n, _m = _x.shape
_i = np.arange(_n*_m).reshape(_n, _m); _t = np.concatenate([np.stack([_i[:-1, :-1], _i[:-1, 1:], _i[1:, :-1]], -1).reshape(-1, 3), np.stack([_i[1:, 1:], _i[1:, :-1], _i[:-1, 1:]], -1).reshape(-1, 3)])
WA = ctx.vertex_array(wave, [(ctx.buffer(np.stack([_x, _y], -1).astype("f4").tobytes()), "2f", "q")], ctx.buffer(_t.astype("i4").tobytes()))


# ---- 形 ----
class Mesh:
    def __init__(s, tri, nor=None):  # tri: (n,3,3)
        tri = np.asarray(tri, "f4"); n = np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0]); n /= np.linalg.norm(n, axis=1)[:, None]+1e-9
        s.va = ctx.vertex_array(mesh, [(ctx.buffer(np.concatenate([tri, np.repeat(n[:, None], 3, 1) if nor is None else nor], 2).astype("f4").tobytes()), "3f 3f", "p", "n")])
def prism(poly, y0, y1):
    """xz 平面の凸多角形を y 方向に押し出す。(立体, 稜線)"""
    p = np.asarray(poly, float); a, b = np.c_[p[:, 0], 0*p[:, 0]+y0, p[:, 1]], np.c_[p[:, 0], 0*p[:, 0]+y1, p[:, 1]]; n = len(p); t = []
    for i in range(n):
        j = (i+1) % n; t += [(a[i], a[j], b[i]), (b[j], b[i], a[j])]
        if 0 < i < n-1: t += [(a[0], a[i], a[i+1]), (b[0], b[i], b[i+1])]
    return Mesh(t), np.array([(q[i], q[(i+1) % n]) for q in (a, b) for i in range(n)]+[(a[i], b[i]) for i in range(n)])
def box(x0, x1, y0, y1, z0, z1): return prism([(x0, z0), (x1, z0), (x1, z1), (x0, z1)], y0, y1)
def lathe(prof, n=20, raw=False):
    a = np.linspace(0, 2*np.pi, n+1); r = [np.c_[q*np.cos(a), q*np.sin(a), 0*a+z] for q, z in prof]; t = []
    for u, v in zip(r, r[1:]):
        for i in range(n): t += [(u[i], u[i+1], v[i]), (v[i+1], v[i], u[i+1])]
    return t if raw else Mesh(t)
_b = np.array(lathe([(np.sin(t), -np.cos(t)) for t in np.linspace(0, np.pi, 21)], 36, True), 'f4'); BALL = Mesh(_b, _b); ARROW = lathe([(1e-4, -1), (.13, -1), (.13, .35), (.36, .35), (1e-4, 1)], 40)
def place(pos, ax=(0, 0, 1), s=1.):
    z = np.array(ax, float); z /= np.linalg.norm(z); x = np.cross([0, 1, 0] if abs(z[1]) < .9 else [1, 0, 0], z); x /= np.linalg.norm(x); M = np.eye(4); M[:3, :3] = np.c_[x, np.cross(z, x), z]*s; M[:3, 3] = pos; return M


def view(eye, tgt, up, fov):
    f = np.array(tgt, float)-eye; f /= np.linalg.norm(f); r = np.cross(f, up); r /= np.linalg.norm(r); u = np.cross(r, f); foc = 1/np.tan(np.radians(fov)/2); n, fa = .05, 400.
    V = np.eye(4); V[:3, :3] = [r, u, -f]; V[:3, 3] = -V[:3, :3]@np.array(eye, float); A = np.zeros((4, 4)); A[0, 0], A[1, 1], A[2, 2], A[2, 3], A[3, 2] = foc*H/W, foc, -(fa+n)/(fa-n), -2*fa*n/(fa-n), -1; return A@V, foc


class Scene:
    """線の太さ w が負なら、止まっている線 (残像をつけない)。1コマ分の部品。mesh: (Mesh, 行列, 色, 縁の色, 不透明度, 発光, 映り込み), seg: 線分の配列"""
    def __init__(s): s.m, s.s, s.wave, s.grid = [], [], None, (-2.6, (.10, .32, .75), .8); s.fog, s.rush, s.flash, s.dim = 60., 0., 0., 1.
    def mesh(s, m, M=None, base=(.10, .12, .17), rim=(.25, .45, .9), alpha=1., emi=0., ref=1.): s.m.append((m, np.eye(4) if M is None else M, base, rim, alpha, emi, ref))
    def seg(s, a, b, col, i=1., w=.03):
        a, b = np.atleast_2d(a), np.atleast_2d(b); n = max(len(a), len(b)); c = np.broadcast_to(np.atleast_2d(col), (n, 3))
        s.s.append(np.c_[np.broadcast_to(a, (n, 3)), np.broadcast_to(b, (n, 3)), c, np.broadcast_to(i, n), np.broadcast_to(w, n)])
    def edges(s, e, col=(.2, .5, 1.), i=.8, w=.012, M=None):
        if M is not None: e = e@M[:3, :3].T+M[:3, 3]
        s.seg(e[:, 0], e[:, 1], col, i, -w)


def render(make, cam, t, sh):
    """make(t)->Scene, cam(t)->(eye, target, up, fov)。sh: シャッターが開いている時間"""
    def mv(a, b): (e0, t0, *_), (e1, t1, *_) = a, b; d0, d1 = np.subtract(t0, e0), np.subtract(t1, e1); return np.linalg.norm(np.subtract(e1, e0))/3+np.linalg.norm(d1/np.linalg.norm(d1)-d0/np.linalg.norm(d0))
    n = int(np.clip(np.ceil(mv(cam(t-sh), cam(t))*45), 1, 7)); FA.clear()
    for k in range(n):
        t1 = t-sh*(1-(k+1)/n); t0 = t1-sh/n; S = make(t1); c1 = cam(t1); V0, _ = view(*cam(t0)); V1, foc = view(*c1); ms.use(); ctx.viewport = (0, 0, SW, SH); ms.clear(.006, .008, .018, 1, depth=1.)
        b = lambda m: m.T.astype("f4").tobytes(); eye = tuple(map(float, c1[0])); ctx.enable(moderngl.DEPTH_TEST); ctx.disable(moderngl.BLEND)
        for p in (seg, mesh, grid, wave): p["V1"].write(b(V1)); p["uF"].value = S.fog
        for p in (mesh, grid, wave): p["eye"].value = eye
        if S.grid: grid["z"].value, grid["col"].value, grid["bright"].value = S.grid; grid["c"].value = eye[:2]; grid["mv"].value = tuple(map(float, np.abs(np.subtract(c1[0], cam(t0)[0]))[:2]*.6)); QA[grid].render(moderngl.TRIANGLE_STRIP)
        ctx.enable(moderngl.BLEND); ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
        for m, M, base, rim, al, emi, ref in sorted(S.m, key=lambda q: -q[4]):
            mesh["M"].write(b(M)); mesh["base"].value, mesh["rim"].value, mesh["alpha"].value, mesh["emi"].value, mesh["ref"].value = tuple(base), tuple(rim), al, emi, ref; ms.depth_mask = al > .99; m.va.render()
        ms.depth_mask = True
        if S.wave:
            for q, v in S.wave.items():
                if q in wave: wave[q].value = v
            WA.render()
        if S.s:
            d = np.concatenate(S.s).astype("f4")[:MAXS]; IB.orphan(); IB.write(d.tobytes()); seg["V0"].write(b(V0)); seg["foc"].value = foc; seg["res"].value = (SW, SH); ctx.blend_func = moderngl.ONE, moderngl.ONE; ms.depth_mask = False; SA.render(moderngl.TRIANGLE_STRIP, instances=len(d)); ms.depth_mask = True
        ctx.copy_framebuffer(F0, ms); ctx.disable(moderngl.DEPTH_TEST); ctx.enable(moderngl.BLEND); ctx.blend_func = moderngl.ONE, moderngl.ONE; FA.use(); T0.use(0); acc["k"].value = 1/n; QA[acc].render(moderngl.TRIANGLE_STRIP); ctx.disable(moderngl.BLEND)
    def ps(p, f, src, **u):
        f.use(); ctx.viewport = (0, 0, *f.size); src.use(0); p["t"].value = 0
        for q, v in u.items(): p[q].value = v
        QA[p].render(moderngl.TRIANGLE_STRIP)
    ps(down, B[0][1], TA, th=.55)
    for _ in range(1): ps(blur, B[1][1], B[0][0], d=(4/SW, 0)); ps(blur, B[0][1], B[1][0], d=(0, 4/SH))
    ps(down, B[2][1], B[0][0], th=-.5); ps(blur, B[3][1], B[2][0], d=(16/SW, 0)); ps(blur, B[2][1], B[3][0], d=(0, 16/SH))
    B[0][0].use(1); B[2][0].use(2); post["b1"].value, post["b2"].value = 1, 2; ps(post, OUT, TA, rush=S.rush, flash=S.flash, dim=S.dim)
    return np.frombuffer(OUT.read(components=3), "u1").reshape(H, W, 3)[::-1], view(*c1)[0]
