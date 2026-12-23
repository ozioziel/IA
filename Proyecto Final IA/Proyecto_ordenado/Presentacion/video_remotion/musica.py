# Musica propia, hecha con numpy. 100 BPM: 1 compas = 2.4 s = 72 fotogramas a 30 fps
import sys,numpy as np,wave
from scipy.signal import butter,sosfilt,fftconvolve
sr=44100;B=.6;C=4*B
DUR=[5,4,8,7,6,7,7,7,8,7,7,8,7,6,5,5,4]   # compases por escena
INI=np.cumsum([0]+DUR);N=INI[-1];L=int((N*C+3)*sr);rng=np.random.default_rng(4)
def filt(x,f,t='low',o=2): return sosfilt(butter(o,f,t,fs=sr,output='sos'),x)
hz=lambda m:440*2**((m-69)/12)
bus={k:np.zeros((L,2)) for k in('kick','bat','bajo','pad','pluck','fx')}
def pon(b,t,x,g=1,pan=0):
    i=int(t*sr)
    if i<0: x=x[-i:];i=0
    n=min(len(x),L-i)
    if n>0: bus[b][i:i+n,0]+=x[:n]*g*np.cos((pan+1)*np.pi/4)*1.2;bus[b][i:i+n,1]+=x[:n]*g*np.sin((pan+1)*np.pi/4)*1.2
T=lambda d:np.arange(int(d*sr))/sr
def kick():
    t=T(.35);return np.sin(2*np.pi*(48*t+26*(1-np.exp(-t*32))/ .9))*np.exp(-t*9)
def palma():
    t=T(.22);x=filt(rng.normal(size=len(t)),[900,5200],'band');e=np.exp(-t*24)+.6*np.exp(-np.maximum(t-.012,0)*60)*(t>.012);return x*e
def hat(d=.05): 
    t=T(d*3);return filt(rng.normal(size=len(t)),7000,'high')*np.exp(-t/d*2.2)
def pluck(m,d=.7):
    t=T(d);f=hz(m);return (np.sin(2*np.pi*f*t+1.6*np.exp(-t*14)*np.sin(2*np.pi*f*2*t))+.3*np.sin(4*np.pi*f*t)*np.exp(-t*8))*np.exp(-t*5.5)*np.minimum(t*400,1)
def bajo(m,d):
    t=T(d);f=hz(m);x=np.sin(2*np.pi*f*t)+.35*np.sin(4*np.pi*f*t)+.12*np.sin(6*np.pi*f*t);return np.tanh(x*1.2)*np.minimum(t*200,1)*np.minimum((d-t)*40,1)
def pad(ac,d):
    t=T(d);x=0
    for m in ac:
        for dt in(-.06,0,.07): 
            f=hz(m+dt);x=x+sum(np.sin(2*np.pi*f*k*t+rng.random()*6)/k**1.6 for k in range(1,6))
    return filt(x,1500)*np.minimum(t/.5,1)*np.minimum((d-t)/.5,1)
def whoosh(d=.7):
    t=T(d);x=rng.normal(size=len(t));lo=filt(x,900);hi=filt(x,[900,5000],'band');u=t/d;return (lo*(1-u)+hi*u)*np.sin(np.pi*u**1.8)**2
def golpe():
    t=T(1.6);return np.sin(2*np.pi*(38*t+30*(1-np.exp(-t*18))/1.5))*np.exp(-t*3)+.25*filt(rng.normal(size=len(t)),2500)*np.exp(-t*9)
def subida(d):
    t=T(d);u=t/d;return filt(rng.normal(size=len(t)),3000,'high')*u**2.5+.35*np.sin(2*np.pi*(180*t+260*t*t/d))*u**3
AC=[[53,57,60,64],[48,55,60,64],[57,60,64,67],[55,59,62,67]];BJ=[41,36,45,43]
MEL=[[72,None,76,None,79,None,76,72],[71,None,76,None,79,83,None,79],[76,None,72,None,81,None,79,76],[74,None,79,None,83,None,79,74]]
def esc(c): return int(np.searchsorted(INI,c,'right')-1)
CAL={0,14,15}                              # escenas tranquilas
for c in range(N):
    e=esc(c);k=(c)%4;t0=c*C;cal=e in CAL;fin=e==16;energia=.6 if cal else 1
    pon('pad',t0,pad(AC[k],C+.4),.05 if not cal else .065)
    arm=[60,64,67,72]
    for s in range(8):
        m=MEL[k][s]
        if m and (e!=0 or s%4==0 or c>=2): pon('pluck',t0+s*B/2,pluck(m if (e//2)%2==0 else m-12+(12 if s%2==0 else 0)),.16*energia,.35*(-1)**s)
        if e in(9,10,12) : pon('pluck',t0+s*B/2+B/4,pluck(AC[k][s%4]+12,.3),.07,-.5*(-1)**s)
    if e>=1:
        for s,d in((0,.5),(3,.25),(4,.5),(6,.25)) if not cal else ((0,1.6),): pon('bajo',t0+s*B/2,bajo(BJ[k],d),.26*energia)
    if e>=1 and not cal:
        for b in((0,1,2,3) if not fin or c<N-1 else (0,)): pon('kick',t0+b*B,kick(),.62)
        for b in(1,3): pon('bat',t0+b*B,palma(),.16)
        for s in range(16 if e in(9,10,12) else 8):
            q=16 if e in(9,10,12) else 8;pon('bat',t0+s*C/q+(.012 if s%2 else 0),hat(.03 if s%2==0 else .06),.05 if s%2 else .032,.3)
    elif cal and e: 
        for s in range(8): pon('bat',t0+s*B/2,hat(.03),.022,.3)
for i,c in enumerate(INI[1:-1]):
    pon('fx',c*C-.55,whoosh(),.22,-.3 if i%2 else .3);pon('fx',c*C,golpe(),.2)
pon('fx',INI[1]*C-2.4,subida(2.4),.12);pon('fx',INI[12]*C-2.4,subida(2.4),.1)
pon('fx',INI[1]*C,golpe(),.35)
t=.5
pon('fx',.1,golpe(),.3)
for i in range(30): pon('fx',INI[12]*C+1.2+i*.2,pluck(84+(i%12),.12),.04,.5*np.sin(i))   # puntos que se cuentan
pon('fx',INI[12]*C+7.2,golpe(),.45)
for m in(72,76,79,84): pon('pluck',N*C,pluck(m,2.5),.2)
pon('bajo',N*C,bajo(36,2.5)*np.exp(-T(2.5)*1.5),.35)
# reverb y compresion lateral con el bombo
ir=rng.normal(size=(int(1.6*sr),2))*np.exp(-T(1.6)*4)[:,None];ir=filt(ir.T,3500).T;ir/=np.sqrt((ir**2).sum(0))
env=np.ones(L)
for c in range(N):
    if esc(c)>=1 and esc(c) not in CAL:
        for b in range(4):
            i=int((c*C+b*B)*sr);n=int(.34*sr);env[i:i+n]=np.minimum(env[i:i+n],.35+.65*np.linspace(0,1,n)**.8)
mix=np.zeros((L,2))
for k,g in dict(kick=1,bat=1,bajo=1,pad=1,pluck=1,fx=1).items():
    x=bus[k]*(env[:,None] if k in('pad','bajo','pluck') else 1);mix+=x*g
    if k in('pluck','pad','fx','bat'): mix+=np.stack([fftconvolve(x[:,j],ir[:,j])[:L] for j in(0,1)],1)*{'pluck':.35,'pad':.2,'fx':.25,'bat':.12}[k]
mix=filt(mix.T,32,'high').T
u=np.ones(L);i=int(N*C*sr);u[i:]=np.linspace(1,0,L-i)**1.2;mix*=u[:,None]
mix=np.tanh(mix/np.percentile(abs(mix),99.9)*.9)*.62
print('rms dB',20*np.log10(np.sqrt((mix**2).mean())),'pico',abs(mix).max(),'seg',L/sr)
for i,c in enumerate(INI[:-1]):
    z=mix[int(c*C*sr):int((c+DUR[i])*C*sr)];print(i+1,round(20*np.log10(np.sqrt((z**2).mean())),1),end=' | ')
w=wave.open(sys.argv[1],'wb');w.setnchannels(2);w.setsampwidth(2);w.setframerate(sr);w.writeframes((mix*32767).astype('<i2').tobytes());w.close()
