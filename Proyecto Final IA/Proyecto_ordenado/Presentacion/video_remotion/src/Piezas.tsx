import React from 'react';
import {AbsoluteFill, Easing, Sequence, spring, useCurrentFrame} from 'remotion';
import {loadFont} from '@remotion/google-fonts/BricolageGrotesque';
import {C, DUR, HUESOS, INI, SEG, cl, eo, figura, lerp} from './puntos';

export const {fontFamily} = loadFont('normal', {weights: ['500', '800'], subsets: ['latin']});
export const es = (n: number, d = 0) => { const [a, b] = n.toFixed(d).split('.'); return a.replace(/\B(?=(\d{3})+(?!\d))/g, '.') + (b ? ',' + b : ''); };
export const sp = (f: number, at: number, damping = 13, stiffness = 170) => spring({frame: f - at, fps: 30, config: {damping, stiffness, mass: 0.7}});

type Al = 'left' | 'center' | 'right';
// palabras que suben una por una
export const Pal: React.FC<{t: string; at?: number; x: number; y: number; w?: number; s?: number; c?: string; a?: Al; paso?: number; fin?: number; peso?: number; res?: string}> = ({t, at = 0, x, y, w = 1700, s = 90, c = C.tz, a = 'left', paso = 4, fin, peso = 800, res}) => {
  const f = useCurrentFrame();
  if (f < at || (fin && f > fin)) return null;
  const q = fin ? cl((f - fin + 8) / 8) : 0;
  return (
    <div style={{position: 'absolute', left: x, top: y, width: w, fontSize: s, lineHeight: 1.08, fontWeight: peso, color: c, textAlign: a, letterSpacing: s > 60 ? '-0.025em' : 0, opacity: 1 - q, transform: `translateY(${-q * 40}px)`}}>
      {t.split(' ').map((p, i) => {
        const v = sp(f, at + i * paso);
        return (
          <React.Fragment key={i}>
            <span style={{display: 'inline-block', overflow: 'hidden', verticalAlign: 'top', padding: '0.06em 0.06em 0.2em', margin: '-0.06em -0.06em -0.2em'}}>
              <span style={{display: 'inline-block', transform: `translateY(${(1 - v) * 125}%) rotate(${(1 - v) * 7}deg)`, transformOrigin: '0 100%', color: res && p.includes(res) ? C.am : undefined}}>{p}</span>
            </span>{' '}
          </React.Fragment>
        );
      })}
    </div>
  );
};
// número o palabra que entra con golpe
export const Golpe: React.FC<{at: number; fin?: number; x: number; y: number; s: number; c?: string; w?: number; a?: Al; children: React.ReactNode}> = ({at, fin, x, y, s, c = C.am, w = 1920, a = 'center', children}) => {
  const f = useCurrentFrame();
  if (f < at || (fin && f >= fin)) return null;
  const v = sp(f, at, 11, 220);
  return <div style={{position: 'absolute', left: x, top: y, width: w, textAlign: a, fontSize: s, lineHeight: 1, fontWeight: 800, letterSpacing: '-0.04em', color: c, fontVariantNumeric: 'tabular-nums', whiteSpace: 'nowrap', opacity: cl((f - at + 1) / 3), transform: `scale(${lerp(1.7, 1, v)})`, transformOrigin: a === 'left' ? '0 50%' : a === 'right' ? '100% 50%' : '50% 50%'}}>{children}</div>;
};
export const Lienzo: React.FC<{children: React.ReactNode; o?: number}> = ({children, o = 1}) => <svg width={1920} height={1080} style={{position: 'absolute', inset: 0, opacity: o}}>{children}</svg>;
export const Cuenta: React.FC<{de: number; a: number; at: number; d?: number; dec?: number}> = ({de, a, at, d = 40, dec = 0}) => <>{es(lerp(de, a, eo((useCurrentFrame() - at) / d)), dec)}</>;

// huesos de la mano y del cuerpo
export const Huesos: React.FC<{n: string; t: number; cx: number; cy: number; e: number; fijo?: boolean; at?: number; cI?: string; cD?: string; fin?: number}> = ({n, t, cx, cy, e, fijo, at = 12, cI = C.co, cD = C.am, fin = 1e9}) => {
  const f = useCurrentFrame(), o = Math.min(cl((f - at) / 14), cl((fin - f) / 6));
  if (o <= 0) return null;
  const g = figura(n, t, cx, cy, e, fijo);
  return (
    <Lienzo o={o}>
      <g strokeLinecap="round">
        <g stroke={C.os} strokeWidth={e / 46} fill="none" opacity={0.75}>
          <ellipse cx={g.c[0][0]} cy={g.c[0][1]} rx={e * 0.3} ry={e * 0.4} />
          {SEG.map(([a, b]) => <line key={a + '-' + b} x1={g.c[a][0]} y1={g.c[a][1]} x2={g.c[b][0]} y2={g.c[b][1]} />)}
        </g>
        {[0, 21].map((k) => HUESOS.map(([a, b], i) => {
          const p = g.m[k + a], q = g.m[k + b];
          return p && q ? <line key={k + '.' + i} x1={p[0]} y1={p[1]} x2={q[0]} y2={q[1]} stroke={k ? cD : cI} strokeWidth={e / 48} /> : null;
        }))}
      </g>
    </Lienzo>
  );
};
const Salida: React.FC<{d: number; ult: boolean; children: React.ReactNode}> = ({d, ult, children}) => {
  const f = useCurrentFrame(), q = ult ? 0 : Easing.in(Easing.cubic)(cl((f - d + 11) / 10));
  return <AbsoluteFill style={{opacity: 1 - q, transform: `translateX(${-q * 160}px)`}}>{children}</AbsoluteFill>;
};
export const Escena: React.FC<{k: number; children: React.ReactNode}> = ({k, children}) => (
  <Sequence from={INI[k]} durationInFrames={DUR[k] + (k === 16 ? 90 : 0)} layout="none"><Salida d={DUR[k]} ult={k === 16}>{children}</Salida></Sequence>
);
