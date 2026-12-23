import React from 'react';
import {useCurrentFrame} from 'remotion';
import {C, CHIP, HUESOS, R, camRec, cl, eo, figura, ganchoE, lerp, manoFija} from './puntos';
import {Cuenta, Golpe, Huesos, Lienzo, Pal, es, fontFamily, sp} from './Piezas';

export const PALABRAS = ['hola', 'adiós', 'bien', 'mañana', 'tarde', 'noche', 'gracias', 'por favor', 'perdón', 'ayuda', 'necesitar', 'entender', 'cómo', 'yo', 'tú', 'sí', 'no', 'estudiante', 'universidad', 'ingeniero'];

// 1. gancho
export const S1 = () => {
  const f = useCurrentFrame();
  return <>
    <Huesos n="gracias" t={f / 30} {...ganchoE(f)} at={-20} cI={C.am} cD={C.co} />
    <Pal t="¿Qué te" at={72} x={120} y={330} s={170} />
    <Pal t="estoy" at={84} x={120} y={505} s={170} />
    <Pal t="diciendo?" at={96} x={120} y={680} s={170} c={C.am} />
  </>;
};
// 2. título
export const S2 = () => {
  const f = useCurrentFrame();
  return <>
    <Huesos n="hola" t={f / 30} cx={1500} cy={590} e={330} />
    <Pal t="Reconocimiento de señas" at={2} x={120} y={240} w={1100} s={128} res="señas" />
    <Pal t="con aprendizaje supervisado" at={18} x={120} y={545} w={1100} s={62} c={C.gr} />
    <Pal t="Oziel Rodman Ramos Torrez" at={72} x={120} y={770} s={46} c={C.am} />
    <Pal t="Docente: MSc. Paola Alejandra Carranza Bravo" at={84} x={120} y={840} s={34} c={C.gr} peso={500} paso={2} />
  </>;
};
// 3. problema, objetivo y justificación
export const S3 = () => {
  const f = useCurrentFrame();
  const m = manoFija(), k0 = m[0] ? 0 : 21, b = m[k0]!;
  const px = (i: number) => [1330 + (m[k0 + i]![0] - b[0]) * 1050, 900 + (m[k0 + i]![1] - b[1]) * 1050];
  return <>
    <Pal t="Muchas personas hablan con señas" at={4} fin={188} x={150} y={130} w={1700} s={92} res="señas" />
    <Pal t="La mayoría no las entiende" at={84} fin={188} x={150} y={270} s={92} c={C.gr} />
    <Pal t="Objetivo" at={194} fin={382} x={150} y={110} s={48} c={C.co} />
    <Pal t="Clasificar 20 señas" at={200} fin={382} x={150} y={180} s={150} res="20" />
    {f > 214 && f < 384 ? PALABRAS.map((p, k) => {
      const [x, y] = CHIP(k), v = sp(f, 222 + k * 4, 12);
      return <div key={p} style={{position: 'absolute', left: x - 8, top: y - 22, fontSize: 48, fontWeight: 800, transform: `translateY(${(1 - v) * 40}px) scale(${v})`, transformOrigin: '0 100%', opacity: 1 - cl((f - 374) / 8)}}>{p}</div>;
    }) : null}
    <Pal t="Justificación" at={390} x={150} y={200} s={48} c={C.co} />
    <Pal t="Palabras del día a día" at={396} x={150} y={275} w={760} s={104} />
    <Pal t="Números, no imágenes" at={450} x={150} y={580} w={760} s={104} c={C.am} />
    {f > 400 ? <Lienzo o={cl((f - 404) / 12)}>
      {HUESOS.map(([a, z], i) => { const p = px(a), q = px(z); return <line key={i} x1={p[0]} y1={p[1]} x2={q[0]} y2={q[1]} stroke={C.co} strokeWidth={9} strokeLinecap="round" />; })}
      {f > 450 ? [4, 8, 12, 16, 20].map((i, k) => {
        const [x, y] = px(i), t = f - 454 - k * 7, w = Math.max(0, 1 - t / 24), Y = 250 + k * 78;
        return <g key={i}><path d={`M${x} ${y} L1630 ${Y - 12}`} stroke={C.os} strokeWidth={3} opacity={cl(t / 6) * 0.8} /><text x={1645} y={Y} fill={C.am} fontSize={40} fontWeight={800} fontFamily={fontFamily} opacity={cl(t / 6)}>{es(Math.abs(x / 1920 + w * (R[(f + i) % 250][0] - 0.5)), 2)} · {es(Math.abs(y / 1080 + w * (R[(f + i) % 250][1] - 0.5)), 2)}</text></g>;
      }) : null}
    </Lienzo> : null}
  </>;
};
// 4. recorrido
const ICONO = [
  <><rect x={-90} y={-62} width={180} height={124} rx={18} /><path d="M-20 -30 L34 0 L-20 30 Z" fill="currentColor" /></>,
  <><path d="M0 70 L-62 -8 M0 70 L-28 -70 M0 70 L6 -82 M0 70 L40 -66 M0 70 L70 -34" />{[[0, 70], [-62, -8], [-28, -70], [6, -82], [40, -66], [70, -34]].map(([x, y]) => <circle key={x} cx={x} cy={y} r={12} fill="currentColor" stroke="none" />)}</>,
  <><rect x={-90} y={-66} width={180} height={132} rx={12} /><path d="M-90 -22 H90 M-90 22 H90 M-30 -66 V66 M30 -66 V66" /></>,
  <path d="M-86 -66 H86 L22 10 V66 L-22 46 V10 Z" />,
  <>{[-50, 0, 50].map((y) => [-32, 32].map((z) => <path key={y + '' + z} d={`M-76 ${y} L0 ${z} L76 0`} strokeWidth={5} />))}{[[-76, -50], [-76, 0], [-76, 50], [0, -32], [0, 32], [76, 0]].map(([x, y]) => <circle key={x + '' + y} cx={x} cy={y} r={15} fill="currentColor" stroke="none" />)}</>,
  <><path d="M-80 -24 H-44 L0 -64 V64 L-44 24 H-80 Z" fill="currentColor" /><path d="M32 -32 Q54 0 32 32 M60 -58 Q100 0 60 58" /></>,
];
const PASOS = [['Videos', 'ASL Citizen'], ['Puntos', 'MediaPipe'], ['CSV', '101 columnas'], ['Limpieza', 'EDA'], ['Modelos', '7 probados'], ['Voz', 'en español']];
export const S4 = () => {
  const f = useCurrentFrame(), c = camRec(f);
  return <>
    <div style={{position: 'absolute', left: 960, top: 540, transform: `scale(${c.z}) translate(${-c.x}px,0)`, transformOrigin: '0 0'}}>
      {PASOS.map(([a, b], i) => {
        const v = sp(f, i * 72 - 4, 11);
        return <div key={a} style={{position: 'absolute', left: i * 950 - 450, top: -165, width: 900, textAlign: 'center'}}>
          <div style={{width: 330, height: 330, margin: '0 auto', transform: `scale(${v}) rotate(${(1 - v) * -50}deg)`, borderRadius: 999, background: i % 2 ? C.co : C.am, color: C.bg}}>
            <svg viewBox="-150 -150 300 300" width={330} height={330} fill="none" stroke="currentColor" strokeWidth={11} strokeLinejoin="round" strokeLinecap="round">{ICONO[i]}</svg>
          </div>
          <div style={{marginTop: 30, fontSize: 150, fontWeight: 800, letterSpacing: '-0.03em', lineHeight: 1, opacity: cl((f - i * 72 - 4) / 8), transform: `translateY(${(1 - v) * 60}px)`}}>{a}</div>
          <div style={{fontSize: 80, fontWeight: 500, color: C.gr, marginTop: 14, opacity: cl((f - i * 72 - 12) / 8)}}>{b}</div>
        </div>;
      })}
    </div>
    <Pal t="Este fue el camino" at={436} x={0} y={190} w={1920} a="center" s={120} />
  </>;
};
// 5. datos
export const S5 = () => {
  const f = useCurrentFrame();
  const T: [number, string, string][] = [[623, 'videos', C.am], [20, 'palabras', C.tz], [45, 'personas', C.co]];
  const G: [number, string, number, number, string][] = [[150, 'train', 295, 29, C.am], [940, 'val', 78, 5, C.tz], [1210, 'test', 250, 11, C.co]];
  return <>
    {T.map(([n, t, c], i) => <React.Fragment key={t}>
      <Golpe at={i * 72} fin={(i + 1) * 72} x={0} y={270} s={440} c={c}><Cuenta de={0} a={n} at={i * 72} d={22} /></Golpe>
      <Golpe at={i * 72 + 8} fin={(i + 1) * 72} x={0} y={735} s={96} c={C.tz}>{t}</Golpe>
    </React.Fragment>)}
    {T.map(([n, t, c], i) => f >= 216 ? <div key={t} style={{position: 'absolute', left: 150 + i * 560, top: 120, opacity: cl((f - 220 - i * 5) / 8), display: 'flex', alignItems: 'baseline', gap: 22}}>
      <span style={{fontSize: 130, fontWeight: 800, color: c, letterSpacing: '-0.04em'}}>{n}</span><span style={{fontSize: 46, fontWeight: 500, color: C.gr}}>{t}</span></div> : null)}
    {G.map(([x, t, n, g, c], i) => <React.Fragment key={t}>
      <Pal t={`${t} ${n}`} at={240 + i * 12} x={x} y={415} w={600} s={54} c={c} />
      <Pal t={`${g} personas`} at={252 + i * 12} x={x} y={800} w={600} s={40} c={C.gr} peso={500} />
    </React.Fragment>)}
    <Pal t="Ninguna persona se repite" at={312} x={150} y={910} s={60} />
  </>;
};
// 6. de video a puntos (el marco va detrás de los puntos)
export const Marco = () => {
  const v = sp(useCurrentFrame(), 4);
  return <div style={{position: 'absolute', left: 150, top: 190, width: 820, height: 720, borderRadius: 36, border: `8px solid ${C.gr}`, background: C.pa, transform: `scale(${v})`, boxSizing: 'border-box'}} />;
};
export const S6 = () => {
  const f = useCurrentFrame();
  const T: [number, string, string][] = [[30, 'fotogramas por video', C.tz], [21, 'puntos por mano', C.am], [101, 'columnas en el CSV', C.co]];
  return <>
    <div style={{position: 'absolute', left: 158, top: 198, width: 804, height: 704, overflow: 'hidden', borderRadius: 28}}><div style={{position: 'absolute', left: -158, top: -198, width: 1920, height: 1080}}><Huesos n="ayuda" t={f / 30} cx={560} cy={520} e={270} at={100} /></div></div>
    {f < 104 && f > 8 ? <div style={{position: 'absolute', left: 130, top: Math.min(900, 190 + f * 7.5), width: 860, height: 7, background: C.am, borderRadius: 9}} /> : null}
    {T.map(([n, t, c], i) => <React.Fragment key={t}>
      <Golpe at={108 + i * 108} x={1010} y={195 + i * 250} w={440} a="right" s={210} c={c}><Cuenta de={0} a={n} at={108 + i * 108} d={20} /></Golpe>
      <Pal t={t} at={118 + i * 108} x={1495} y={240 + i * 250} w={330} s={50} />
    </React.Fragment>)}
  </>;
};
// 7. limpieza
export const S7 = () => {
  const f = useCurrentFrame();
  const n = f < 180 ? lerp(0, 18690, eo(f / 36)) : f < 336 ? lerp(18690, 7317, eo((f - 180) / 70)) : lerp(7317, 623, eo((f - 336) / 40));
  return <>
    <Pal t="Limpieza" at={2} x={120} y={180} s={64} c={C.gr} />
    <Golpe at={4} x={110} y={330} w={800} a="left" s={230} c={f < 180 ? C.gr : f < 336 ? C.am : C.co}>{es(n)}</Golpe>
    <Pal t="filas, una por fotograma" at={20} fin={176} x={120} y={600} w={700} s={72} />
    <Pal t="Fuera los fotogramas sin mano" at={180} fin={334} x={120} y={600} w={700} s={72} />
    <Pal t="Una fila por video" at={342} x={120} y={600} w={700} s={72} />
  </>;
};
// 8. movimiento
export const S8 = () => {
  const f = useCurrentFrame();
  return <>
    <Huesos n="ayuda" t={f / 30} cx={960} cy={640} e={320} fin={168} />
    <Pal t="Una seña es movimiento" at={4} fin={166} x={0} y={50} w={1920} a="center" s={110} res="movimiento" />
    {[0, 0.45, 1].map((q, g) => <React.Fragment key={g}>
      <Huesos n="ayuda" t={q} cx={400 + g * 560} cy={500} e={220} fijo at={190 + g * 14} />
      <Golpe at={204 + g * 36} x={150 + g * 560} y={80} w={500} s={84} c={[C.am, C.tz, C.co][g]}>{['inicio', 'medio', 'final'][g]}</Golpe>
    </React.Fragment>)}
    <div style={{position: 'absolute', left: 0, top: 800, width: 1920, height: 300, background: C.bg, opacity: cl((f - 350) / 10)}} />
    <Golpe at={360} x={460} y={835} w={300} a="right" s={190}><Cuenta de={0} a={65} at={360} d={24} /></Golpe>
    <Pal t="columnas por video" at={370} x={800} y={890} w={900} s={84} />
  </>;
};
