import React from 'react';
import {Easing, useCurrentFrame} from 'remotion';
import {C, MODELOS, R, cl, curva, eo, lerp, neurona, nodo} from './puntos';
import {Cuenta, Golpe, Huesos, Lienzo, Pal, es, fontFamily, sp} from './Piezas';
import {PALABRAS} from './EscenasA';

// 9. los mejores modelos
export const S9 = () => {
  const f = useCurrentFrame();
  const M: [string, string, number][] = [['Regresión logística', 'Suma con pesos y traza una frontera', 85.9], ['KNN', 'Mira los 3 videos más parecidos', 82.1], ['Random Forest', '200 árboles que votan', 83.3], ['Red neuronal', 'Neuronas que corrigen sus pesos', 88.5]];
  const s = (w: number) => (w === 1 ? 72 : 88), g = eo((f - 34) / 22);
  return <>
    {M.map(([n, t, v], i) => {
      const a = i * 144, b = i < 3 ? a + 142 : undefined;
      return <React.Fragment key={n}>
        <Pal t={n} at={a + 4} fin={b} x={120} y={250} w={760} s={128} c={i === 3 ? C.am : C.tz} />
        <Pal t={t} at={a + 18} fin={b} x={120} y={545} w={640} s={50} c={C.gr} peso={500} paso={2} />
        <Golpe at={a + 50} fin={b} x={120} y={710} w={800} a="left" s={150} c={i === 3 ? C.am : C.tz}><Cuenta de={50} a={v} at={a + 50} d={22} dec={1} />%</Golpe>
      </React.Fragment>;
    })}
    <div style={{position: 'absolute', left: 122, top: 885, fontSize: 34, color: C.gr, opacity: cl((f - 60) / 10)}}>accuracy en val</div>
    {f > 34 && f < 142 ? <Lienzo><line x1={lerp(1340, 1120, g)} y1={lerp(540, 920, g)} x2={lerp(1340, 1560, g)} y2={lerp(540, 160, g)} stroke={C.tz} strokeWidth={10} strokeLinecap="round" /></Lienzo> : null}
    {f > 172 && f < 286 ? <Lienzo>
      <circle cx={1340} cy={540} r={135 * sp(f, 178, 10)} fill="none" stroke={C.tz} strokeWidth={8} strokeDasharray="20 16" transform={`rotate(${f} 1340 540)`} />
      {[1, 2, 3].map((i) => <line key={i} x1={1340} y1={540} x2={1340 + Math.cos(i * 2.1) * 95} y2={540 + Math.sin(i * 2.1) * 95} stroke={C.tz} strokeWidth={6} opacity={cl((f - 190 - i * 5) / 5)} />)}
    </Lienzo> : null}
    {f > 312 && f < 430 ? <Lienzo o={cl((f - 314) / 10)}>{[0, 1, 2].map((t) => Array.from({length: 14}, (_, k) => {
      const a = nodo(t, k + 1), b = nodo(t, Math.floor(k / 2));
      return <line key={t + '-' + k} x1={a[0]} y1={a[1]} x2={b[0]} y2={b[1]} stroke={C.gr} strokeWidth={5} />;
    }))}</Lienzo> : null}
    {f > 452 ? <Lienzo o={cl((f - 456) / 10) * 0.55}>{[[6, 8], [8, 5]].map(([n, m], c) => Array.from({length: n * m}, (_, q) => {
      const j = q % n, k = Math.floor(q / n);
      return <line key={c + '-' + q} x1={1010 + c * 330} y1={540 + (j - (n - 1) / 2) * s(c)} x2={1340 + c * 330} y2={540 + (k - (m - 1) / 2) * s(c + 1)} stroke={C.gr} strokeWidth={2.5} />;
    }))}</Lienzo> : null}
  </>;
};
// conexiones de la red y los pulsos que viajan
const CON = [0, 1].map((c) => Array.from({length: 130}, (_, i) => [Math.floor(R[i + c * 40][0] * [65, 32][c]), Math.floor(R[i + c * 40][1] * [32, 20][c]), R[i][2]]));
const Con: React.FC<{modo: 'ida' | 'vuelta' | 'fijo'; o?: number; g?: number}> = ({modo, o = 1, g = 1}) => {
  const f = useCurrentFrame();
  return <Lienzo o={o}>{CON.map((L, c) => L.map(([a, b, r], i) => {
    const p = neurona(c, a), q = neurona(c + 1, b), h = ((f + r * 14) % 48) / 24;
    const u = modo === 'vuelta' ? 1 - (h - (1 - c)) : h - c;
    return <g key={c + '-' + i}>
      <line x1={p[0]} y1={p[1]} x2={q[0]} y2={q[1]} stroke="#425E55" strokeWidth={1.6 * (1 + (g - 1) * r * 3)} />
      {modo !== 'fijo' && u > 0 && u < 1 && i % 2 === 0 ? <circle cx={lerp(p[0], q[0], u)} cy={lerp(p[1], q[1], u)} r={7} fill={modo === 'ida' ? C.am : C.co} /> : null}
    </g>;
  }))}</Lienzo>;
};
// 10. la red
export const S10 = () => {
  const f = useCurrentFrame(), gana = f > 330;
  const T: [number, string, number, string][] = [[65, 'medidas', 388, C.tz], [32, 'neuronas ocultas', 930, C.am], [20, 'palabras', 1440, C.co]];
  return <>
    <Con modo={f > 60 ? 'ida' : 'fijo'} o={cl((f - 20) / 20)} />
    {T.map(([n, t, x, c], i) => <React.Fragment key={t}><Golpe at={30 + i * 72} x={x - 300} y={855} w={600} s={130} c={c}>{n}</Golpe><Pal t={t} at={40 + i * 72} x={x - 300} y={985} w={600} a="center" s={42} /></React.Fragment>)}
    {PALABRAS.map((p, j) => {
      const [, y] = neurona(2, j), g = p === 'gracias', b = cl((f - 200 - j * 2) / 14), on = g && gana;
      const v = on ? lerp(0.5, 0.95, eo((f - 330) / 16)) : g ? 0.5 : 0.06 + R[j][1] * 0.3;
      return <div key={p} style={{position: 'absolute', left: 1474, top: y - 17, display: 'flex', alignItems: 'center', gap: 12, opacity: b, color: on ? C.am : C.gr, fontSize: 27, fontWeight: on ? 800 : 500}}>
        <span style={{width: 155}}>{p}</span><span style={{height: 15, borderRadius: 9, width: 200 * b * v, background: on ? C.am : C.os}} /></div>;
    })}
  </>;
};
// 11. cómo aprende
export const S11 = () => {
  const f = useCurrentFrame();
  const P: [string, string, string][] = [['Responde', 'hacia adelante', C.am], ['Se equivoca', 'mide el error', C.co], ['Reparte', 'hacia atrás', C.co], ['Corrige', 'cambia los pesos', C.am]];
  const [px, py] = curva(cl((f - 300) / 130));
  return <>
    {f < 288 ? <Con modo={f < 72 ? 'ida' : f >= 144 && f < 216 ? 'vuelta' : 'fijo'} g={f > 216 ? 1 + 1.6 * Math.abs(Math.sin((f - 216) / 12)) : 1} /> : null}
    {f > 72 && f < 144 ? <Lienzo>{Array.from({length: 20}, (_, j) => { const [x, y] = neurona(2, j), q = (f * 2 + j * 7) % 40; return <circle key={j} cx={x} cy={y} r={12 + q} fill="none" stroke={C.co} strokeWidth={4} opacity={1 - q / 40} />; })}</Lienzo> : null}
    {P.map(([a, b, c], i) => <React.Fragment key={a}>
      <Golpe at={i * 72 + (i ? 0 : 8)} fin={(i + 1) * 72} x={110} y={855} w={1250} a="left" s={170} c={c}><span style={{color: C.os}}>{i + 1} </span>{a}</Golpe>
      <Golpe at={i * 72 + 12} fin={(i + 1) * 72} x={1260} y={915} w={560} a="right" s={62} c={C.tz}>{b}</Golpe>
    </React.Fragment>)}
    {f >= 288 ? <>
      <Lienzo o={cl((f - 290) / 10)}>
        <path d="M760 230 V850 H1780" fill="none" stroke={C.os} strokeWidth={6} strokeLinecap="round" />
        <text x={740} y={200} fill={C.gr} fontSize={38} fontFamily={fontFamily}>error</text>
        <text x={1780} y={905} textAnchor="end" fill={C.gr} fontSize={38} fontFamily={fontFamily}>época</text>
        <circle cx={px} cy={py} r={22 + 4 * Math.sin(f / 4)} fill={C.co} />
      </Lienzo>
      <Golpe at={290} x={120} y={300} w={560} a="left" s={360}>{Math.max(1, Math.round(60 * cl((f - 300) / 130)))}</Golpe>
      <Pal t="épocas" at={300} x={130} y={680} s={110} />
    </> : null}
  </>;
};
// 12. val y test
export const S12 = () => {
  const f = useCurrentFrame();
  return <>
    <Pal t="Val: con este elijo" at={4} fin={300} x={120} y={90} s={100} res="elijo" />
    <Pal t="Test: solo mide" at={304} x={120} y={90} s={100} c={C.co} />
    {MODELOS.map(([n, v, t], k) => {
      const p = eo((f - 20 - k * 8) / 60), q = sp(f, 316 + k * 5, 12), y = 300 + k * 96;
      const late = k === 0 ? 1 + 0.06 * Math.abs(Math.sin(f / 6)) * cl((f - 130) / 10) * cl((220 - f) / 10) : 1;
      return <React.Fragment key={n}>
        <div style={{position: 'absolute', left: 120, top: y - 26, width: 420, fontSize: 41, fontWeight: k ? 500 : 800, color: k ? C.tz : C.am, opacity: cl((f - 10 - k * 8) / 8), transform: `scale(${late})`, transformOrigin: '0 50%'}}>{n}</div>
        <div style={{position: 'absolute', left: 560 + 1120 * v * p + (k === 6 ? 66 : 30), top: y - 25, fontSize: 40, fontWeight: 800, color: k ? C.gr : C.am, opacity: p, fontVariantNumeric: 'tabular-nums'}}>{es(v * 100 * p, 1)}%</div>
        {f > 312 ? <>
          <div style={{position: 'absolute', left: 560 + 1120 * t - 6, top: y - 32, width: 12, height: 64, borderRadius: 9, background: C.co, boxShadow: `0 0 0 5px ${C.bg}`, transform: `scaleY(${q})`}} />
          <div style={{position: 'absolute', left: 1745, top: y - 25, fontSize: 40, fontWeight: 800, color: C.co, opacity: q, fontVariantNumeric: 'tabular-nums'}}>{es(t * 100, 1)}%</div>
        </> : null}
      </React.Fragment>;
    })}
    <Pal t="test" at={316} x={1745} y={215} w={140} s={36} c={C.co} />
  </>;
};
// 13. resultado: cada punto es un video de test
export const S13 = () => {
  const f = useCurrentFrame(), n = Math.max(0, Math.min(206, Math.floor((f - 36) / 0.72)));
  return <>
    <Pal t="Con personas que nunca vio" at={2} x={120} y={110} s={104} res="nunca" />
    {f < 216 ? <><Golpe at={20} x={110} y={400} w={660} a="left" s={300}>{n}</Golpe><Pal t="de 250 videos" at={30} x={120} y={730} s={74} /></>
      : <><Golpe at={216} x={110} y={400} w={720} a="left" s={205}>82,4%</Golpe><Pal t="206 de 250 videos" at={228} x={120} y={690} w={680} s={64} /><Pal t="11 personas nuevas" at={290} x={120} y={775} w={680} s={52} c={C.gr} peso={500} /></>}
    <Pal t="44 errores" at={222} x={825} y={805} s={52} c={C.co} />
  </>;
};
// 14. lo que confunde
export const S14 = () => {
  const f = useCurrentFrame(), p = Easing.inOut(Easing.cubic)(cl((f - 200) / 40));
  return <>
    {['bien', 'gracias'].map((n, g) => {
      const cx = lerp(g ? 1400 : 520, 1330, p);
      return <React.Fragment key={n}><Huesos n={n} t={f / 30} cx={cx} cy={600} e={290} cI={g ? C.co : C.am} /><Golpe at={40 + g * 36} fin={204} x={cx - 300} y={60} w={600} s={110} c={g ? C.co : C.am}>{n}</Golpe></React.Fragment>;
    })}
    <Golpe at={90} fin={204} x={660} y={440} w={600} s={220} c={C.tz}>≈</Golpe>
    <Pal t="Casi la misma seña" at={216} x={120} y={230} w={760} s={130} res="misma" />
    <Pal t="5 de 11 “gracias” las llamó “bien”" at={280} x={120} y={700} w={720} s={62} c={C.gr} />
  </>;
};
// 15. límites
export const S15 = () => {
  const f = useCurrentFrame();
  return <>
    <Pal t="Lo que todavía no hace" at={2} x={150} y={110} s={70} c={C.gr} />
    {[['Señas bolivianas', 'solo americanas (ASL)', C.co], ['Todo el idioma', 'solo 20 palabras', C.am], ['Frases', 'una palabra por video', C.tz]].map(([a, b, c], i) => {
      const at = 20 + i * 72;
      return <React.Fragment key={a}>
        <Golpe at={at} x={150} y={280 + i * 235} w={1100} a="left" s={130} c={c}><span style={{position: 'relative', display: 'inline-block'}}>{a}
          <span style={{position: 'absolute', left: -18, right: -18, top: '54%', height: 8, borderRadius: 9, background: C.tz, transform: `rotate(-1.5deg) scaleX(${eo((f - at - 20) / 12)})`, transformOrigin: '0 50%'}} /></span></Golpe>
        <Pal t={b} at={at + 24} x={1260} y={318 + i * 235} w={620} s={54} />
      </React.Fragment>;
    })}
  </>;
};
// 16. en vivo
export const S16 = () => {
  const f = useCurrentFrame();
  return <>
    <Golpe at={6} x={0} y={380} s={110} c={C.tz}>Ahora</Golpe><Golpe at={18} x={0} y={500} s={170}>en vivo</Golpe>
    <div style={{position: 'absolute', left: 940, top: 318, width: 40, height: 40, borderRadius: 99, background: C.co, opacity: Math.sin(f / 5) > -0.2 ? 1 : 0.15}} />
  </>;
};
// 17. cierre
export const S17 = () => {
  const f = useCurrentFrame();
  return <>
    <Huesos n="gracias" t={f / 30} cx={1400} cy={500} e={440} cI={C.am} cD={C.co} />
    <Pal t="Te estaba diciendo" at={10} x={120} y={330} s={76} />
    <Golpe at={72} x={110} y={440} w={1000} a="left" s={250}>gracias</Golpe>
    <Pal t="¿Preguntas?" at={150} x={125} y={760} s={70} c={C.gr} />
  </>;
};
