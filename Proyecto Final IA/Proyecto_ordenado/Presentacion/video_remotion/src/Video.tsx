import React from 'react';
import {AbsoluteFill, Audio, staticFile, useCurrentFrame} from 'remotion';
import {C, INI, R, TOTAL, cl, punto} from './puntos';
import {Escena, fontFamily} from './Piezas';
import {Marco, S1, S2, S3, S4, S5, S6, S7, S8} from './EscenasA';
import {S9, S10, S11, S12, S13, S14, S15, S16, S17} from './EscenasB';

const ESC = [S1, S2, S3, S4, S5, S6, S7, S8, S9, S10, S11, S12, S13, S14, S15, S16, S17];
const Puntos = () => {
  const f = useCurrentFrame();
  return <svg width={1920} height={1080} style={{position: 'absolute', inset: 0}}>{R.map((_, i) => {
    const p = punto(i, f);
    return p.o > 0.01 && p.r > 0 ? <circle key={i} cx={p.x} cy={p.y} r={p.r} fill={p.c} opacity={p.o} /> : null;
  })}</svg>;
};
export const Video = () => {
  const f = useCurrentFrame();
  const g = INI.reduce((a, s, k) => (k && f >= s && f - s < 14 ? 1 - (f - s) / 14 : a), 0); // empujón de cámara en cada corte
  return (
    <AbsoluteFill style={{background: C.bg, color: C.tz, fontFamily, overflow: 'hidden'}}>
      <Audio src={staticFile('musica.wav')} />
      <AbsoluteFill style={{transform: `scale(${1 + 0.035 * g * g}) translate(${Math.sin(f / 70) * 7}px,${Math.cos(f / 90) * 5}px)`, opacity: 1 - cl((f - TOTAL + 40) / 36)}}>
        {<Escena k={5}><Marco /></Escena>}
        <Lineas antes />
        <Puntos />
        <Lineas antes={false} />
      </AbsoluteFill>
    </AbsoluteFill>
  );
};
// en las escenas con red o seña, las líneas van detrás de los puntos
const ATRAS = new Set([0, 1, 5, 8, 9, 10, 13, 16]);
const Lineas: React.FC<{antes: boolean}> = ({antes}) => <>{ESC.map((S, k) => (ATRAS.has(k) === antes ? <Escena key={k} k={k}><S /></Escena> : null))}</>;
