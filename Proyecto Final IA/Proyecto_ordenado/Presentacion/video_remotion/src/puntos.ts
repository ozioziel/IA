import {Easing, interpolateColors, random} from 'remotion';
import datos from './datos.json';

export const C = {bg: '#16332B', pa: '#1F443A', tz: '#F4F1E6', am: '#FFD45C', co: '#FF8B78', gr: '#A9C2B8', os: '#5F8276'};
export const COMP = 72; // fotogramas por compás (100 BPM)
export const DUR = [5, 4, 8, 7, 6, 7, 7, 7, 8, 7, 7, 8, 7, 6, 5, 5, 4].map((d) => d * COMP);
export const INI = DUR.map((_, i) => DUR.slice(0, i).reduce((a, b) => a + b, 0));
export const TOTAL = INI[16] + DUR[16] + 90;
export const ERROR: number[] = (datos as any).error;
export type P = {x: number; y: number; r: number; c: string; o: number};
type Fig = {m: (number[] | null)[]; c: number[][]};
export const lerp = (a: number, b: number, p: number) => a + (b - a) * p;
export const cl = (v: number) => Math.max(0, Math.min(1, v));
export const eo = (v: number) => 1 - Math.pow(1 - cl(v), 3);
export const R = Array.from({length: 250}, (_, i) => [random('a' + i), random('b' + i), random('c' + i)]);

// una seña real del dataset, en bucle o fija en un momento (0 a 1)
export const figura = (n: string, t: number, cx: number, cy: number, e: number, fijo = false): Fig => {
  const F: Fig[] = (datos as any)[n];
  const L = F.length;
  const ex = 8; // cuadros para volver al inicio sin salto
  const q = fijo ? t * (L - 1) : ((t * 13 * (L + ex)) / 41) % (L + ex); // todas las señas duran lo mismo
  let a = F[Math.min(L - 1, Math.floor(q))];
  let b = F[Math.min(L - 1, Math.floor(q) + 1)];
  let w = q % 1;
  if (!fijo && q >= L - 1) {
    a = F[L - 1];
    b = F[0];
    w = Easing.inOut(Easing.quad)(cl((q - L + 1) / (ex + 1)));
  }
  const px = (z: number[]) => [cx + z[0] * e, cy + z[1] * e];
  const m = (u: number[] | null, v: number[] | null) => (!u && !v ? null : px(!u ? v! : !v ? u : [lerp(u[0], v[0], w), lerp(u[1], v[1], w)]));
  return {m: a.m.map((u, i) => m(u, b.m[i])), c: a.c.map((u, i) => m(u, b.c[i])!)};
};
export const HUESOS = [[0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [5, 9], [9, 10], [10, 11], [11, 12], [9, 13], [13, 14], [14, 15], [15, 16], [13, 17], [17, 18], [18, 19], [19, 20], [0, 17]];
export const SEG = [[1, 2], [1, 3], [3, 5], [2, 4], [4, 6], [1, 7], [2, 8]];

// reparte los puntos: 42 en las manos y el resto en el cuerpo
export const enFigura = (f: Fig, j: number, n: number, e: number, rm = 8): P => {
  if (j < 42) {
    const q = f.m[j];
    const w = f.c[j < 21 ? 5 : 6];
    return q ? {x: q[0], y: q[1], r: rm, c: C.tz, o: 1} : {x: w[0], y: w[1], r: 2, c: C.os, o: 0};
  }
  const k = j - 42, T = n - 42, nc = Math.floor(T * 0.28);
  if (k < nc) {
    const a = (k / nc) * 6.283;
    return {x: f.c[0][0] + Math.cos(a) * e * 0.3, y: f.c[0][1] + Math.sin(a) * e * 0.4, r: rm * 0.5, c: C.gr, o: 0.9};
  }
  const u = ((k - nc) / (T - nc)) * SEG.length, s = Math.min(SEG.length - 1, Math.floor(u)), w = u - s;
  const [A, B] = SEG[s].map((z) => f.c[z]);
  return {x: lerp(A[0], B[0], w), y: lerp(A[1], B[1], w), r: rm * 0.5, c: C.gr, o: 0.9};
};
const nada = (i: number, x = 960, y = 540): P => ({x: x + (R[i][0] - 0.5) * 2100, y: y + (R[i][1] - 0.5) * 1200, r: 3, c: C.os, o: 0});
const campo = (i: number, f: number, o = 0.5): P => ({x: ((R[i][0] * 2100 + f * (0.3 + R[i][2])) % 2100) - 90, y: R[i][1] * 1080 + Math.sin(f / 40 + i) * 14, r: 2 + R[i][2] * 4, c: i % 9 ? C.os : C.am, o});
const gauss = (i: number) => {
  const a = Math.sqrt(-2 * Math.log(random('g' + i) + 1e-3)), b = 6.283 * random('h' + i);
  return [a * Math.cos(b), a * Math.sin(b)];
};

export const ganchoE = (f: number) => {
  const p = Easing.inOut(Easing.cubic)(cl((f - 20) / 60));
  return {cx: lerp(1010, 1400, p), cy: lerp(330, 500, p), e: lerp(1150, 440, p)};
};
export const camRec = (f: number) => {
  let x = 0;
  for (let k = 1; k < 6; k++) x += 950 * Easing.inOut(Easing.cubic)(cl((f - k * 72 + 14) / 28));
  const z = Easing.inOut(Easing.cubic)(cl((f - 418) / 36));
  return {x: lerp(x, 2375, z), z: lerp(1, 0.33, z)};
};
export const neurona = (c: number, j: number) => (c === 0 ? [300 + (j % 5) * 44, 170 + Math.floor(j / 5) * 50] : c === 1 ? [900 + (j % 2) * 60, 150 + Math.floor(j / 2) * 43] : [1440, 140 + j * 34.5]);
const enRed = (i: number, f: number): P => {
  if (i >= 117) return nada(i); // 65 + 32 + 20
  const c = i < 65 ? 0 : i < 97 ? 1 : 2, j = c === 0 ? i : c === 1 ? i - 65 : i - 97;
  const [x, y] = neurona(c, j);
  return {x, y, r: [10, 13, 12][c] * (1 + 0.15 * Math.sin(f / 7 + i)), c: [C.tz, C.am, C.co][c], o: 1};
};
export const curva = (u: number) => {
  const q = u * 59, k = Math.min(58, Math.floor(q)), v = lerp(ERROR[k], ERROR[k + 1], q - k);
  return [760 + u * 1000, 850 - (v / ERROR[0]) * 600];
};
export const MODELOS: [string, number, number][] = [['Red neuronal', 0.885, 0.824], ['Regresión logística', 0.859, 0.792], ['Random Forest', 0.833, 0.828], ['KNN', 0.821, 0.776], ['Naive Bayes', 0.769, 0.744], ['Perceptrón', 0.769, 0.736], ['Árbol de decisión', 0.692, 0.712]];
export const nodo = (t: number, n: number) => {
  const l = Math.floor(Math.log2(n + 1)), k = n - (2 ** l - 1);
  return [1000 + t * 330 + ((k + 0.5) / 2 ** l) * 290 - 145, 330 + l * 130];
};
export const CHIP = (k: number) => [150 + (k % 5) * 335, 520 + Math.floor(k / 5) * 125];
export const manoFija = () => figura('hola', 0.45, 0, 0, 1, true).m;

// 98 de 250 puntos: la misma proporción que 7.317 de 18.690 filas
const LV = Array.from({length: 250}, (_, i) => i).sort((a, b) => R[a][1] - R[b][1]).slice(0, 98);
const VIVOS = new Set(LV);

type Est = {at: number; f: (i: number, f: number) => P};
const E = (s: number, at: number, f: Est['f']): Est => ({at: INI[s] + at, f: (i, a) => f(i, a - INI[s])});
export const ESTADOS: Est[] = [
  E(0, 0, (i, f) => { const g = ganchoE(f); return enFigura(figura('gracias', f / 30, g.cx, g.cy, g.e), i, 250, g.e, g.e / 48); }),
  E(1, 0, (i, f) => enFigura(figura('hola', f / 30, 1500, 590, 330), i, 250, 330, 7)),
  E(2, 0, (i, f) => ({x: 180 + (i % 25) * 65, y: 560 + Math.floor(i / 25) * 44 - (R[i][0] < 0.13 ? 8 * Math.abs(Math.sin(f / 6 + i)) : 0), r: 13, c: R[i][0] < 0.13 ? C.am : C.os, o: 1})),
  E(2, 190, (i) => { const k = i % 20, j = Math.floor(i / 20), [x, y] = CHIP(k); return {x: x + j * 21, y: y + 46, r: 4, c: k % 2 ? C.co : C.am, o: 1}; }),
  E(2, 384, (i, f) => {
    const m = manoFija(), k = m[0] ? 0 : 21, b = m[k]!;
    if (i < 21) { const q = m[k + i]!; return {x: 1330 + (q[0] - b[0]) * 1050, y: 900 + (q[1] - b[1]) * 1050, r: 15, c: C.tz, o: 1}; }
    return campo(i, f, 0.18);
  }),
  E(3, 0, (i, f) => { const c = camRec(f), w = -700 + (((i / 250) * 6200 + f * 5) % 6200); return {x: (w - c.x) * c.z + 960, y: 540 + Math.sin(w / 150) * 26 * c.z, r: 2 + (3 + R[i][2] * 5) * Math.max(0.5, c.z), c: i % 3 ? C.gr : C.am, o: 0.9}; }),
  E(4, 0, (i, f) => { const a = i * 2.39996, d = 360 + R[i][0] * 620 + Math.sin(f / 20 + i) * 12; return {x: 960 + Math.cos(a + f / 260) * d, y: 540 + Math.sin(a + f / 260) * d * 0.62, r: 3 + R[i][1] * 5, c: i % 4 ? C.os : C.am, o: 0.8}; }),
  E(4, 216, (i) => { const g = i < 118 ? 0 : i < 149 ? 1 : 2, j = i - [0, 118, 149][g]; return {x: [170, 960, 1230][g] + Math.floor(j / 7) * 38, y: 520 + (j % 7) * 38, r: 13, c: [C.am, C.tz, C.co][g], o: 1}; }),
  E(5, 0, (i, f) => { const p = enFigura(figura('ayuda', f / 30, 560, 520, 270), i, 250, 270, 6); return {...p, o: f > 110 || p.y < 190 + f * 7.5 ? p.o : 0}; }),
  E(6, 0, (i) => ({x: 940 + (i % 25) * 36, y: 290 + Math.floor(i / 25) * 54, r: 12, c: C.gr, o: 1})),
  E(6, 168, (i, f) => {
    const s = R[i][2], viva = VIVOS.has(i), t = Math.max(0, f - 178 - s * 40);
    return {x: 940 + (i % 25) * 36 + (viva ? 0 : t * (s - 0.5) * 5), y: 290 + Math.floor(i / 25) * 54 + (viva ? 0 : t * t * 0.28), r: 12, c: viva ? C.am : C.co, o: viva ? 1 : cl(1 - t / 70)};
  }),
  E(6, 336, (i, f) => { const k = LV.indexOf(i), g = k % 8; return k < 0 ? {x: 940 + (i % 25) * 36, y: 1300, r: 8, c: C.co, o: 0} : {x: 1040 + (g % 4) * 210, y: 430 + Math.floor(g / 4) * 230 + Math.sin(f / 14 + g) * 8, r: 46, c: C.co, o: 1}; }),
  E(7, 0, (i, f) => enFigura(figura('ayuda', f / 30, 960, 640, 320), i, 250, 320, 7)),
  E(7, 168, (i) => { const g = i % 3, j = Math.floor(i / 3); return enFigura(figura('ayuda', [0, 0.45, 1][g], 400 + g * 560, 500, 220, true), j, 83, 220, 5.5); }),
  E(8, 0, (i) => { const s = i % 2, [a, b] = gauss(i); return {x: 1340 + (s ? 190 : -190) + a * 80, y: 540 + (s ? 100 : -100) + b * 80, r: 9, c: s ? C.am : C.co, o: 1}; }),
  E(8, 144, (i) => {
    if (i === 0) return {x: 1340, y: 540, r: 20, c: C.tz, o: 1};
    if (i < 4) return {x: 1340 + Math.cos(i * 2.1) * 95, y: 540 + Math.sin(i * 2.1) * 95, r: 14, c: i < 3 ? C.am : C.co, o: 1};
    const a = R[i][0] * 6.283, d = 175 + R[i][1] * 260;
    return {x: 1340 + Math.cos(a) * d * 1.15, y: 540 + Math.sin(a) * d, r: 8, c: i % 2 ? C.am : C.co, o: 0.55};
  }),
  E(8, 288, (i, f) => { const n = Math.floor(i / 3) % 15, [x, y] = nodo(i % 3, n); return {x, y: y + Math.sin(f / 16 + (i % 3)) * 5, r: n > 6 ? 13 : 16, c: n > 6 ? C.am : C.tz, o: 1}; }),
  E(8, 432, (i, f) => { const c = i % 3, n = [6, 8, 5][c], j = Math.floor(i / 3) % n; return {x: 1010 + c * 330, y: 540 + (j - (n - 1) / 2) * (c === 1 ? 72 : 88), r: 19 + 3 * Math.sin(f / 6 + j * 2 + c), c: [C.tz, C.am, C.co][c], o: 1}; }),
  E(9, 0, enRed),
  E(10, 288, (i, f) => { const u = i / 249, [x, y] = curva(u); return {x, y, r: 6, c: C.am, o: u <= cl((f - 300) / 130) ? 1 : 0}; }),
  E(11, 0, (i, f) => {
    if (i >= 245) return nada(i);
    const k = Math.floor(i / 35), j = i % 35, p = eo((f - 20 - k * 8) / 60);
    return {x: 560 + (j / 34) * 1120 * MODELOS[k][1] * p, y: 300 + k * 96, r: 13, c: k === 0 ? C.am : C.os, o: 1};
  }),
  E(12, 0, (i, f) => { const t = 36 + i * 0.72, on = f > t; return {x: 840 + (i % 25) * 40, y: 330 + Math.floor(i / 25) * 46, r: on ? 15 + 8 * cl(1 - (f - t) / 10) : 9, c: !on ? C.os : i < 206 ? C.am : C.co, o: 1}; }),
  E(13, 0, (i, f) => { const g = i % 2, p = Easing.inOut(Easing.cubic)(cl((f - 200) / 40)); return enFigura(figura(g ? 'gracias' : 'bien', f / 30, lerp(g ? 1400 : 520, 1330, p), 600, 290), Math.floor(i / 2), 125, 290, 6.5); }),
  E(14, 0, (i, f) => campo(i, f)),
  E(15, 0, (i, f) => { const a = (Math.floor(i / 5) / 50) * 6.283, k = i % 5, d = 250 + k * 70 + 22 * Math.sin(f / 9 - k); return {x: 960 + Math.cos(a + f / 90) * d * 1.25, y: 540 + Math.sin(a + f / 90) * d * 0.9, r: 8 - k, c: k ? (k % 2 ? C.am : C.gr) : C.co, o: 1 - k * 0.16}; }),
  E(16, 0, (i, f) => enFigura(figura('gracias', f / 30, 1400, 500, 440), i, 250, 440, 9)),
];

// posición de cada punto: viaja de la forma anterior a la nueva
export const punto = (i: number, f: number): P => {
  let k = ESTADOS.length - 1;
  while (k > 0 && ESTADOS[k].at > f) k--;
  const b = ESTADOS[k].f(i, f);
  if (k === 0) return b;
  const p = Easing.bezier(0.6, 0, 0.15, 1)(cl((f - ESTADOS[k].at - R[i][0] * 9) / 24));
  if (p >= 1) return b;
  const a = ESTADOS[k - 1].f(i, f), dx = b.x - a.x, dy = b.y - a.y, d = Math.hypot(dx, dy) || 1;
  const s = Math.sin(p * Math.PI) * (R[i][1] - 0.5) * 260 * Math.min(1, d / 300);
  return {x: lerp(a.x, b.x, p) - (dy / d) * s, y: lerp(a.y, b.y, p) + (dx / d) * s, r: lerp(a.r, b.r, p), c: a.c === b.c ? a.c : interpolateColors(p, [0, 1], [a.c, b.c]), o: lerp(a.o, b.o, p)};
};
