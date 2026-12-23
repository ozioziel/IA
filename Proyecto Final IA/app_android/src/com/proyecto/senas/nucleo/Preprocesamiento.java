package com.proyecto.senas.nucleo;

/**
 * Traducción a Java de preprocesamiento.py (versión 2.0).
 * El celular debe calcular exactamente las mismas 1788 características que el entrenamiento.
 * Entrada: 30 fotogramas x 225 valores (mano izquierda, mano derecha, pose). NaN = no detectado.
 */
public final class Preprocesamiento {
    public static final int T_ORIGINAL = 30, T_RECORTE = 16, MARGEN = 2, MAX_HUECO = 3;
    public static final int VALORES = 225, POR_FOTOGRAMA = 216, TOTAL = 1788;
    private static final double ASPECTO = 4.0 / 3.0;
    private static final int IZQ = 0, DER = 63, POSE = 126;

    private static final int[][] PARES_POSE = {{1, 4}, {2, 5}, {3, 6}, {7, 8}, {9, 10}, {11, 12}, {13, 14}, {15, 16},
            {17, 18}, {19, 20}, {21, 22}, {23, 24}, {25, 26}, {27, 28}, {29, 30}, {31, 32}};
    private static final int[][] PARES_PUNTAS = {{4, 8}, {4, 12}, {8, 12}, {12, 16}, {16, 20}, {4, 20}};
    private static final int[] PUNTAS = {4, 8, 12, 16, 20};
    private static final int[][] DEDOS = {{1, 2, 3, 4}, {5, 6, 7, 8}, {9, 10, 11, 12}, {13, 14, 15, 16}, {17, 18, 19, 20}};
    private static final int[] MOVIMIENTO = columnasMovimiento();

    private Preprocesamiento() { }

    /** 30 x 225 -> vector de 1788 características. */
    public static float[] preparar(float[][] original) {
        float[][] x = new float[original.length][];
        for (int t = 0; t < x.length; t++) x[t] = original[t].clone();
        if (dominaIzquierda(x)) espejar(x);
        int[] tramo = tramoActivo(x);
        float[][] parte = new float[tramo[1] - tramo[0] + 1][];
        for (int t = 0; t < parte.length; t++) parte[t] = x[tramo[0] + t].clone();
        interpolarHuecos(parte, IZQ, DER);
        interpolarHuecos(parte, DER, POSE);
        interpolarHuecos(parte, POSE, VALORES);
        float[][] limpio = remuestrear(parte, T_RECORTE);
        return resumir(limpio, (double) parte.length / x.length);
    }

    // ---------------------------------------------------------------- limpieza
    private static boolean hay(float[] fotograma, int inicio) {
        return !Float.isNaN(fotograma[inicio]);
    }

    private static boolean dominaIzquierda(float[][] x) {
        int nIzq = 0, nDer = 0;
        for (float[] f : x) {
            if (hay(f, IZQ)) nIzq++;
            if (hay(f, DER)) nDer++;
        }
        return nIzq > nDer || (nIzq == nDer && movimiento(x, IZQ) > movimiento(x, DER));
    }

    private static double movimiento(float[][] x, int c) {
        double suma = 0;
        int n = 0;
        for (int t = 1; t < x.length; t++) {
            double d = Math.abs(x[t][c] - x[t - 1][c]) + Math.abs(x[t][c + 1] - x[t - 1][c + 1]);
            if (!Double.isNaN(d)) { suma += d; n++; }
        }
        return n == 0 ? 0 : suma / n;
    }

    /** Refleja la secuencia para que la mano dominante quede siempre en el mismo lado. */
    private static void espejar(float[][] x) {
        for (float[] f : x) {
            for (int i = 0; i < VALORES; i += 3) f[i] = 1 - f[i];
            for (int i = 0; i < 63; i++) intercambiar(f, IZQ + i, DER + i);
            for (int[] par : PARES_POSE)
                for (int e = 0; e < 3; e++) intercambiar(f, POSE + par[0] * 3 + e, POSE + par[1] * 3 + e);
        }
    }

    private static void intercambiar(float[] f, int a, int b) {
        float copia = f[a];
        f[a] = f[b];
        f[b] = copia;
    }

    private static int[] tramoActivo(float[][] x) {
        int primero = -1, ultimo = -1;
        for (int t = 0; t < x.length; t++)
            if (hay(x[t], IZQ) || hay(x[t], DER)) {
                if (primero < 0) primero = t;
                ultimo = t;
            }
        if (primero < 0) return new int[]{0, x.length - 1};
        return new int[]{Math.max(primero - MARGEN, 0), Math.min(ultimo + MARGEN, x.length - 1)};
    }

    /** Solo huecos internos cortos: no se inventan manos ausentes. */
    private static void interpolarHuecos(float[][] x, int desde, int hasta) {
        int previo = -1;
        for (int t = 0; t < x.length; t++) {
            if (!hay(x[t], desde)) continue;
            int hueco = t - previo - 1;
            if (previo >= 0 && hueco > 0 && hueco <= MAX_HUECO)
                for (int h = 1; h <= hueco; h++) {
                    double peso = (double) h / (hueco + 1);
                    for (int c = desde; c < hasta; c++)
                        x[previo + h][c] = (float) (x[previo][c] + peso * (x[t][c] - x[previo][c]));
                }
            previo = t;
        }
    }

    private static float[][] remuestrear(float[][] x, int salida) {
        float[][] r = new float[salida][VALORES];
        double paso = (double) (x.length - 1) / (salida - 1);
        for (int t = 0; t < salida; t++) {
            double origen = t == salida - 1 ? x.length - 1 : t * paso;
            int bajo = (int) Math.floor(origen), alto = Math.min(bajo + 1, x.length - 1);
            double peso = origen - bajo;
            for (int c = 0; c < VALORES; c++)
                r[t][c] = peso < 1e-6 ? x[bajo][c] : (float) (x[bajo][c] * (1 - peso) + x[alto][c] * peso);
        }
        return r;
    }

    // ---------------------------------------------------------------- características por fotograma
    private static double[] punto(float[] f, int base, int i) {
        return new double[]{f[base + i * 3] * ASPECTO, f[base + i * 3 + 1], f[base + i * 3 + 2]};
    }

    private static double[] resta(double[] a, double[] b) {
        return new double[]{a[0] - b[0], a[1] - b[1], a[2] - b[2]};
    }

    private static double norma(double[] v) {
        return Math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    }

    private static double norma2(double[] a, double[] b) {
        return Math.sqrt((a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]));
    }

    private static double positivo(double v) {
        return v > 1e-6 ? v : Double.NaN;
    }

    private static double[] unitario(double[] v) {
        double n = positivo(norma(v));
        return new double[]{v[0] / n, v[1] / n, v[2] / n};
    }

    private static double arcocoseno(double c) {
        return Math.acos(c < -1 ? -1 : c > 1 ? 1 : c);
    }

    private static double angulo(double[] a, double[] b, double[] c) {
        double[] u = unitario(resta(a, b)), v = unitario(resta(c, b));
        return arcocoseno(u[0] * v[0] + u[1] * v[1] + u[2] * v[2]);
    }

    private static int agregar(double[] f, int k, double[] v) {
        for (double valor : v) f[k++] = valor;
        return k;
    }

    static double[] porFotograma(float[] x) {
        double[] f = new double[POR_FOTOGRAMA];
        double[] hombroIzq = punto(x, POSE, 11), hombroDer = punto(x, POSE, 12);
        double[] centro = {(hombroIzq[0] + hombroDer[0]) / 2, (hombroIzq[1] + hombroDer[1]) / 2, (hombroIzq[2] + hombroDer[2]) / 2};
        double ancho = positivo(norma2(hombroIzq, hombroDer));
        double[] bocaIzq = punto(x, POSE, 9), bocaDer = punto(x, POSE, 10);
        double[] boca = {(bocaIzq[0] + bocaDer[0]) / 2, (bocaIzq[1] + bocaDer[1]) / 2, 0};
        double[][] referencias = {punto(x, POSE, 0), boca, hombroIzq, hombroDer, centro};

        int k = mano(x, IZQ, f, 0, centro, ancho, referencias);
        k = mano(x, DER, f, k, centro, ancho, referencias);
        double[] munecaIzq = punto(x, IZQ, 0), munecaDer = punto(x, DER, 0);
        for (int e = 0; e < 3; e++) f[k++] = (munecaDer[e] - munecaIzq[e]) / ancho;
        f[k++] = norma2(munecaDer, munecaIzq) / ancho;
        for (int p = 13; p <= 16; p++) {
            double[] v = punto(x, POSE, p);
            for (int e = 0; e < 3; e++) f[k++] = (v[e] - centro[e]) / ancho;
        }
        return f;
    }

    private static int mano(float[] x, int base, double[] f, int k, double[] centro, double ancho, double[][] referencias) {
        double[][] p = new double[21][];
        for (int i = 0; i < 21; i++) p[i] = punto(x, base, i);
        double[] muneca = p[0];
        double tam = positivo(norma(resta(p[9], muneca)));
        for (int i = 1; i < 21; i++)
            for (int e = 0; e < 3; e++) f[k++] = (p[i][e] - muneca[e]) / tam;
        for (int[] par : PARES_PUNTAS) f[k++] = norma(resta(p[par[0]], p[par[1]])) / tam;
        for (int i : PUNTAS) f[k++] = norma(resta(p[i], muneca)) / tam;
        for (int[] d : DEDOS) {
            f[k++] = angulo(muneca, p[d[0]], p[d[1]]);
            f[k++] = angulo(p[d[0]], p[d[1]], p[d[2]]);
            f[k++] = angulo(p[d[1]], p[d[2]], p[d[3]]);
        }
        double[] a = resta(p[5], muneca), b = resta(p[17], muneca);
        k = agregar(f, k, unitario(new double[]{a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]}));
        k = agregar(f, k, unitario(resta(p[9], muneca)));
        for (int e = 0; e < 3; e++) f[k++] = (muneca[e] - centro[e]) / ancho;
        for (double[] r : referencias) f[k++] = norma2(muneca, r) / ancho;
        return k;
    }

    // ---------------------------------------------------------------- características por video
    /** Posiciones y orientaciones (sin la forma de los dedos): columnas 86-99 de cada mano y las 16 del cuerpo. */
    private static int[] columnasMovimiento() {
        int[] c = new int[44];
        int n = 0;
        for (int i = 86; i < 100; i++) c[n++] = i;
        for (int i = 186; i < 216; i++) c[n++] = i;
        return c;
    }

    private static float finito(double v) {
        return Double.isNaN(v) || Double.isInfinite(v) ? 0f : (float) v;
    }

    private static double media(double[][] f, int c, int desde, int hasta) {
        double suma = 0;
        int n = 0;
        for (int t = desde; t < hasta; t++)
            if (!Double.isNaN(f[t][c])) { suma += f[t][c]; n++; }
        return n == 0 ? Double.NaN : suma / n;
    }

    private static double primero(double[][] f, int c) {
        for (double[] fila : f) if (!Double.isNaN(fila[c])) return fila[c];
        return Double.NaN;
    }

    private static double ultimo(double[][] f, int c) {
        for (int t = f.length - 1; t >= 0; t--) if (!Double.isNaN(f[t][c])) return f[t][c];
        return Double.NaN;
    }

    private static float[] resumir(float[][] limpio, double fraccionActiva) {
        int T = limpio.length, F = POR_FOTOGRAMA, M = MOVIMIENTO.length;
        double[][] f = new double[T][];
        for (int t = 0; t < T; t++) f[t] = porFotograma(limpio[t]);
        float[] v = new float[TOTAL];
        int corte1 = 6, corte2 = 11;                         // np.array_split(16, 3) -> 6, 5, 5
        for (int c = 0; c < F; c++) {
            double m = media(f, c, 0, T), var = 0, min = Double.NaN, max = Double.NaN;
            int n = 0;
            for (double[] fila : f) {
                double valor = fila[c];
                if (Double.isNaN(valor)) continue;
                var += (valor - m) * (valor - m);
                if (n == 0 || valor < min) min = valor;
                if (n == 0 || valor > max) max = valor;
                n++;
            }
            v[c] = finito(m);
            v[F + c] = finito(n == 0 ? Double.NaN : Math.sqrt(var / n));
            v[2 * F + c] = finito(min);
            v[3 * F + c] = finito(max);
            v[4 * F + c] = finito(media(f, c, 0, corte1));
            v[5 * F + c] = finito(media(f, c, corte1, corte2));
            v[6 * F + c] = finito(media(f, c, corte2, T));
        }
        int k = 7 * F;
        for (int i = 0; i < M; i++) {
            int c = MOVIMIENTO[i];
            double ini = primero(f, c), fin = ultimo(f, c), sumaVel = 0, maxVel = 0, sumaAce = 0;
            int nVel = 0, nAce = 0;
            for (int t = 1; t < T; t++) {
                double vel = Math.abs(f[t][c] - f[t - 1][c]);
                if (!Double.isNaN(vel)) { sumaVel += vel; nVel++; maxVel = Math.max(maxVel, vel); }
                if (t < 2) continue;
                double ace = Math.abs(f[t][c] - 2 * f[t - 1][c] + f[t - 2][c]);
                if (!Double.isNaN(ace)) { sumaAce += ace; nAce++; }
            }
            v[k + i] = finito(ini);
            v[k + M + i] = finito(fin);
            v[k + 2 * M + i] = finito(fin - ini);
            v[k + 3 * M + i] = nVel == 0 ? 0 : (float) (sumaVel / nVel);
            v[k + 4 * M + i] = (float) maxVel;
            v[k + 5 * M + i] = nAce == 0 ? 0 : (float) (sumaAce / nAce);
        }
        k += 6 * M;
        for (int base : new int[]{0, 100}) {                 // trayectoria de cada muñeca
            int px = base + 92, py = base + 93, normal = base + 86;
            double recorrido = 0, giro = 0;
            for (int t = 1; t < T; t++) {
                double d = Math.hypot(f[t][px] - f[t - 1][px], f[t][py] - f[t - 1][py]);
                if (!Double.isNaN(d)) recorrido += d;
                double g = arcocoseno(f[t][normal] * f[t - 1][normal] + f[t][normal + 1] * f[t - 1][normal + 1]
                        + f[t][normal + 2] * f[t - 1][normal + 2]);
                if (!Double.isNaN(g)) giro += g;
            }
            double nx = ultimo(f, px) - primero(f, px), ny = ultimo(f, py) - primero(f, py);
            double neto = positivo(Math.hypot(nx, ny));
            v[k++] = finito(recorrido);
            v[k++] = finito(nx / neto);
            v[k++] = finito(ny / neto);
            v[k++] = finito(giro);
        }
        double izq = 0, der = 0, ambas = 0;
        for (float[] fila : limpio) {
            boolean i = hay(fila, IZQ), d = hay(fila, DER);
            if (i) izq++;
            if (d) der++;
            if (i && d) ambas++;
        }
        v[k++] = (float) (izq / T);
        v[k++] = (float) (der / T);
        v[k++] = (float) (ambas / T);
        v[k] = (float) fraccionActiva;
        return v;
    }
}
