package com.proyecto.senas;

/** Conversión de la imagen de la cámara. Sin clases de Android para poder probarla en la PC. */
public final class Conversion {
    private Conversion() { }

    /** YUV 4:2:0 -> ARGB girando la imagen "giro" grados (0, 90, 180 o 270) en sentido horario. */
    public static void yuvAArgb(byte[] y, byte[] u, byte[] v, int w, int h, int filaY, int pasoY,
                                int filaC, int pasoC, int giro, int[] salida) {
        int ancho = giro == 90 || giro == 270 ? h : w;
        int inicio, avanceX, avanceY;                         // destino del píxel (0,0) y cuánto avanza con x e y
        switch (giro) {
            case 90: inicio = h - 1; avanceX = ancho; avanceY = -1; break;
            case 180: inicio = w * h - 1; avanceX = -1; avanceY = -ancho; break;
            case 270: inicio = (w - 1) * ancho; avanceX = -ancho; avanceY = 1; break;
            default: inicio = 0; avanceX = 1; avanceY = ancho;
        }
        for (int j = 0; j < h; j++) {
            int d = inicio + j * avanceY, py = j * filaY, fila = (j >> 1) * filaC;
            for (int i = 0; i < w; i++, d += avanceX, py += pasoY) {
                int c = fila + (i >> 1) * pasoC;
                int lum = y[py] & 255, cb = (u[c] & 255) - 128, cr = (v[c] & 255) - 128;
                int rojo = lum + ((359 * cr) >> 8), verde = lum - ((88 * cb + 183 * cr) >> 8), azul = lum + ((454 * cb) >> 8);
                if ((rojo & ~255) != 0) rojo = rojo < 0 ? 0 : 255;
                if ((verde & ~255) != 0) verde = verde < 0 ? 0 : 255;
                if ((azul & ~255) != 0) azul = azul < 0 ? 0 : 255;
                salida[d] = 0xFF000000 | rojo << 16 | verde << 8 | azul;
            }
        }
    }
}
