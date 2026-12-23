import com.proyecto.senas.nucleo.*;
import java.io.*;
import java.util.*;

/** Comprueba en la PC el mismo código que corre en el celular. Uso: java Probar modelo_senas.bin datos_prueba.bin */
public class Probar {
    static final class Video { String palabra, persona; float duracion; float[][] x; float[] f, p; float desconocida; }

    static float[] vector(DataInputStream d, int n) throws IOException {
        float[] v = new float[n];
        for (int i = 0; i < n; i++) v[i] = d.readFloat();
        return v;
    }

    public static void main(String[] a) throws Exception {
        ModeloSenas m = ModeloSenas.leer(new FileInputStream(a[0]));
        List<Video> videos = new ArrayList<>();
        try (DataInputStream d = new DataInputStream(new BufferedInputStream(new FileInputStream(a[1]), 1 << 16))) {
            int n = d.readInt();
            for (int i = 0; i < n; i++) {
                Video v = new Video();
                v.palabra = d.readUTF(); v.persona = d.readUTF(); v.duracion = d.readFloat();
                v.x = new float[30][];
                for (int t = 0; t < 30; t++) v.x[t] = vector(d, 225);
                v.f = vector(d, Preprocesamiento.TOTAL); v.p = vector(d, m.clases.length); v.desconocida = d.readFloat();
                videos.add(v);
            }
        }
        System.out.println("Modelo: " + m.descripcion);

        // 1. mismas características y mismas predicciones que Python
        double difF = 0, difP = 0, difD = 0;
        int iguales = 0, aciertos = 0;
        String peor = "";
        for (Video v : videos) {
            float[] f = Preprocesamiento.preparar(v.x);
            for (int i = 0; i < f.length; i++) {
                double dif = Math.abs(f[i] - v.f[i]) / (1 + Math.abs(v.f[i]));
                if (dif > difF) { difF = dif; peor = "columna " + i + ": " + f[i] + " / " + v.f[i]; }
            }
            double[] p = m.probabilidades(f);
            int mj = 0, mp = 0;
            for (int i = 0; i < p.length; i++) {
                difP = Math.max(difP, Math.abs(p[i] - v.p[i]));
                if (p[i] > p[mj]) mj = i;
                if (v.p[i] > v.p[mp]) mp = i;
            }
            difD = Math.max(difD, Math.abs(m.probDesconocida(f) - v.desconocida));
            if (mj == mp) iguales++;
            if (m.clases[mj].equals(v.palabra)) aciertos++;
        }
        System.out.printf(Locale.US, "Diferencia máxima con Python: características %.2e (%s), probabilidades %.2e, filtro %.2e%n", difF, peor, difP, difD);
        System.out.printf(Locale.US, "Predicciones iguales a Python: %d de %d | accuracy %.4f%n", iguales, videos.size(), (double) aciertos / videos.size());

        // celular vertical (imagen 3:4) y giro de la cámara
        int vertical = 0;
        for (Video v : videos) if (m.predecir(enVivo(v, 4.0 / 3)).clase == m.predecir(enVivo(v, 3.0 / 4)).clase) vertical++;
        System.out.printf("Misma palabra con el celular vertical y horizontal: %d de %d%n", vertical, videos.size());
        for (int giro = 0; giro < 360; giro += 90) System.out.println("Giro de cámara " + giro + ": " + (giroCorrecto(giro) ? "correcto" : "INCORRECTO"));

        // 2. cámara simulada: los videos de cada persona se reproducen seguidos y el detector debe encontrar cada seña
        double[][] ajustes = {{0.45, 0.80}, {0.30, 0.60}, {0.60, 1.00}};
        System.out.println("\nCámara simulada (videos seguidos por persona)");
        System.out.println("fps  pausa  antes/después  límite | detectadas  correctas  no seguras  habladas mal  sobrantes");
        for (double fps : new double[]{12, 8, 5})
            for (long pausa : new long[]{350, 500, 700}) simular(m, videos, fps, pausa, 0.45, 0.80, 1.0);
        for (double[] aj : ajustes) simular(m, videos, 12, 500, aj[0], aj[1], 1.0);
        for (double lim : new double[]{0.8, 0.9, 1.2, 9}) simular(m, videos, 12, 500, 0.45, 0.80, lim);

        // 3. frases
        Frases fr = new Frases();
        long t = 0;
        for (String s : "THANKYOU MORNING|ME NEED HELP|HOW1 YOU|HELLO ME STUDENT UNIVERSITY|NO UNDERSTAND SORRY".split("\\|")) {
            t += 20000;
            StringBuilder dicho = new StringBuilder();
            Frases.Resultado r = null;
            for (String p : s.split(" ")) {
                r = fr.agregar(p, m.traducciones[Arrays.asList(m.clases).indexOf(p)], t += 1500);
                dicho.append("[").append(r.hablar).append("] ");
            }
            System.out.println(s + " -> habla: " + dicho + "| subtítulo: " + r.frase);
        }
    }

    /** Pasa un video por el detector como si lo viera una cámara con ese ancho/alto. */
    static float[][] enVivo(Video v, double aspecto) {
        DetectorSenas d = new DetectorSenas();
        float k = (float) (4.0 / 3 / aspecto);
        for (int i = 0; ; i++) {
            float[] x = v.x[Math.min(i, 29)].clone();
            for (int c = 0; c < 225; c += 3) { x[c] *= k; x[c + 2] *= k; }
            boolean vacia = i > 29;
            float[][] s = d.agregar(i * 80L + 1, parte(x, 0, 63, vacia), parte(x, 63, 126, vacia), parte(x, 126, 225, false), aspecto);
            if (s != null || i > 60) return s != null ? s : v.x;
        }
    }

    /** Imagen de 8x4 con una esquina roja y otra azul: se compara con el giro hecho punto por punto. */
    static boolean giroCorrecto(int giro) {
        int w = 8, h = 4, fila = 10, filaC = 10, pasoC = 2;
        byte[] y = new byte[fila * h], u = new byte[filaC * h / 2 + 8], v = new byte[filaC * h / 2 + 8];
        for (int j = 0; j < h; j++) for (int i = 0; i < w; i++) y[j * fila + i] = (byte) (10 + j * 40 + i * 5);
        Arrays.fill(u, (byte) 128);
        Arrays.fill(v, (byte) 128);
        v[0] = (byte) 255;                                             // arriba a la izquierda, rojo
        u[filaC + 3 * pasoC] = (byte) 255;                             // abajo a la derecha, azul
        int[] recto = new int[w * h], girado = new int[w * h];
        com.proyecto.senas.Conversion.yuvAArgb(y, u, v, w, h, fila, 1, filaC, pasoC, 0, recto);
        com.proyecto.senas.Conversion.yuvAArgb(y, u, v, w, h, fila, 1, filaC, pasoC, giro, girado);
        boolean bien = (recto[0] >> 16 & 255) > (recto[0] & 255) + 80 && (recto[31] & 255) > (recto[31] >> 16 & 255) + 80;
        int ancho = giro % 180 == 0 ? w : h;
        for (int j = 0; j < h; j++)
            for (int i = 0; i < w; i++) {
                int x2 = giro == 0 ? i : giro == 90 ? h - 1 - j : giro == 180 ? w - 1 - i : j;
                int y2 = giro == 0 ? j : giro == 90 ? i : giro == 180 ? h - 1 - j : w - 1 - i;
                bien &= girado[y2 * ancho + x2] == recto[j * w + i];
            }
        return bien;
    }

    static void simular(ModeloSenas m, List<Video> videos, double fps, long pausa, double antes, double despues, double limite) {
        int detectadas = 0, correctas = 0, dudosas = 0, mal = 0, sobrantes = 0;
        DetectorSenas d = new DetectorSenas();
        d.pausaFinMs = pausa; d.descansoAntes = antes; d.descansoDespues = despues; d.limiteReposo = limite;
        double t = 0;
        String persona = "";
        for (int v = 0; v < videos.size(); v++) {
            Video video = videos.get(v);
            if (!video.persona.equals(persona)) { d.reiniciar(); persona = video.persona; t += 10; }
            int encontradas = 0;
            boolean ultimo = v == videos.size() - 1 || !videos.get(v + 1).persona.equals(persona);
            double fin = t + video.duracion + (ultimo ? 1 : 0);
            for (double s = t; s < fin; s += 1 / fps) {
                int i = (int) Math.round((s - t) / video.duracion * 29);
                float[] x = video.x[Math.min(i, 29)];
                boolean pasado = i > 29;
                float[][] sec = d.agregar((long) (s * 1000), parte(x, 0, 63, pasado), parte(x, 63, 126, pasado), parte(x, 126, 225, false), 4.0 / 3);
                if (sec == null) continue;
                // una seña que cierra apenas empieza el video siguiente pertenece al anterior
                Video real = s - t < 0.35 && v > 0 && encontradas == 0 && videos.get(v - 1).persona.equals(persona) ? videos.get(v - 1) : video;
                if (real == video && encontradas++ > 0) { sobrantes++; continue; }
                detectadas++;
                ModeloSenas.Prediccion p = m.predecir(sec);
                if (!p.aceptada) dudosas++;
                else if (p.palabra.equals(real.palabra)) correctas++;
                else mal++;
            }
            t = fin;
        }
        System.out.printf(Locale.US, "%3.0f  %5d  %4.2f / %4.2f  %6.1f | %10d  %9d  %10d  %12d  %9d%n", fps, pausa, antes, despues, limite, detectadas, correctas, dudosas, mal, sobrantes);
    }

    static float[] parte(float[] x, int a, int b, boolean vacia) {
        return vacia || Float.isNaN(x[a]) ? null : Arrays.copyOfRange(x, a, b);
    }
}
