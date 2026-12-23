package com.proyecto.senas.nucleo;

import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/**
 * Encuentra dónde empieza y termina cada seña en la cámara en vivo.
 * Empieza cuando aparece una mano en la zona de señas y termina cuando las manos descansan un momento.
 * El tramo se lleva a 30 fotogramas con el mismo descanso antes y después que tienen los videos del dataset.
 */
public final class DetectorSenas {
    /** Manos por debajo de esto (en anchos de hombro bajo los hombros) están en reposo: en el dataset quedan fuera del cuadro. */
    public double limiteReposo = 1.0;
    public long pausaFinMs = 350, duracionMinMs = 300, duracionMaxMs = 5000;
    public double descansoAntes = 0.45, descansoDespues = 0.80;
    public int minFotogramas = 4;

    public enum Estado { ESPERANDO, VIENDO_SENA }

    private static final class Fotograma {
        long t;
        float[] x;
        boolean mano;
    }

    private final ArrayDeque<Fotograma> memoria = new ArrayDeque<>();
    private Estado estado = Estado.ESPERANDO;
    private long inicio, ultimaMano;
    private int conMano;
    private boolean esperarDescanso;

    public Estado estado() { return estado; }

    public void reiniciar() {
        memoria.clear();
        estado = Estado.ESPERANDO;
        esperarDescanso = false;
    }

    /**
     * Agrega un fotograma. Devuelve la secuencia 30x225 cuando una seña terminó; si no, null.
     * izq, der y pose son x,y,z por punto (null si no se detectó). aspecto = ancho / alto de la imagen.
     */
    public float[][] agregar(long t, float[] izq, float[] der, float[] pose, double aspecto) {
        Fotograma f = new Fotograma();
        f.t = t;
        f.x = new float[Preprocesamiento.VALORES];
        Arrays.fill(f.x, Float.NaN);
        if (pose != null) System.arraycopy(pose, 0, f.x, 126, 99);
        if (izq != null && enZona(izq, pose, aspecto)) { System.arraycopy(izq, 0, f.x, 0, 63); f.mano = true; }
        if (der != null && enZona(der, pose, aspecto)) { System.arraycopy(der, 0, f.x, 63, 63); f.mano = true; }
        // el entrenamiento supone imágenes 4:3; x y z se llevan a esa escala (vale para celular vertical u horizontal)
        float k = (float) (aspecto / (4.0 / 3.0));
        if (k != 1f) for (int i = 0; i < f.x.length; i += 3) { f.x[i] *= k; f.x[i + 2] *= k; }
        memoria.addLast(f);
        while (memoria.size() > 2 && t - memoria.peekFirst().t > duracionMaxMs + 2500) memoria.removeFirst();

        if (f.mano) {
            if (esperarDescanso) { ultimaMano = t; return null; }
            if (estado == Estado.ESPERANDO) { estado = Estado.VIENDO_SENA; inicio = t; conMano = 0; }
            ultimaMano = t;
            conMano++;
            if (t - inicio >= duracionMaxMs) {             // las manos nunca bajaron: se evalúa lo que hay
                esperarDescanso = true;
                return cerrar();
            }
            return null;
        }
        if (t - ultimaMano < pausaFinMs) return null;
        esperarDescanso = false;
        return estado == Estado.VIENDO_SENA ? cerrar() : null;
    }

    private boolean enZona(float[] mano, float[] pose, double aspecto) {
        if (pose == null) return false;                     // sin cuerpo no hay referencia para ubicar la mano
        double dx = (pose[33] - pose[36]) * aspecto, dy = pose[34] - pose[37];
        double ancho = Math.sqrt(dx * dx + dy * dy), centroY = (pose[34] + pose[37]) / 2;
        return ancho > 1e-3 && (mano[1] - centroY) / ancho < limiteReposo;
    }

    private float[][] cerrar() {
        estado = Estado.ESPERANDO;
        if (conMano < minFotogramas || ultimaMano - inicio < duracionMinMs) return null;
        return muestrear(inicio - descansoAntes * 1000, ultimaMano + descansoDespues * 1000);
    }

    /** 30 fotogramas equiespaciados entre dos instantes, interpolando entre los que dio la cámara. */
    private float[][] muestrear(double desde, double hasta) {
        List<Fotograma> m = new ArrayList<>(memoria);
        float[][] salida = new float[Preprocesamiento.T_ORIGINAL][];
        int i = 0;
        for (int k = 0; k < salida.length; k++) {
            double t = desde + (hasta - desde) * k / (salida.length - 1);
            while (i < m.size() - 2 && m.get(i + 1).t <= t) i++;
            Fotograma a = m.get(i), b = m.get(Math.min(i + 1, m.size() - 1));
            double w = b.t == a.t ? 0 : Math.max(0, Math.min(1, (t - a.t) / (b.t - a.t)));
            float[] x = new float[Preprocesamiento.VALORES];
            float[] cerca = w < 0.5 ? a.x : b.x;
            boolean fuera = t < a.t || t > b.t;             // antes o después de lo grabado no se inventan manos
            for (int bloque = 0; bloque < 3; bloque++) {
                int ini = bloque * 63, fin = bloque == 2 ? 225 : ini + 63;
                boolean ambos = !Float.isNaN(a.x[ini]) && !Float.isNaN(b.x[ini]);
                for (int c = ini; c < fin; c++)
                    x[c] = fuera && bloque < 2 ? Float.NaN : ambos ? (float) (a.x[c] * (1 - w) + b.x[c] * w) : cerca[c];
            }
            salida[k] = x;
        }
        return salida;
    }
}
