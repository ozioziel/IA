package com.proyecto.senas.nucleo;

import java.io.BufferedInputStream;
import java.io.DataInputStream;
import java.io.IOException;
import java.io.InputStream;

/** Red neuronal (MLP) entrenada en el notebook y filtro de señas desconocidas, con los pesos exportados desde Python. */
public final class ModeloSenas {
    public String[] clases, traducciones;
    public float umbral, umbralDesconocida;
    public String descripcion;
    private float[] media, escala, mediaFiltro, escalaFiltro, pesosFiltro;
    private float sesgoFiltro;
    private float[][] pesos, sesgos;       // pesos[capa] en orden [salida][entrada]
    private int[] tamanos;
    private boolean relu;

    /** Resultado de una seña completa. */
    public static final class Prediccion {
        public int clase, segunda;
        public float confianza, confianzaSegunda, desconocida;
        public String palabra, texto, textoSegunda;
        public boolean aceptada;
        public String motivo;
    }

    public static ModeloSenas leer(InputStream entrada) throws IOException {
        DataInputStream d = new DataInputStream(new BufferedInputStream(entrada, 1 << 16));
        ModeloSenas m = new ModeloSenas();
        if (d.readInt() != 0x53454E41) throw new IOException("El archivo del modelo no es válido");
        m.descripcion = d.readUTF();
        int n = d.readInt();
        m.clases = new String[n];
        m.traducciones = new String[n];
        for (int i = 0; i < n; i++) { m.clases[i] = d.readUTF(); m.traducciones[i] = d.readUTF(); }
        m.umbral = d.readFloat();
        m.umbralDesconocida = d.readFloat();
        int entradas = d.readInt();
        if (entradas != Preprocesamiento.TOTAL) throw new IOException("El modelo espera " + entradas + " características");
        m.media = vector(d, entradas);
        m.escala = vector(d, entradas);
        m.relu = d.readBoolean();
        int capas = d.readInt();
        m.tamanos = new int[capas + 1];
        for (int i = 0; i <= capas; i++) m.tamanos[i] = d.readInt();
        m.pesos = new float[capas][];
        m.sesgos = new float[capas][];
        for (int i = 0; i < capas; i++) {
            m.pesos[i] = vector(d, m.tamanos[i] * m.tamanos[i + 1]);
            m.sesgos[i] = vector(d, m.tamanos[i + 1]);
        }
        m.mediaFiltro = vector(d, entradas);
        m.escalaFiltro = vector(d, entradas);
        m.pesosFiltro = vector(d, entradas);
        m.sesgoFiltro = d.readFloat();
        return m;
    }

    private static float[] vector(DataInputStream d, int n) throws IOException {
        float[] v = new float[n];
        for (int i = 0; i < n; i++) v[i] = d.readFloat();
        return v;
    }

    public double[] probabilidades(float[] x) {
        double[] a = new double[x.length];
        for (int i = 0; i < x.length; i++) a[i] = ((double) x[i] - media[i]) / escala[i];
        for (int capa = 0; capa < pesos.length; capa++) {
            int ent = tamanos[capa], sal = tamanos[capa + 1];
            double[] z = new double[sal];
            for (int s = 0; s < sal; s++) {
                double suma = sesgos[capa][s];
                for (int e = 0, p = s * ent; e < ent; e++, p++) suma += a[e] * pesos[capa][p];
                z[s] = suma;
            }
            a = capa == pesos.length - 1 ? softmax(z) : activar(z);
        }
        return a;
    }

    private double[] activar(double[] z) {
        for (int i = 0; i < z.length; i++) z[i] = relu ? Math.max(0, z[i]) : 1 / (1 + Math.exp(-z[i]));
        return z;
    }

    private static double[] softmax(double[] z) {
        double max = Double.NEGATIVE_INFINITY, suma = 0;
        for (double v : z) max = Math.max(max, v);
        for (int i = 0; i < z.length; i++) { z[i] = Math.exp(z[i] - max); suma += z[i]; }
        for (int i = 0; i < z.length; i++) z[i] /= suma;
        return z;
    }

    /** Probabilidad de que la seña no sea una de las 20 palabras. */
    public double probDesconocida(float[] x) {
        double z = sesgoFiltro;
        for (int i = 0; i < x.length; i++) z += ((double) x[i] - mediaFiltro[i]) / escalaFiltro[i] * pesosFiltro[i];
        return 1 / (1 + Math.exp(-z));
    }

    public Prediccion predecir(float[][] secuencia) {
        float[] x = Preprocesamiento.preparar(secuencia);
        double[] p = probabilidades(x);
        Prediccion r = new Prediccion();
        r.clase = -1;
        r.segunda = -1;
        for (int i = 0; i < p.length; i++) {
            if (r.clase < 0 || p[i] > p[r.clase]) { r.segunda = r.clase; r.clase = i; }
            else if (r.segunda < 0 || p[i] > p[r.segunda]) r.segunda = i;
        }
        r.confianza = (float) p[r.clase];
        r.confianzaSegunda = (float) p[r.segunda];
        r.desconocida = (float) probDesconocida(x);
        r.palabra = clases[r.clase];
        r.texto = traducciones[r.clase];
        r.textoSegunda = traducciones[r.segunda];
        if (r.desconocida > umbralDesconocida) r.motivo = "desconocida";
        else if (r.confianza < umbral) r.motivo = "dudosa";
        else r.motivo = "ok";
        r.aceptada = r.motivo.equals("ok");
        return r;
    }
}
