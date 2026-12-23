package com.proyecto.senas;

import android.content.Context;
import android.os.Handler;
import android.os.Looper;
import android.util.Log;

import org.json.JSONException;
import org.json.JSONObject;
import org.vosk.Model;
import org.vosk.Recognizer;
import org.vosk.android.RecognitionListener;
import org.vosk.android.SpeechService;

import java.io.BufferedInputStream;
import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.util.zip.ZipEntry;
import java.util.zip.ZipInputStream;

/** Escucha a la persona que habla y lo pasa a texto en español, sin internet (Vosk). */
final class Escucha implements RecognitionListener {
    interface Receptor {
        void escuchaLista();
        void oyendo(String parcial);
        void oido(String texto);
        void errorEscucha(String detalle);
    }

    private static final String CARPETA = "vosk-model-small-es-0.42", ZIP = "voz-es.zip";
    private final Context contexto;
    private final Receptor receptor;
    private final Handler pantalla = new Handler(Looper.getMainLooper());
    private Model modelo;
    private Recognizer reconocedor;
    private SpeechService servicio;
    private boolean quiere, callada, cerrada;
    private final Runnable volverAOir = () -> { callada = false; actualizarPausa(); };

    Escucha(Context contexto, Receptor receptor) {
        this.contexto = contexto.getApplicationContext();
        this.receptor = receptor;
        new Thread(this::cargar, "cargar-voz").start();
    }

    private void cargar() {
        try {
            File base = new File(contexto.getFilesDir(), "escucha"), listo = new File(base, "completo-0.42");
            if (!listo.exists()) {                          // la primera vez se descomprime el modelo de voz
                borrar(base);
                descomprimir(base);
                if (!listo.createNewFile()) throw new IOException("No se pudo guardar el modelo de voz");
            }
            Model m = new Model(new File(base, CARPETA).getAbsolutePath());
            pantalla.post(() -> {
                if (cerrada) { m.close(); return; }
                modelo = m;
                receptor.escuchaLista();
                if (quiere) encender();
            });
        } catch (IOException | RuntimeException | LinkageError e) {
            Log.e("Escucha", "cargar", e);
            pantalla.post(() -> { if (!cerrada) receptor.errorEscucha("No se pudo preparar la escucha. Revisa que el celular tenga 100 MB libres."); });
        }
    }

    private static void borrar(File f) {
        File[] hijos = f.listFiles();
        if (hijos != null) for (File h : hijos) borrar(h);
        if (f.exists() && !f.delete()) Log.w("Escucha", "no se pudo borrar " + f);
    }

    private void descomprimir(File destino) throws IOException {
        String raiz = destino.getCanonicalPath() + File.separator;
        byte[] b = new byte[1 << 16];
        try (InputStream a = contexto.getAssets().open(ZIP); ZipInputStream z = new ZipInputStream(new BufferedInputStream(a, 1 << 16))) {
            for (ZipEntry e; (e = z.getNextEntry()) != null; ) {
                File f = new File(destino, e.getName());
                if (!(f.getCanonicalPath() + File.separator).startsWith(raiz)) throw new IOException("Ruta no válida: " + e.getName());
                if (e.isDirectory()) continue;
                File carpeta = f.getParentFile();
                if (carpeta != null && !carpeta.isDirectory() && !carpeta.mkdirs()) throw new IOException("No se pudo crear " + carpeta);
                try (OutputStream s = new FileOutputStream(f)) {
                    for (int n; (n = z.read(b)) > 0; ) s.write(b, 0, n);
                }
            }
        }
    }

    boolean encendida() { return quiere; }

    /** Requiere el permiso de micrófono ya concedido. */
    void encender() {
        quiere = true;
        if (modelo == null || servicio != null) return;
        try {
            reconocedor = new Recognizer(modelo, 16000f);
            servicio = new SpeechService(reconocedor, 16000f);
            servicio.startListening(this);
            actualizarPausa();
        } catch (IOException | RuntimeException e) {
            Log.e("Escucha", "encender", e);
            apagar();
            receptor.errorEscucha("No se pudo usar el micrófono. Cierra otras aplicaciones que lo estén usando.");
        }
    }

    void apagar() {
        quiere = false;
        soltar();
    }

    private void soltar() {
        if (servicio != null) { servicio.cancel(); servicio.shutdown(); servicio = null; }
        if (reconocedor != null) { reconocedor.close(); reconocedor = null; }
    }

    /** Mientras el celular habla no se escucha, para no transcribir su propia voz. */
    void silenciar(boolean si) {
        pantalla.removeCallbacks(volverAOir);
        if (si) { callada = true; actualizarPausa(); }
        else pantalla.postDelayed(volverAOir, 350);
    }

    private void actualizarPausa() {
        if (servicio != null) servicio.setPause(callada);
    }

    void cerrar() {
        cerrada = true;
        apagar();
        pantalla.removeCallbacks(volverAOir);
        if (modelo != null) { modelo.close(); modelo = null; }
    }

    private static String campo(String json, String nombre) {
        try {
            return new JSONObject(json).optString(nombre, "").trim();
        } catch (JSONException e) {
            return "";
        }
    }

    @Override public void onPartialResult(String json) {
        String t = campo(json, "partial");
        if (quiere && !callada && !t.isEmpty()) receptor.oyendo(t);
    }

    @Override public void onResult(String json) {
        String t = campo(json, "text");
        if (quiere && !callada && !t.isEmpty()) receptor.oido(t.substring(0, 1).toUpperCase() + t.substring(1));
    }

    @Override public void onFinalResult(String json) { onResult(json); }

    @Override public void onError(Exception e) {
        Log.e("Escucha", "onError", e);
        if (cerrada) return;
        apagar();
        receptor.errorEscucha("Se interrumpió el micrófono. Vuelve a tocar Escuchar.");
    }

    @Override public void onTimeout() { }
}
