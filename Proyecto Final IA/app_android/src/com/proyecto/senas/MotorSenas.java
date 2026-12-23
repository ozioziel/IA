package com.proyecto.senas;

import android.content.Context;
import android.os.Handler;
import android.os.HandlerThread;
import android.os.Looper;
import android.util.Log;

import com.google.mediapipe.framework.image.BitmapImageBuilder;
import com.google.mediapipe.framework.image.MPImage;
import com.google.mediapipe.tasks.components.containers.NormalizedLandmark;
import com.google.mediapipe.tasks.core.BaseOptions;
import com.google.mediapipe.tasks.vision.core.RunningMode;
import com.google.mediapipe.tasks.vision.holisticlandmarker.HolisticLandmarker;
import com.google.mediapipe.tasks.vision.holisticlandmarker.HolisticLandmarker.HolisticLandmarkerOptions;
import com.google.mediapipe.tasks.vision.holisticlandmarker.HolisticLandmarkerResult;
import com.proyecto.senas.nucleo.DetectorSenas;
import com.proyecto.senas.nucleo.ModeloSenas;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.ByteBuffer;
import java.util.List;
import java.util.concurrent.atomic.AtomicBoolean;

/** Cámara -> puntos de MediaPipe -> detector de seña -> modelo. Todo en un hilo propio para no frenar la pantalla. */
final class MotorSenas {
    /** Lo que se ve en un fotograma; sirve para dibujar los puntos y dar indicaciones. */
    static final class Vista {
        float[] izq, der, pose;
        boolean viendoSena;
        float fps;
    }

    /** Todos los avisos llegan en el hilo de la pantalla. */
    interface Receptor {
        void motorListo(ModeloSenas modelo);
        void vista(Vista v);
        void sena(ModeloSenas.Prediccion p);
        void errorMotor(String detalle);
    }

    private final Context contexto;
    private final Receptor receptor;
    private final Handler pantalla = new Handler(Looper.getMainLooper());
    private final HandlerThread hilo = new HandlerThread("senas");
    private final Handler manejador;
    private final AtomicBoolean ocupado = new AtomicBoolean(true);
    private final DetectorSenas detector = new DetectorSenas();
    private HolisticLandmarker puntos;
    private ModeloSenas modelo;
    private long anterior;
    private float fps;
    private int fallos;

    MotorSenas(Context contexto, Receptor receptor) {
        this.contexto = contexto.getApplicationContext();
        this.receptor = receptor;
        hilo.start();
        manejador = new Handler(hilo.getLooper());
        manejador.post(this::cargar);
    }

    private static byte[] leerTodo(InputStream entrada) throws IOException {
        try (InputStream e = entrada) {
            ByteArrayOutputStream s = new ByteArrayOutputStream(Math.max(e.available(), 1 << 14));
            byte[] b = new byte[1 << 16];
            for (int n; (n = e.read(b)) > 0; ) s.write(b, 0, n);
            return s.toByteArray();
        }
    }

    private void cargar() {
        try {
            modelo = ModeloSenas.leer(contexto.getAssets().open("modelo_senas.bin"));
            byte[] datos = leerTodo(contexto.getAssets().open("holistic_landmarker.task"));
            ByteBuffer b = ByteBuffer.allocateDirect(datos.length);
            b.put(datos);
            b.rewind();
            puntos = HolisticLandmarker.createFromOptions(contexto, HolisticLandmarkerOptions.builder()
                    .setBaseOptions(BaseOptions.builder().setModelAssetBuffer(b).build())
                    .setRunningMode(RunningMode.VIDEO)
                    .build());
            pantalla.post(() -> receptor.motorListo(modelo));
            ocupado.set(false);
        } catch (IOException | RuntimeException | LinkageError e) {
            Log.e("MotorSenas", "cargar", e);
            pantalla.post(() -> receptor.errorMotor("No se pudo cargar el reconocimiento de señas: " + e.getMessage()));
        }
    }

    /** Se llama con cada fotograma; si todavía se está analizando el anterior, este se salta. */
    void ofrecer(Camara.Cuadro cuadro) {
        if (!ocupado.compareAndSet(false, true)) return;
        cuadro.tomar();
        if (!manejador.post(() -> analizar(cuadro))) cuadro.soltar();
    }

    void reiniciar() {
        manejador.post(detector::reiniciar);
    }

    void cerrar() {
        pantalla.removeCallbacksAndMessages(null);
        manejador.post(() -> {
            if (puntos != null) puntos.close();
            puntos = null;
        });
        hilo.quitSafely();
    }

    private void analizar(Camara.Cuadro cuadro) {
        try {
            if (puntos == null) return;
            long t = Math.max(cuadro.tiempo, anterior + 1);          // MediaPipe exige tiempos crecientes
            double aspecto = (double) cuadro.imagen.getWidth() / cuadro.imagen.getHeight();
            MPImage imagen = new BitmapImageBuilder(cuadro.imagen).build();
            HolisticLandmarkerResult r = puntos.detectForVideo(imagen, t);
            if (anterior > 0 && t - anterior < 2000) {
                float actual = 1000f / (t - anterior);
                fps = fps == 0 ? actual : fps * 0.9f + actual * 0.1f;
            }
            anterior = t;
            Vista v = new Vista();
            v.izq = copiar(r.leftHandLandmarks(), 21);
            v.der = copiar(r.rightHandLandmarks(), 21);
            v.pose = copiar(r.poseLandmarks(), 33);
            v.fps = fps;
            float[][] secuencia = detector.agregar(t, v.izq, v.der, v.pose, aspecto);
            v.viendoSena = detector.estado() == DetectorSenas.Estado.VIENDO_SENA;
            ModeloSenas.Prediccion p = secuencia == null ? null : modelo.predecir(secuencia);
            fallos = 0;
            pantalla.post(() -> {
                receptor.vista(v);
                if (p != null) receptor.sena(p);
            });
        } catch (RuntimeException e) {
            Log.e("MotorSenas", "analizar", e);
            if (++fallos == 10) pantalla.post(() -> receptor.errorMotor("El análisis de la cámara está fallando: " + e.getMessage()));
        } finally {
            cuadro.soltar();
            ocupado.set(false);
        }
    }

    private static float[] copiar(List<NormalizedLandmark> lista, int n) {
        if (lista == null || lista.size() < n) return null;
        float[] v = new float[n * 3];
        for (int i = 0; i < n; i++) {
            NormalizedLandmark q = lista.get(i);
            v[i * 3] = q.x();
            v[i * 3 + 1] = q.y();
            v[i * 3 + 2] = q.z();
        }
        return v;
    }
}
