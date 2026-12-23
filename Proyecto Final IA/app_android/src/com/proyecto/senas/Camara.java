package com.proyecto.senas;

import android.annotation.SuppressLint;
import android.content.Context;
import android.graphics.Bitmap;
import android.graphics.ImageFormat;
import android.hardware.camera2.CameraAccessException;
import android.hardware.camera2.CameraCaptureSession;
import android.hardware.camera2.CameraCharacteristics;
import android.hardware.camera2.CameraDevice;
import android.hardware.camera2.CameraManager;
import android.hardware.camera2.CaptureRequest;
import android.hardware.camera2.params.StreamConfigurationMap;
import android.media.Image;
import android.media.ImageReader;
import android.os.Handler;
import android.os.HandlerThread;
import android.os.SystemClock;
import android.util.Log;
import android.util.Range;
import android.util.Size;
import android.view.Surface;

import java.nio.ByteBuffer;
import java.util.Collections;

/** Abre la cámara y entrega cada fotograma ya derecho (según cómo está girado el celular). */
final class Camara {
    interface Receptor {
        void fotograma(Cuadro cuadro);
        void errorCamara(String detalle);
    }

    /** Imagen reutilizable. Mientras alguien la lee (usos > 0) no se puede sobrescribir. */
    static final class Cuadro {
        Bitmap imagen;
        long tiempo;
        boolean frontal;
        private int usos;

        synchronized void tomar() { usos++; }
        synchronized void soltar() { usos--; }
        synchronized boolean libre() { return usos == 0; }
    }

    private final CameraManager servicio;
    private final Receptor receptor;
    private HandlerThread hilo;
    private Handler manejador;
    private CameraDevice dispositivo;
    private CameraCaptureSession sesion;
    private ImageReader lector;
    private boolean frontal;
    private int orientacionSensor, alturaPedida;
    private volatile int gradosPantalla;
    private int turno;                        // invalida respuestas de una apertura anterior
    private final Cuadro[] cuadros = {new Cuadro(), new Cuadro(), new Cuadro(), new Cuadro()};
    private int[] pixeles = new int[0];
    private byte[] y = new byte[0], u = new byte[0], v = new byte[0];

    Camara(Context contexto, Receptor receptor) {
        servicio = (CameraManager) contexto.getSystemService(Context.CAMERA_SERVICE);
        this.receptor = receptor;
    }

    /** rotacion: valor de Display.getRotation(). */
    void girar(int rotacion) {
        gradosPantalla = rotacion == Surface.ROTATION_90 ? 90 : rotacion == Surface.ROTATION_180 ? 180
                : rotacion == Surface.ROTATION_270 ? 270 : 0;
    }

    /** Se llama desde el hilo de la pantalla. */
    void abrir(boolean frontal, int altura) {
        cerrar();
        synchronized (this) {
            this.frontal = frontal;
            alturaPedida = altura;
            hilo = new HandlerThread("camara");
            hilo.start();
            manejador = new Handler(hilo.getLooper());
            int miTurno = ++turno;
            manejador.post(() -> conectar(miTurno));
        }
    }

    void cerrar() {
        HandlerThread h;
        CameraDevice d;
        CameraCaptureSession s;
        ImageReader l;
        synchronized (this) {
            turno++;
            h = hilo; d = dispositivo; s = sesion; l = lector;
            hilo = null; dispositivo = null; sesion = null; lector = null;
        }
        if (s != null) try { s.close(); } catch (RuntimeException e) { Log.w("Camara", e); }
        if (d != null) d.close();
        if (h != null) {                      // primero termina el fotograma en curso y después se libera la memoria
            h.quitSafely();
            try { h.join(1000); } catch (InterruptedException e) { Thread.currentThread().interrupt(); }
        }
        if (l != null) l.close();
    }

    private synchronized boolean vigente(int t) { return t == turno; }

    private void fallo(int t, String detalle) {
        if (vigente(t)) receptor.errorCamara(detalle);
    }

    private String buscar() throws CameraAccessException {
        String otra = null;
        int deseado = frontal ? CameraCharacteristics.LENS_FACING_FRONT : CameraCharacteristics.LENS_FACING_BACK;
        for (String id : servicio.getCameraIdList()) {
            Integer lado = servicio.getCameraCharacteristics(id).get(CameraCharacteristics.LENS_FACING);
            if (lado == null) continue;
            if (lado == deseado) return id;
            if (otra == null) otra = id;
        }
        if (otra != null) {
            Integer lado = servicio.getCameraCharacteristics(otra).get(CameraCharacteristics.LENS_FACING);
            frontal = lado != null && lado == CameraCharacteristics.LENS_FACING_FRONT;
        }
        return otra;
    }

    @SuppressLint("MissingPermission")
    private void conectar(int t) {
        try {
            String id = buscar();
            if (id == null) { fallo(t, "Este celular no tiene una cámara disponible"); return; }
            CameraCharacteristics c = servicio.getCameraCharacteristics(id);
            Integer sensor = c.get(CameraCharacteristics.SENSOR_ORIENTATION);
            orientacionSensor = sensor == null ? 90 : sensor;
            Size tam = tamano(c);
            synchronized (this) {
                if (!vigente(t)) return;
                lector = ImageReader.newInstance(tam.getWidth(), tam.getHeight(), ImageFormat.YUV_420_888, 3);
                lector.setOnImageAvailableListener(this::recibir, manejador);
            }
            servicio.openCamera(id, new CameraDevice.StateCallback() {
                @Override public void onOpened(CameraDevice d) {
                    synchronized (Camara.this) {
                        if (!vigente(t)) { d.close(); return; }
                        dispositivo = d;
                    }
                    iniciar(t, d, c);
                }
                @Override public void onDisconnected(CameraDevice d) {
                    d.close();
                    fallo(t, "Otra aplicación está usando la cámara");
                }
                @Override public void onError(CameraDevice d, int codigo) {
                    d.close();
                    fallo(t, "No se pudo abrir la cámara (código " + codigo + ")");
                }
            }, manejador);
        } catch (CameraAccessException | RuntimeException e) {
            Log.e("Camara", "conectar", e);
            fallo(t, "No se pudo abrir la cámara");
        }
    }

    /** La imagen 4:3 más pequeña que tenga al menos la altura pedida (el dataset también es 4:3). */
    private Size tamano(CameraCharacteristics c) {
        StreamConfigurationMap mapa = c.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP);
        Size[] tamanos = mapa == null ? null : mapa.getOutputSizes(ImageFormat.YUV_420_888);
        Size mejor = null;
        if (tamanos != null)
            for (Size s : tamanos)
                if (s.getWidth() * 3 == s.getHeight() * 4 && s.getHeight() >= alturaPedida && s.getHeight() <= 960
                        && (mejor == null || s.getHeight() < mejor.getHeight())) mejor = s;
        return mejor == null ? new Size(640, 480) : mejor;
    }

    private void iniciar(int t, CameraDevice camara, CameraCharacteristics c) {
        try {
            Surface destino;
            synchronized (this) {
                if (!vigente(t)) return;
                destino = lector.getSurface();
            }
            CaptureRequest.Builder pedido = camara.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW);
            pedido.addTarget(destino);
            int[] modos = c.get(CameraCharacteristics.CONTROL_AF_AVAILABLE_MODES);
            if (modos != null) for (int m : modos)
                if (m == CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_VIDEO) pedido.set(CaptureRequest.CONTROL_AF_MODE, m);
            Range<Integer> mejor = null;
            Range<Integer>[] rangos = c.get(CameraCharacteristics.CONTROL_AE_AVAILABLE_TARGET_FPS_RANGES);
            if (rangos != null) for (Range<Integer> r : rangos)      // 30 fps, pero que pueda bajar a 15 con poca luz
                if (r.getUpper() == 30 && r.getLower() >= 15 && (mejor == null || r.getLower() < mejor.getLower())) mejor = r;
            if (mejor != null) pedido.set(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, mejor);
            camara.createCaptureSession(Collections.singletonList(destino), new CameraCaptureSession.StateCallback() {
                @Override public void onConfigured(CameraCaptureSession s) {
                    synchronized (Camara.this) {
                        if (!vigente(t)) { s.close(); return; }
                        sesion = s;
                    }
                    try {
                        s.setRepeatingRequest(pedido.build(), null, manejador);
                    } catch (CameraAccessException | IllegalStateException e) {
                        Log.e("Camara", "repetir", e);
                        fallo(t, "La cámara dejó de responder");
                    }
                }
                @Override public void onConfigureFailed(CameraCaptureSession s) {
                    fallo(t, "La cámara no acepta esta configuración");
                }
            }, manejador);
        } catch (CameraAccessException | RuntimeException e) {
            Log.e("Camara", "iniciar", e);
            fallo(t, "No se pudo iniciar la cámara");
        }
    }

    private void recibir(ImageReader r) {
        try (Image img = r.acquireLatestImage()) {
            if (img == null) return;
            Cuadro libre = null;
            for (Cuadro c : cuadros) if (c.libre()) { libre = c; break; }
            if (libre == null) return;
            libre.tomar();
            try {
                int giro = frontal ? (orientacionSensor + gradosPantalla) % 360 : (orientacionSensor - gradosPantalla + 360) % 360;
                convertir(img, giro, libre);
                libre.tiempo = SystemClock.uptimeMillis();
                libre.frontal = frontal;
                receptor.fotograma(libre);
            } finally {
                libre.soltar();
            }
        } catch (IllegalStateException e) {
            Log.w("Camara", "fotograma descartado", e);       // la cámara se cerró mientras llegaba la imagen
        }
    }

    private static byte[] leer(ByteBuffer b, byte[] destino) {
        int n = b.remaining();
        if (destino.length < n) destino = new byte[n];
        b.get(destino, 0, n);
        return destino;
    }

    /** YUV -> ARGB girando la imagen "giro" grados en sentido horario. */
    private void convertir(Image img, int giro, Cuadro salida) {
        int w = img.getWidth(), h = img.getHeight();
        Image.Plane[] p = img.getPlanes();
        y = leer(p[0].getBuffer(), y);
        u = leer(p[1].getBuffer(), u);
        v = leer(p[2].getBuffer(), v);
        if (pixeles.length != w * h) pixeles = new int[w * h];
        boolean acostada = giro == 90 || giro == 270;
        int ancho = acostada ? h : w, alto = acostada ? w : h;
        Conversion.yuvAArgb(y, u, v, w, h, p[0].getRowStride(), p[0].getPixelStride(),
                p[1].getRowStride(), p[1].getPixelStride(), giro, pixeles);
        if (salida.imagen == null || salida.imagen.getWidth() != ancho || salida.imagen.getHeight() != alto)
            salida.imagen = Bitmap.createBitmap(ancho, alto, Bitmap.Config.ARGB_8888);
        salida.imagen.setPixels(pixeles, 0, ancho, 0, 0, ancho, alto);
    }
}
