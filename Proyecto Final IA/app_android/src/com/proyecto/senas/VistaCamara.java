package com.proyecto.senas;

import android.content.Context;
import android.graphics.Bitmap;
import android.graphics.Canvas;
import android.graphics.Matrix;
import android.graphics.Paint;
import android.graphics.RectF;
import android.text.Layout;
import android.text.StaticLayout;
import android.text.TextPaint;
import android.util.AttributeSet;
import android.util.DisplayMetrics;
import android.view.View;

import java.util.concurrent.atomic.AtomicReference;

/**
 * Dibuja la cámara. En modo normal llena el espacio; en modo VR la dibuja dos veces (un ojo a cada lado),
 * con la deformación que compensan los lentes del casco y los subtítulos dentro de la imagen.
 */
public final class VistaCamara extends View {
    private static final int[][] HUESOS = {{0, 1}, {1, 2}, {2, 3}, {3, 4}, {0, 5}, {5, 6}, {6, 7}, {7, 8}, {5, 9}, {9, 10}, {10, 11},
            {11, 12}, {9, 13}, {13, 14}, {14, 15}, {15, 16}, {13, 17}, {0, 17}, {17, 18}, {18, 19}, {19, 20}};
    private static final int MALLA = 16;
    private static final float K1 = 0.16f, K2 = 0.06f;       // curvatura suave, común en cascos tipo Cardboard

    private final AtomicReference<Camara.Cuadro> siguiente = new AtomicReference<>();
    private Camara.Cuadro actual;
    private MotorSenas.Vista puntos;
    private boolean vr, mostrarPuntos = true;
    private float lentesMm = 62, tamanoImagen = 0.85f;
    private String senas = "", voz = "", aviso = "";
    private boolean viendo;

    private final Paint pincel = new Paint(Paint.FILTER_BITMAP_FLAG), hueso = new Paint(Paint.ANTI_ALIAS_FLAG), caja = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final TextPaint letra = new TextPaint(Paint.ANTI_ALIAS_FLAG);
    private final Matrix matriz = new Matrix();
    private final RectF marco = new RectF();
    private final float[] malla = new float[(MALLA + 1) * (MALLA + 1) * 2], lineas = new float[HUESOS.length * 4], punto = new float[2];
    private final int amarillo, marfil, fondoTexto;

    public VistaCamara(Context c, AttributeSet a) {
        super(c, a);
        amarillo = c.getColor(R.color.manos);
        marfil = c.getColor(R.color.voz);
        fondoTexto = c.getColor(R.color.fondo_subtitulo);
        hueso.setColor(amarillo);
        hueso.setStrokeCap(Paint.Cap.ROUND);
        letra.setTypeface(c.getResources().getFont(R.font.hiper_bold));
        setBackgroundColor(0xFF000000);
    }

    /** Se llama desde el hilo de la cámara. */
    void mostrar(Camara.Cuadro c) {
        c.tomar();
        Camara.Cuadro sobrante = siguiente.getAndSet(c);
        if (sobrante != null) sobrante.soltar();
        postInvalidateOnAnimation();
    }

    void puntos(MotorSenas.Vista v) { puntos = v; viendo = v.viendoSena; }

    void ajustar(boolean mostrarPuntos, float lentesMm, float tamanoImagen) {
        this.mostrarPuntos = mostrarPuntos;
        this.lentesMm = lentesMm;
        this.tamanoImagen = tamanoImagen;
        invalidate();
    }

    void modoVr(boolean si) { vr = si; invalidate(); }

    void subtitulos(String senas, String voz, String aviso) {
        this.senas = senas;
        this.voz = voz;
        this.aviso = aviso;
        if (vr) invalidate();
    }

    @Override protected void onDraw(Canvas canvas) {
        Camara.Cuadro nuevo = siguiente.getAndSet(null);
        if (nuevo != null) {
            if (actual != null) actual.soltar();
            actual = nuevo;
        }
        if (vr) dibujarVr(canvas);
        else dibujarNormal(canvas);
    }

    @Override protected void onDetachedFromWindow() {
        super.onDetachedFromWindow();
        Camara.Cuadro c = siguiente.getAndSet(null);
        if (c != null) c.soltar();
        if (actual != null) { actual.soltar(); actual = null; }
    }

    // ---------------------------------------------------------------- modo normal
    private void dibujarNormal(Canvas canvas) {
        if (actual == null || actual.imagen == null) return;
        Bitmap b = actual.imagen;
        float escala = Math.max((float) getWidth() / b.getWidth(), (float) getHeight() / b.getHeight());
        float ancho = b.getWidth() * escala, alto = b.getHeight() * escala;
        marco.set((getWidth() - ancho) / 2, (getHeight() - alto) / 2, (getWidth() + ancho) / 2, (getHeight() + alto) / 2);
        matriz.setScale(actual.frontal ? -escala : escala, escala);       // la cámara frontal se ve como espejo
        matriz.postTranslate(actual.frontal ? marco.right : marco.left, marco.top);
        canvas.drawBitmap(b, matriz, pincel);
        hueso.setStrokeWidth(getWidth() * 0.008f);
        dibujarManos(canvas, actual.frontal, false);
    }

    // ---------------------------------------------------------------- modo VR
    private void dibujarVr(Canvas canvas) {
        DisplayMetrics d = getResources().getDisplayMetrics();
        float mitad = getWidth() / 2f;
        // centro de cada lente; si la densidad reportada no es creíble se usa el centro de cada mitad
        float separacion = lentesMm / 25.4f * d.xdpi;
        if (separacion < mitad * 0.6f || separacion > mitad * 1.3f) separacion = mitad;
        for (int ojo = 0; ojo < 2; ojo++) {
            canvas.save();
            canvas.clipRect(ojo * mitad, 0, (ojo + 1) * mitad, getHeight());
            float cx = mitad + (ojo == 0 ? -separacion : separacion) / 2, cy = getHeight() / 2f;
            float ancho = mitad * tamanoImagen, proporcion = 0.75f;
            if (actual != null && actual.imagen != null) proporcion = (float) actual.imagen.getHeight() / actual.imagen.getWidth();
            float alto = ancho * proporcion;
            if (alto > getHeight()) { alto = getHeight(); ancho = alto / proporcion; }
            marco.set(cx - ancho / 2, cy - alto / 2, cx + ancho / 2, cy + alto / 2);
            if (actual != null && actual.imagen != null) {
                for (int j = 0, k = 0; j <= MALLA; j++)
                    for (int i = 0; i <= MALLA; i++, k += 2) {
                        ubicar((float) i / MALLA, (float) j / MALLA, false, true);
                        malla[k] = punto[0];
                        malla[k + 1] = punto[1];
                    }
                canvas.drawBitmapMesh(actual.imagen, MALLA, MALLA, malla, 0, null, 0, pincel);
                hueso.setStrokeWidth(ancho * 0.006f);
                dibujarManos(canvas, false, true);
            }
            dibujarSubtitulos(canvas, cx, cy + alto * 0.36f, ancho, alto);
            canvas.restore();
        }
    }

    private void dibujarSubtitulos(Canvas canvas, float cx, float base, float ancho, float alto) {
        float y = base;
        if (!voz.isEmpty()) y = texto(canvas, voz, cx, y, ancho, alto * 0.075f, marfil);
        if (!senas.isEmpty()) y = texto(canvas, senas, cx, y, ancho, alto * 0.10f, amarillo);
        if (!aviso.isEmpty()) texto(canvas, aviso, cx, y, ancho, alto * 0.052f, marfil);
        caja.setColor(viendo ? amarillo : fondoTexto);               // luz que confirma que está viendo una seña
        canvas.drawCircle(cx, base + alto * 0.05f, alto * 0.014f, caja);
    }

    /** Dibuja un subtítulo centrado cuyo borde inferior queda en y. Devuelve dónde va el siguiente, hacia arriba. */
    private float texto(Canvas canvas, String s, float cx, float y, float ancho, float tam, int color) {
        letra.setTextSize(tam);
        letra.setColor(color);
        int max = Math.round(ancho * 0.66f);
        StaticLayout t = StaticLayout.Builder.obtain(s, 0, s.length(), letra, max)
                .setAlignment(Layout.Alignment.ALIGN_CENTER).setIncludePad(false).build();
        float w = 0, margen = tam * 0.35f;
        for (int i = 0; i < t.getLineCount(); i++) w = Math.max(w, t.getLineWidth(i));
        float arriba = y - t.getHeight() - margen;
        caja.setColor(fondoTexto);
        canvas.drawRoundRect(cx - w / 2 - margen * 1.4f, arriba - margen, cx + w / 2 + margen * 1.4f, y, margen, margen, caja);
        canvas.save();
        canvas.translate(cx - max / 2f, arriba);
        t.draw(canvas);
        canvas.restore();
        return arriba - margen * 1.6f;
    }

    // ---------------------------------------------------------------- puntos de las manos
    private void dibujarManos(Canvas canvas, boolean espejo, boolean curvar) {
        if (!mostrarPuntos || puntos == null) return;
        for (float[] mano : new float[][]{puntos.izq, puntos.der}) {
            if (mano == null) continue;
            int k = 0;
            for (int[] h : HUESOS)
                for (int p : h) {
                    ubicar(mano[p * 3], mano[p * 3 + 1], espejo, curvar);
                    lineas[k++] = punto[0];
                    lineas[k++] = punto[1];
                }
            canvas.drawLines(lineas, hueso);
        }
    }

    /** De coordenadas de la imagen (0 a 1) a la pantalla. */
    private void ubicar(float x, float y, boolean espejo, boolean curvar) {
        if (espejo) x = 1 - x;
        if (!curvar) {
            punto[0] = marco.left + x * marco.width();
            punto[1] = marco.top + y * marco.height();
            return;
        }
        float radio = marco.width() / 2, dx = (x - 0.5f) * marco.width(), dy = (y - 0.5f) * marco.height();
        float r2 = (dx * dx + dy * dy) / (radio * radio), f = 1 / (1 + K1 * r2 + K2 * r2 * r2);
        punto[0] = marco.centerX() + dx * f;
        punto[1] = marco.centerY() + dy * f;
    }
}
