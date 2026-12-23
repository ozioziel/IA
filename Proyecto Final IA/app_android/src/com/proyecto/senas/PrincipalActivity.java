package com.proyecto.senas;

import android.Manifest;
import android.app.Activity;
import android.app.AlertDialog;
import android.content.Intent;
import android.content.SharedPreferences;
import android.content.pm.ActivityInfo;
import android.content.pm.PackageManager;
import android.hardware.display.DisplayManager;
import android.media.AudioManager;
import android.net.Uri;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.os.SystemClock;
import android.provider.Settings;
import android.view.HapticFeedbackConstants;
import android.view.LayoutInflater;
import android.view.View;
import android.view.ViewGroup;
import android.view.WindowManager;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.SeekBar;
import android.widget.Switch;
import android.widget.TextView;

import com.proyecto.senas.nucleo.Frases;
import com.proyecto.senas.nucleo.ModeloSenas;

import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

/** Pantalla única: conversación entre una persona que hace señas y una que habla, en modo normal o dentro de un casco VR. */
public final class PrincipalActivity extends Activity
        implements Camara.Receptor, MotorSenas.Receptor, Voz.Receptor, Escucha.Receptor {
    private static final int PERMISOS = 1, MAX_MENSAJES = 40;
    private static final long DURACION_SUBTITULO = 6000, DURACION_AVISO = 3000;

    private final Handler pantalla = new Handler(Looper.getMainLooper());
    private final Frases frases = new Frases();
    private SharedPreferences ajustes;
    private VistaCamara vista;
    private View panel;
    private TextView estado, parcial, vacio, botonEscuchar;
    private LinearLayout mensajes;
    private ScrollView lista;
    private Camara camara;
    private MotorSenas motor;
    private Voz voz;
    private Escucha escucha;
    private ModeloSenas modelo;

    private boolean frontal, vr, visible, escuchaLista, faltaCamara;
    private String errorMotor, ultimoDicho = "";
    private String subSenas = "", subVoz = "", aviso = "";
    private long finSenas, finVoz, finAviso, ultimaPersona;
    private MotorSenas.Vista ultimaVista;
    private TextView mensajeAbierto;                       // frase de señas que todavía puede crecer

    private final DisplayManager.DisplayListener alGirar = new DisplayManager.DisplayListener() {
        @Override public void onDisplayAdded(int id) { }
        @Override public void onDisplayRemoved(int id) { }
        @Override public void onDisplayChanged(int id) { camara.girar(getWindowManager().getDefaultDisplay().getRotation()); }
    };

    private final Runnable reloj = new Runnable() {
        @Override public void run() {
            refrescar();
            pantalla.postDelayed(this, 250);
        }
    };

    @Override protected void onCreate(Bundle guardado) {
        super.onCreate(guardado);
        setContentView(R.layout.principal);
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        setVolumeControlStream(AudioManager.STREAM_MUSIC);
        ajustes = getSharedPreferences("ajustes", MODE_PRIVATE);
        frontal = ajustes.getBoolean("frontal", true);
        vista = findViewById(R.id.vista);
        panel = findViewById(R.id.panel);
        estado = findViewById(R.id.estado);
        parcial = findViewById(R.id.parcial);
        vacio = findViewById(R.id.vacio);
        mensajes = findViewById(R.id.mensajes);
        lista = findViewById(R.id.lista);
        botonEscuchar = findViewById(R.id.boton_escuchar);
        botonEscuchar.setOnClickListener(v -> alternarEscucha());
        findViewById(R.id.boton_camara).setOnClickListener(v -> cambiarCamara());
        findViewById(R.id.boton_vr).setOnClickListener(v -> entrarVr(true));
        findViewById(R.id.boton_ajustes).setOnClickListener(v -> mostrarAjustes());
        estado.setOnClickListener(v -> { if (faltaCamara) pedirCamara(); });
        vista.setOnClickListener(v -> { if (vr && !ultimoDicho.isEmpty()) voz.decir(ultimoDicho); });
        vista.setOnLongClickListener(v -> {
            if (!vr) return false;
            v.performHapticFeedback(HapticFeedbackConstants.LONG_PRESS);
            entrarVr(false);
            return true;
        });

        camara = new Camara(this, this);
        motor = new MotorSenas(this, this);
        voz = new Voz(this, this);
        escucha = new Escucha(this, this);
        aplicarAjustes();
        getSystemService(DisplayManager.class).registerDisplayListener(alGirar, pantalla);

        List<String> faltan = new ArrayList<>();
        for (String p : new String[]{Manifest.permission.CAMERA, Manifest.permission.RECORD_AUDIO})
            if (!tiene(p)) faltan.add(p);
        if (!faltan.isEmpty()) requestPermissions(faltan.toArray(new String[0]), PERMISOS);
    }

    @Override protected void onResume() {
        super.onResume();
        visible = true;
        ultimaPersona = SystemClock.uptimeMillis();
        abrirCamara();
        if (tiene(Manifest.permission.RECORD_AUDIO) && ajustes.getBoolean("escuchar", true)) escucha.encender();
        pantalla.post(reloj);
        if (vr) pantallaCompleta(true);
    }

    @Override protected void onPause() {
        visible = false;
        pantalla.removeCallbacks(reloj);
        camara.cerrar();
        escucha.apagar();
        voz.callar();
        motor.reiniciar();
        super.onPause();
    }

    @Override protected void onDestroy() {
        getSystemService(DisplayManager.class).unregisterDisplayListener(alGirar);
        camara.cerrar();
        motor.cerrar();
        escucha.cerrar();
        voz.cerrar();
        pantalla.removeCallbacksAndMessages(null);
        super.onDestroy();
    }

    @Override public void onBackPressed() {
        if (vr) entrarVr(false);
        else super.onBackPressed();
    }

    @Override public void onWindowFocusChanged(boolean foco) {
        super.onWindowFocusChanged(foco);
        if (foco && vr) pantallaCompleta(true);
    }

    // ---------------------------------------------------------------- permisos
    private boolean tiene(String permiso) {
        return checkSelfPermission(permiso) == PackageManager.PERMISSION_GRANTED;
    }

    @Override public void onRequestPermissionsResult(int codigo, String[] permisos, int[] resultados) {
        for (int i = 0; i < permisos.length; i++) {
            boolean si = resultados.length > i && resultados[i] == PackageManager.PERMISSION_GRANTED;
            if (permisos[i].equals(Manifest.permission.RECORD_AUDIO)) {
                ajustes.edit().putBoolean("escuchar", si).apply();
                if (si && visible) escucha.encender();
            } else if (si && visible) abrirCamara();
        }
        refrescar();
    }

    private void pedirCamara() {
        if (shouldShowRequestPermissionRationale(Manifest.permission.CAMERA))
            requestPermissions(new String[]{Manifest.permission.CAMERA}, PERMISOS);
        else abrirPermisos();
    }

    private void abrirPermisos() {
        startActivity(new Intent(Settings.ACTION_APPLICATION_DETAILS_SETTINGS, Uri.fromParts("package", getPackageName(), null)));
    }

    // ---------------------------------------------------------------- cámara y modos
    private void abrirCamara() {
        faltaCamara = !tiene(Manifest.permission.CAMERA);
        if (faltaCamara || !visible) return;
        camara.girar(getWindowManager().getDefaultDisplay().getRotation());
        camara.abrir(!vr && frontal, vr ? 720 : 480);
        motor.reiniciar();
    }

    private void cambiarCamara() {
        frontal = !frontal;
        ajustes.edit().putBoolean("frontal", frontal).apply();
        avisar(getString(frontal ? R.string.camara_frontal : R.string.camara_trasera));
        abrirCamara();
    }

    private void entrarVr(boolean si) {
        vr = si;
        panel.setVisibility(si ? View.GONE : View.VISIBLE);
        estado.setVisibility(si ? View.GONE : View.VISIBLE);
        setRequestedOrientation(si ? ActivityInfo.SCREEN_ORIENTATION_SENSOR_LANDSCAPE : ActivityInfo.SCREEN_ORIENTATION_PORTRAIT);
        vista.modoVr(si);
        pantallaCompleta(si);
        abrirCamara();
        if (si) avisar(getString(R.string.ayuda_vr), 8000);
        refrescar();
    }

    @SuppressWarnings("deprecation")
    private void pantallaCompleta(boolean si) {
        WindowManager.LayoutParams p = getWindow().getAttributes();
        p.screenBrightness = si ? 1f : WindowManager.LayoutParams.BRIGHTNESS_OVERRIDE_NONE;
        if (android.os.Build.VERSION.SDK_INT >= 28)
            p.layoutInDisplayCutoutMode = si ? WindowManager.LayoutParams.LAYOUT_IN_DISPLAY_CUTOUT_MODE_SHORT_EDGES
                    : WindowManager.LayoutParams.LAYOUT_IN_DISPLAY_CUTOUT_MODE_DEFAULT;
        getWindow().setAttributes(p);
        getWindow().getDecorView().setSystemUiVisibility(!si ? View.SYSTEM_UI_FLAG_VISIBLE
                : View.SYSTEM_UI_FLAG_IMMERSIVE_STICKY | View.SYSTEM_UI_FLAG_FULLSCREEN | View.SYSTEM_UI_FLAG_HIDE_NAVIGATION
                | View.SYSTEM_UI_FLAG_LAYOUT_FULLSCREEN | View.SYSTEM_UI_FLAG_LAYOUT_HIDE_NAVIGATION | View.SYSTEM_UI_FLAG_LAYOUT_STABLE);
    }

    @Override public void fotograma(Camara.Cuadro cuadro) {    // hilo de la cámara
        vista.mostrar(cuadro);
        motor.ofrecer(cuadro);
    }

    @Override public void errorCamara(String detalle) {
        pantalla.post(() -> avisar(detalle, 8000));
    }

    // ---------------------------------------------------------------- señas -> texto y voz
    @Override public void motorListo(ModeloSenas m) {
        modelo = m;
        ultimaPersona = SystemClock.uptimeMillis();
        refrescar();
    }

    @Override public void errorMotor(String detalle) {
        errorMotor = detalle;
        refrescar();
    }

    @Override public void vista(MotorSenas.Vista v) {
        ultimaVista = v;
        if (v.pose != null) ultimaPersona = SystemClock.uptimeMillis();
        vista.puntos(v);
        refrescar();
    }

    @Override public void sena(ModeloSenas.Prediccion p) {
        if (!p.aceptada) {
            avisar(p.motivo.equals("desconocida") ? getString(R.string.sena_desconocida)
                    : getString(R.string.sena_dudosa, sinSignos(p.texto), sinSignos(p.textoSegunda)));
            return;
        }
        long ahora = SystemClock.uptimeMillis();
        Frases.Resultado r = frases.agregar(p.palabra, p.texto, ahora);
        if (r.continua && mensajeAbierto != null) mensajeAbierto.setText(r.frase);
        else mensajeAbierto = agregarMensaje(r.frase, true);
        ultimoDicho = r.frase;
        subSenas = r.frase;
        finSenas = ahora + DURACION_SUBTITULO;
        finAviso = 0;
        voz.decir(r.hablar);
        refrescar();
    }

    private static String sinSignos(String s) { return s.replaceAll("[¿?]", "").toLowerCase(Locale.ROOT); }

    // ---------------------------------------------------------------- voz -> texto
    private void alternarEscucha() {
        if (!tiene(Manifest.permission.RECORD_AUDIO)) {
            if (shouldShowRequestPermissionRationale(Manifest.permission.RECORD_AUDIO))
                requestPermissions(new String[]{Manifest.permission.RECORD_AUDIO}, PERMISOS);
            else abrirPermisos();
            return;
        }
        boolean encender = !escucha.encendida();
        ajustes.edit().putBoolean("escuchar", encender).apply();
        if (encender) escucha.encender();
        else escucha.apagar();
        parcial.setText("");
        refrescar();
    }

    @Override public void hablando(boolean si) {
        if (escucha != null) escucha.silenciar(si);
    }

    @Override public void escuchaLista() {
        escuchaLista = true;
        refrescar();
    }

    @Override public void oyendo(String texto) {
        parcial.setText(texto);
        parcial.setVisibility(View.VISIBLE);
        subVoz = texto;
        finVoz = SystemClock.uptimeMillis() + DURACION_SUBTITULO;
        refrescar();
    }

    @Override public void oido(String texto) {
        parcial.setText("");
        if (texto.length() < 2) return;                    // ruidos sueltos
        mensajeAbierto = null;
        agregarMensaje(texto, false);
        subVoz = texto;
        finVoz = SystemClock.uptimeMillis() + DURACION_SUBTITULO;
        if (ajustes.getBoolean("repetir", false)) voz.decir(texto);
        refrescar();
    }

    @Override public void errorEscucha(String detalle) {
        avisar(detalle, 8000);
        refrescar();
    }

    // ---------------------------------------------------------------- pantalla
    private TextView agregarMensaje(String texto, boolean deSenas) {
        vacio.setVisibility(View.GONE);
        for (int i = 0; i < mensajes.getChildCount(); i++) {       // solo el último va en grande
            TextView t = mensajes.getChildAt(i).findViewById(R.id.texto);
            t.setTextSize(19);
            mensajes.getChildAt(i).setAlpha(0.72f);
        }
        if (mensajes.getChildCount() >= MAX_MENSAJES) mensajes.removeViewAt(0);
        View m = LayoutInflater.from(this).inflate(R.layout.mensaje, mensajes, false);
        TextView quien = m.findViewById(R.id.quien), t = m.findViewById(R.id.texto);
        quien.setText(deSenas ? R.string.quien_senas : R.string.quien_voz);
        int color = getColor(deSenas ? R.color.manos : R.color.voz);
        quien.setTextColor(color);
        t.setTextColor(color);
        t.setText(texto);
        m.setOnClickListener(v -> voz.decir(t.getText().toString()));
        mensajes.addView(m);
        lista.post(() -> lista.fullScroll(View.FOCUS_DOWN));
        return t;
    }

    private void avisar(String texto) { avisar(texto, DURACION_AVISO); }

    private void avisar(String texto, long duracion) {
        aviso = texto;
        finAviso = SystemClock.uptimeMillis() + duracion;
        refrescar();
    }

    private String situacion(long ahora) {
        if (faltaCamara) return getString(R.string.falta_camara);
        if (errorMotor != null) return errorMotor;
        if (ahora < finAviso) return aviso;
        if (modelo == null) return getString(R.string.preparando_senas);
        if (ultimaVista != null && ultimaVista.viendoSena) return getString(R.string.viendo);
        if (ahora - ultimaPersona > 1500) return getString(R.string.sin_persona);
        return getString(R.string.listo);
    }

    private void refrescar() {
        long ahora = SystemClock.uptimeMillis();
        if (ahora > finSenas) subSenas = "";
        if (ahora > finVoz) subVoz = "";
        String s = situacion(ahora);
        if (!s.contentEquals(estado.getText())) estado.setText(s);
        boolean viendo = ultimaVista != null && ultimaVista.viendoSena && ahora >= finAviso;
        estado.setActivated(viendo);
        boolean oye = escucha != null && escucha.encendida();
        botonEscuchar.setSelected(oye);
        String b = getString(!oye ? R.string.escuchar : escuchaLista ? R.string.escuchando : R.string.preparando_voz);
        if (!b.contentEquals(botonEscuchar.getText())) botonEscuchar.setText(b);
        boolean normal = s.equals(getString(R.string.listo)) || s.equals(getString(R.string.viendo));
        vista.subtitulos(subSenas, subVoz, normal ? "" : s);
    }

    private void aplicarAjustes() {
        vista.ajustar(ajustes.getBoolean("puntos", true), ajustes.getInt("lentes", 62), ajustes.getInt("tamano", 85) / 100f);
        voz.velocidad(ajustes.getInt("velocidad", 100) / 100f);
    }

    private void mostrarAjustes() {
        View v = LayoutInflater.from(this).inflate(R.layout.ajustes, (ViewGroup) null);
        interruptor(v, R.id.ajuste_puntos, "puntos", true);
        interruptor(v, R.id.ajuste_repetir, "repetir", false);
        deslizador(v, R.id.velocidad, R.id.velocidad_valor, "velocidad", 100, 60, 150, R.string.valor_porcentaje);
        deslizador(v, R.id.lentes, R.id.lentes_valor, "lentes", 62, 54, 74, R.string.valor_mm);
        deslizador(v, R.id.tamano, R.id.tamano_valor, "tamano", 85, 60, 110, R.string.valor_porcentaje);
        TextView palabras = v.findViewById(R.id.palabras), rendimiento = v.findViewById(R.id.rendimiento);
        if (modelo != null) {
            StringBuilder s = new StringBuilder();
            for (int i = 0; i < modelo.clases.length; i++)
                s.append(i == 0 ? "" : "\n").append(modelo.traducciones[i]).append("  ·  ").append(modelo.clases[i]);
            palabras.setText(s);
        }
        rendimiento.setText(ultimaVista == null ? getString(R.string.sin_medir)
                : getString(R.string.rendimiento, Math.round(ultimaVista.fps)));
        new AlertDialog.Builder(this).setView(v).setPositiveButton(R.string.cerrar, null).show();
    }

    private void interruptor(View v, int id, String clave, boolean defecto) {
        Switch s = v.findViewById(id);
        s.setChecked(ajustes.getBoolean(clave, defecto));
        s.setOnCheckedChangeListener((b, si) -> {
            ajustes.edit().putBoolean(clave, si).apply();
            aplicarAjustes();
            if (clave.equals("repetir") && si && !voz.hayVozDelSistema()) avisar(getString(R.string.sin_voz_sistema), 8000);
        });
    }

    private void deslizador(View v, int id, int idValor, String clave, int defecto, int min, int max, int formato) {
        SeekBar s = v.findViewById(id);
        TextView valor = v.findViewById(idValor);
        s.setMax(max - min);
        s.setProgress(ajustes.getInt(clave, defecto) - min);
        valor.setText(getString(formato, s.getProgress() + min));
        s.setOnSeekBarChangeListener(new SeekBar.OnSeekBarChangeListener() {
            @Override public void onProgressChanged(SeekBar b, int p, boolean usuario) {
                valor.setText(getString(formato, p + min));
                ajustes.edit().putInt(clave, p + min).apply();
                aplicarAjustes();
            }
            @Override public void onStartTrackingTouch(SeekBar b) { }
            @Override public void onStopTrackingTouch(SeekBar b) { }
        });
    }
}
