package com.proyecto.senas;

import android.content.Context;
import android.content.res.AssetFileDescriptor;
import android.media.AudioAttributes;
import android.media.MediaPlayer;
import android.media.PlaybackParams;
import android.os.Handler;
import android.os.Looper;
import android.speech.tts.TextToSpeech;
import android.speech.tts.UtteranceProgressListener;
import android.util.Log;

import java.io.IOException;
import java.text.Normalizer;
import java.util.ArrayDeque;
import java.util.Locale;

/**
 * Dice los textos en voz alta, uno detrás de otro.
 * Usa la voz en español del celular; si no hay ninguna instalada, reproduce las palabras y frases grabadas en la app.
 */
final class Voz {
    interface Receptor { void hablando(boolean si); }

    private final Context contexto;
    private final Receptor receptor;
    private final Handler pantalla = new Handler(Looper.getMainLooper());
    private final ArrayDeque<String> cola = new ArrayDeque<>();
    private final AudioAttributes atributos = new AudioAttributes.Builder()
            .setUsage(AudioAttributes.USAGE_MEDIA).setContentType(AudioAttributes.CONTENT_TYPE_SPEECH).build();
    private TextToSpeech sistema;
    private boolean sistemaListo, ocupada;
    private MediaPlayer reproductor;
    private float velocidad = 1f;
    private final Runnable vencida = this::siguiente;

    Voz(Context contexto, Receptor receptor) {
        this.contexto = contexto.getApplicationContext();
        this.receptor = receptor;
        sistema = new TextToSpeech(this.contexto, estado -> pantalla.post(() -> prepararSistema(estado)));
    }

    private void prepararSistema(int estado) {
        if (sistema == null || estado != TextToSpeech.SUCCESS) return;
        for (Locale l : new Locale[]{new Locale("es", "BO"), new Locale("es", "US"), new Locale("es", "MX"), new Locale("es", "ES"), new Locale("es")})
            if (sistema.setLanguage(l) >= TextToSpeech.LANG_AVAILABLE) { sistemaListo = true; break; }
        sistema.setAudioAttributes(atributos);
        sistema.setOnUtteranceProgressListener(new UtteranceProgressListener() {
            @Override public void onStart(String id) { }
            @Override public void onDone(String id) { pantalla.post(Voz.this::siguiente); }
            @Override public void onError(String id) { pantalla.post(Voz.this::siguiente); }
        });
    }

    /** Hace falta solo para repetir en voz alta lo que se escucha. */
    boolean hayVozDelSistema() { return sistemaListo; }

    void velocidad(float v) { velocidad = v; }

    void decir(String texto) {
        if (cola.size() >= 3) cola.removeFirst();          // si se acumulan, importa más lo reciente
        cola.addLast(texto);
        if (ocupada) return;
        ocupada = true;
        receptor.hablando(true);
        siguiente();
    }

    void callar() {
        cola.clear();
        pantalla.removeCallbacks(vencida);
        soltarReproductor();
        if (!ocupada) return;
        if (sistemaListo && sistema != null) sistema.stop();
        ocupada = false;
        receptor.hablando(false);
    }

    void cerrar() {
        callar();
        pantalla.removeCallbacksAndMessages(null);
        if (sistema != null) { sistema.shutdown(); sistema = null; }
    }

    private void soltarReproductor() {
        if (reproductor != null) { reproductor.release(); reproductor = null; }
    }

    private void siguiente() {
        pantalla.removeCallbacks(vencida);
        soltarReproductor();
        if (!ocupada) return;                              // aviso tardío de algo que ya se calló
        String texto = cola.pollFirst();
        if (texto == null) {
            ocupada = false;
            receptor.hablando(false);
            return;
        }
        pantalla.postDelayed(vencida, 15000);              // por si el motor de voz nunca avisa que terminó
        if (sistemaListo && sistema != null) {
            sistema.setSpeechRate(velocidad);
            if (sistema.speak(texto, TextToSpeech.QUEUE_FLUSH, null, "t" + System.nanoTime()) == TextToSpeech.SUCCESS) return;
        }
        if (grabado(texto)) return;
        pantalla.post(this::siguiente);
    }

    /** Nombre del archivo grabado; lo calcula igual scripts/generar_voz_app.py. */
    static String archivo(String texto) {
        String s = Normalizer.normalize(texto.toLowerCase(Locale.ROOT), Normalizer.Form.NFD).replaceAll("\\p{M}+", "");
        return "voz/" + s.replaceAll("[^a-z0-9]+", "_").replaceAll("^_|_$", "") + ".wav";
    }

    private boolean grabado(String texto) {
        MediaPlayer m = new MediaPlayer();
        try (AssetFileDescriptor a = contexto.getAssets().openFd(archivo(texto))) {
            m.setAudioAttributes(atributos);
            m.setDataSource(a.getFileDescriptor(), a.getStartOffset(), a.getLength());
            m.setOnCompletionListener(x -> siguiente());
            m.setOnErrorListener((x, que, extra) -> { siguiente(); return true; });
            m.prepare();
            m.start();
            if (velocidad != 1f) m.setPlaybackParams(new PlaybackParams().setSpeed(velocidad));
            reproductor = m;
            return true;
        } catch (IOException | RuntimeException e) {
            Log.i("Voz", "sin grabación para: " + texto);
            m.release();
            return false;
        }
    }
}
