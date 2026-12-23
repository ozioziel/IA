package com.google.mediapipe.tasks.core.logging;

import android.content.Context;

/**
 * Reemplaza la clase original de MediaPipe (Apache 2.0) para no enviar estadísticas de uso a internet.
 * La app no pide permiso de internet: la cámara y el micrófono se procesan solo en el celular.
 */
public final class TasksStatsLoggerFactory {
    public static TasksStatsLogger create(Context contexto, String tarea, String modo) {
        return TasksStatsDummyLogger.create(contexto, tarea, modo);
    }
}
