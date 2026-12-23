package com.proyecto.senas.nucleo;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Une palabras seguidas en frases naturales del español ("bien" + "mañana" = "Buenos días").
 * Cada palabra se dice al momento; si con la anterior forma una frase conocida, se dice la frase.
 */
public final class Frases {
    public static final long PAUSA_FRASE_MS = 4000;

    public static final class Resultado {
        public String hablar;       // lo que se dice en voz alta ahora
        public String frase;        // el subtítulo completo de la frase actual
        public boolean continua;    // true si amplía la frase anterior
    }

    private static final Map<String, String> REGLAS = new LinkedHashMap<>();
    static {
        REGLAS.put("GOOD MORNING", "Buenos días");
        REGLAS.put("GOOD AFTERNOON", "Buenas tardes");
        REGLAS.put("GOOD NIGHT1", "Buenas noches");
        REGLAS.put("HOW1 YOU", "¿Cómo estás?");
        REGLAS.put("ME NEED HELP", "Necesito ayuda");
        REGLAS.put("NEED HELP", "Necesito ayuda");
        REGLAS.put("YOU NEED HELP", "¿Necesitas ayuda?");
        REGLAS.put("HELP PLEASE", "Ayuda, por favor");
        REGLAS.put("HELP ME", "Ayúdame");
        REGLAS.put("ME STUDENT", "Soy estudiante");
        REGLAS.put("ME STUDENT UNIVERSITY", "Soy estudiante de la universidad");
        REGLAS.put("ME STUDENT ENGINEER", "Soy estudiante de ingeniería");
        REGLAS.put("ME ENGINEER", "Soy ingeniero o ingeniera");
        REGLAS.put("YOU STUDENT", "¿Eres estudiante?");
        REGLAS.put("YOU ENGINEER", "¿Eres ingeniero o ingeniera?");
        REGLAS.put("YOU UNDERSTAND", "¿Entiendes?");
        REGLAS.put("ME UNDERSTAND", "Entiendo");
        REGLAS.put("NO UNDERSTAND", "No entiendo");
        REGLAS.put("UNDERSTAND NO", "No entiendo");
        REGLAS.put("ME NO UNDERSTAND", "No entiendo");
        REGLAS.put("ME UNDERSTAND NO", "No entiendo");
        REGLAS.put("YES PLEASE", "Sí, por favor");
        REGLAS.put("NO THANKYOU", "No, gracias");
        REGLAS.put("YES THANKYOU", "Sí, gracias");
        REGLAS.put("ME GOOD", "Estoy bien");
        REGLAS.put("ME GOOD THANKYOU", "Estoy bien, gracias");
        REGLAS.put("GOOD THANKYOU", "Bien, gracias");
    }

    private final List<String> palabras = new ArrayList<>(), textos = new ArrayList<>();
    private long ultima = Long.MIN_VALUE / 2;

    public void reiniciar() {
        palabras.clear();
        textos.clear();
    }

    public Resultado agregar(String palabra, String texto, long t) {
        boolean nueva = t - ultima > PAUSA_FRASE_MS || palabras.size() >= 6;
        if (nueva) reiniciar();
        ultima = t;
        // GOOD y THANKYOU son casi la misma seña; delante de mañana, tarde o noche solo tiene sentido "bien"
        boolean momento = palabra.equals("MORNING") || palabra.equals("AFTERNOON") || palabra.equals("NIGHT1");
        int n = palabras.size();
        if (momento && n > 0 && palabras.get(n - 1).equals("THANKYOU")) palabras.set(n - 1, "GOOD");
        palabras.add(palabra);
        textos.add(texto);
        Resultado r = new Resultado();
        r.continua = !nueva;
        r.frase = componer();
        // se habla la regla más larga que termina en esta palabra; si no hay, solo la palabra
        r.hablar = texto;
        for (int desde = 0; desde < palabras.size() - 1; desde++) {
            String regla = REGLAS.get(unir(desde, palabras.size()));
            if (regla != null) { r.hablar = regla; break; }
        }
        return r;
    }

    private String unir(int desde, int hasta) {
        return String.join(" ", palabras.subList(desde, hasta));
    }

    /** Recorre la frase usando siempre la regla más larga posible. */
    private String componer() {
        List<String> partes = new ArrayList<>();
        for (int i = 0; i < palabras.size(); ) {
            int usado = 1;
            String parte = textos.get(i);
            for (int hasta = palabras.size(); hasta > i + 1; hasta--) {
                String regla = REGLAS.get(unir(i, hasta));
                if (regla != null) { parte = regla; usado = hasta - i; break; }
            }
            partes.add(parte);
            i += usado;
        }
        StringBuilder s = new StringBuilder();
        for (String p : partes) {
            if (s.length() == 0) { s.append(p); continue; }
            char fin = s.charAt(s.length() - 1);
            s.append(fin == '?' || fin == '.' ? " " : ", ").append(fin == '?' || p.startsWith("¿") ? p : minuscula(p));
        }
        return s.toString();
    }

    private static String minuscula(String p) {
        return p.substring(0, 1).toLowerCase() + p.substring(1);
    }
}
