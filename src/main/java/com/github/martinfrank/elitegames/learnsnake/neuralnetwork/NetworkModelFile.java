package com.github.martinfrank.elitegames.learnsnake.neuralnetwork;

import com.fasterxml.jackson.annotation.JsonInclude;
import tools.jackson.core.JacksonException;
import tools.jackson.databind.DeserializationFeature;
import tools.jackson.databind.MapperFeature;
import tools.jackson.databind.SerializationFeature;
import tools.jackson.databind.json.JsonMapper;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

/**
 * Speichert ein {@link NetworkModel} als JSON und lädt es wieder, z.B. um ein trainiertes Netz zu behalten.
 *
 * <h2>Format</h2>
 * <pre>
 * {
 *   "format" : 1,
 *   "neurons" : [
 *     { "name" : "x1", "role" : "INPUT" },
 *     { "name" : "h1", "role" : "HIDDEN", "bias" : -10.0 },
 *     { "name" : "out", "role" : "OUTPUT", "bias" : -10.0 }
 *   ],
 *   "connections" : [
 *     { "from" : "x1", "to" : "h1", "weight" : 20.0 },
 *     { "from" : "h1", "to" : "out", "weight" : 20.0 }
 *   ]
 * }
 * </pre>
 * Das JSON bildet das Modell eins zu eins ab: eine Liste von Neuronen (mit Bias) und eine Liste von
 * Verbindungen (mit Gewicht), die sich über Namen auf die Neuronen beziehen.
 * <p>
 * Warum nicht {@link NetworkModel} direkt serialisieren? Im Modell zeigt eine {@link Connection} auf
 * {@link Neuron}-Objekte, und es enthält abgeleitete Dinge wie die Rechenreihenfolge. Im JSON sollen nur Namen
 * und Zahlen stehen. Deshalb gibt es hier die schlanken Records {@link Json}, {@link NeuronJson} und
 * {@link ConnectionJson}, die genau das JSON beschreiben.
 *
 * <h2>Was dabei wichtig ist</h2>
 * <ul>
 *     <li>Gespeichert wird <b>Struktur und Parameter</b>, alles über Namen. Nur die Zahlen allein wären
 *         wertlos, weil man nicht wüsste, welche Zahl zu welcher Verbindung gehört.</li>
 *     <li>Die <b>Formatversion</b> steht im Feld {@code format}. So erkennt man ein File aus einer späteren
 *         Version, statt Unsinn zu laden.</li>
 *     <li>Zahlen werden verlustfrei geschrieben und gelesen: Ein geladenes Netz rechnet bit-genau gleich wie
 *         das gespeicherte.</li>
 *     <li>Beim Laden läuft alles durch den {@link NetworkModel.Builder}, also durch dieselben Prüfungen wie beim
 *         Bauen von Hand. Ein kaputtes File fällt sofort auf.</li>
 * </ul>
 * Gespeichert wird nur das Netz, kein Trainingszustand (Lernrate, Epoche, Zufall). Zum Benutzen reicht das.
 */
public final class NetworkModelFile {

    public static final int FORMAT_VERSION = 1;

    private static final JsonMapper MAPPER = JsonMapper.builder()
            .enable(SerializationFeature.INDENT_OUTPUT)                  // lesbar, eine Angabe pro Zeile
            .disable(MapperFeature.SORT_PROPERTIES_ALPHABETICALLY)       // Felder in der Reihenfolge der Records
            .enable(DeserializationFeature.FAIL_ON_UNKNOWN_PROPERTIES)   // Tippfehler im File nicht ignorieren
            .build();

    /** Das ganze File. */
    public record Json(Integer format, List<NeuronJson> neurons, List<ConnectionJson> connections) {
    }

    /** Ein Neuron. Eingänge haben keinen Bias, deshalb fehlt das Feld bei ihnen. */
    @JsonInclude(JsonInclude.Include.NON_NULL)
    public record NeuronJson(String name, Neuron.Role role, Double bias) {
    }

    /** Eine Verbindung, über die Namen der beiden Neuronen. */
    public record ConnectionJson(String from, String to, Double weight) {
    }

    public static void save(NetworkModel model, Path file) throws IOException {
        Files.writeString(file, write(model), StandardCharsets.UTF_8);
    }

    public static NetworkModel load(Path file) throws IOException {
        return read(Files.readString(file, StandardCharsets.UTF_8));
    }

    /** Das Netz als JSON-Text. */
    public static String write(NetworkModel model) {
        return MAPPER.writeValueAsString(toJson(model));
    }

    /** Liest ein Netz aus JSON-Text. */
    public static NetworkModel read(String text) {
        Json json;
        try {
            json = MAPPER.readValue(text, Json.class);
        } catch (JacksonException e) {
            throw new IllegalArgumentException("Kein gültiges Netz-JSON: " + e.getOriginalMessage(), e);
        }
        return fromJson(json);
    }

    /**
     * Modell → JSON. Reihenfolge der Neuronen: Eingänge und Ausgänge so, wie sie definiert wurden (das ist die
     * Reihenfolge von input[] und output[]), versteckte Neuronen in Rechenreihenfolge.
     */
    static Json toJson(NetworkModel model) {
        List<NeuronJson> neurons = new ArrayList<>();
        for (Neuron neuron : model.inputs()) {
            neurons.add(new NeuronJson(neuron.name(), Neuron.Role.INPUT, null));
        }
        for (Neuron neuron : model.neurons()) {
            if (neuron.role() == Neuron.Role.HIDDEN) {
                neurons.add(new NeuronJson(neuron.name(), Neuron.Role.HIDDEN, neuron.bias()));
            }
        }
        for (Neuron neuron : model.outputs()) {
            neurons.add(new NeuronJson(neuron.name(), Neuron.Role.OUTPUT, neuron.bias()));
        }
        List<ConnectionJson> connections = new ArrayList<>();
        for (Connection connection : model.connections()) {
            connections.add(new ConnectionJson(
                    connection.from().name(), connection.to().name(), connection.weight()));
        }
        return new Json(FORMAT_VERSION, neurons, connections);
    }

    /** JSON → Modell, über den Builder mit all seinen Prüfungen. */
    static NetworkModel fromJson(Json json) {
        if (json == null || json.format() == null) {
            throw new IllegalArgumentException("Feld 'format' fehlt");
        }
        if (json.format() != FORMAT_VERSION) {
            throw new IllegalArgumentException(
                    "Formatversion " + json.format() + " wird nicht unterstützt, erwartet " + FORMAT_VERSION);
        }
        NetworkModel.Builder builder = NetworkModel.builder();
        for (NeuronJson neuron : required(json.neurons(), "neurons")) {
            Neuron.Role role = required(neuron.role(), "role bei Neuron " + neuron.name());
            switch (role) {
                case INPUT -> {
                    if (neuron.bias() != null) {
                        throw new IllegalArgumentException("Eingang " + neuron.name() + " hat keinen Bias");
                    }
                    builder.input(neuron.name());
                }
                case HIDDEN -> builder.hidden(neuron.name(), required(neuron.bias(), "bias bei " + neuron.name()));
                case OUTPUT -> builder.output(neuron.name(), required(neuron.bias(), "bias bei " + neuron.name()));
            }
        }
        for (ConnectionJson connection : required(json.connections(), "connections")) {
            builder.connect(
                    required(connection.from(), "from bei einer Verbindung"),
                    required(connection.to(), "to bei Verbindung von " + connection.from()),
                    required(connection.weight(), "weight bei " + connection.from() + " → " + connection.to()));
        }
        return builder.build();
    }

    private static <T> T required(T value, String what) {
        if (value == null) {
            throw new IllegalArgumentException("Feld fehlt: " + what);
        }
        return value;
    }

    private NetworkModelFile() {
    }
}
