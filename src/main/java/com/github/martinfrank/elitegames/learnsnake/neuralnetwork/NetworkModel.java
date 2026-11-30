package com.github.martinfrank.elitegames.learnsnake.neuralnetwork;

import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.Deque;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;

/**
 * Ein neuronales Netz als <b>Graph</b> aus {@link Neuron}en (Knoten) und {@link Connection}s (Kanten).
 *
 * <h2>Warum ein Graph?</h2>
 * Das Netz ist so modelliert, wie man es auf Papier zeichnet. Jedes Neuron hat einen Namen, jede Verbindung
 * ihr Gewicht. Man kann fragen "Wie stark ist die Verbindung x1 → h1?" statt {@code weights[0][0][0]}.
 * Die Form ist frei: Verbindungen dürfen Schichten überspringen oder fehlen.
 * <p>
 * <b>Lesbarkeit vor Performance:</b> Forward Pass und Backpropagation laufen direkt über diese Objekte.
 * Das ist langsamer als Rechnen mit Gewichtsmatrizen, reicht für ein paar hundert Gewichte aber locker.
 * Erst wenn eine Messung zeigt, dass es zu langsam ist, kommt eine schnellere Rechenform dazu
 * (siehe Lernnotiz 02, "Designüberlegungen").
 *
 * <h2>Was steht fest, was ändert sich?</h2>
 * Die <b>Struktur</b> (welche Neuronen, welche Verbindungen) steht nach {@link Builder#build()} fest.
 * <b>Gewichte und Biases</b> ändert das Training. Mit {@link #copy()} hält man einen Stand fest,
 * z.B. um vorher und nachher zu vergleichen.
 *
 * <h2>Rechenreihenfolge</h2>
 * Ein Neuron kann erst rechnen, wenn alle Neuronen fertig sind, die in es hineinführen.
 * {@link Builder#build()} sortiert die Neuronen deshalb einmal <b>topologisch</b>: jedes Neuron kommt nach
 * all seinen Vorgängern. Der Forward Pass geht diese Liste vorwärts durch, Backpropagation rückwärts.
 */
public final class NetworkModel {

    /** Alle Neuronen in Rechenreihenfolge (topologisch sortiert). */
    private final List<Neuron> neurons;
    /** Eingänge und Ausgänge in der Reihenfolge, in der sie definiert wurden: so sind input[] und output[] sortiert. */
    private final List<Neuron> inputs;
    private final List<Neuron> outputs;
    /** Alle Verbindungen in der Reihenfolge, in der sie definiert wurden. */
    private final List<Connection> connections;
    private final Map<String, Neuron> neuronsByName;
    private final Map<Neuron, List<Connection>> incoming;
    private final Map<Neuron, List<Connection>> outgoing;

    private NetworkModel(List<Neuron> neurons, List<Neuron> inputs, List<Neuron> outputs,
                         List<Connection> connections) {
        this.neurons = List.copyOf(neurons);
        this.inputs = List.copyOf(inputs);
        this.outputs = List.copyOf(outputs);
        this.connections = List.copyOf(connections);
        this.neuronsByName = new HashMap<>();
        this.incoming = new HashMap<>();
        this.outgoing = new HashMap<>();
        for (Neuron neuron : neurons) {
            neuronsByName.put(neuron.name(), neuron);
            incoming.put(neuron, new ArrayList<>());
            outgoing.put(neuron, new ArrayList<>());
        }
        for (Connection connection : connections) {
            outgoing.get(connection.from()).add(connection);
            incoming.get(connection.to()).add(connection);
        }
    }

    // ------------------------------------------------------------------------------------------------
    // Erstellen
    // ------------------------------------------------------------------------------------------------

    /** Builder für ein Netz, bei dem jedes Gewicht von Hand angegeben wird. */
    public static Builder builder() {
        return new Builder(null);
    }

    /** Builder, bei dem {@link Builder#connect(String, String)} zufällige Startgewichte zwischen -1 und 1 wählt. */
    public static Builder builder(Random random) {
        return new Builder(random);
    }

    /**
     * Ein Netz aus vollständig verbundenen Schichten, z.B. {@code layered(random, 2, 3, 1)}:
     * 2 Eingänge, 3 versteckte Neuronen, 1 Ausgang. Jedes Neuron einer Schicht ist mit jedem der nächsten verbunden.
     * <p>
     * Namen: Eingänge {@code x1, x2, …}; versteckte Neuronen {@code h1, h2, …} (bei mehreren versteckten Schichten
     * {@code h1_1, h1_2, …, h2_1, …}); Ausgänge {@code out} bzw. {@code out1, out2, …}.
     * <p>
     * Startgewichte zufällig zwischen -1 und 1, Biases 0. Der Zufall ist wichtig: Starten zwei versteckte
     * Neuronen mit denselben Gewichten, rechnen sie dasselbe, bekommen denselben Gradienten und bleiben für immer
     * gleich ("Symmetrie brechen"). Gleicher Seed ergibt dasselbe Startnetz.
     */
    public static NetworkModel layered(Random random, int... layerSizes) {
        if (layerSizes.length < 2) {
            throw new IllegalArgumentException("Mindestens eine Eingabe- und eine Ausgabeschicht nötig");
        }
        int inputCount = layerSizes[0];
        int outputCount = layerSizes[layerSizes.length - 1];
        List<String> inputNames = new ArrayList<>();
        for (int i = 1; i <= inputCount; i++) {
            inputNames.add("x" + i);
        }
        List<String> outputNames = new ArrayList<>();
        for (int k = 1; k <= outputCount; k++) {
            outputNames.add(outputCount == 1 ? "out" : "out" + k);
        }
        int[] hiddenLayerSizes = Arrays.copyOfRange(layerSizes, 1, layerSizes.length - 1);
        return layered(random, inputNames, outputNames, hiddenLayerSizes);
    }

    /**
     * Wie {@link #layered(Random, int...)}, aber mit eigenen Namen für Ein- und Ausgänge, z.B. bei Snake
     * {@code danger_straight, …, food_left} und {@code straight, left, right}. Dann liest sich jede Verbindung
     * von selbst: "food_left → h3".
     *
     * @param hiddenLayerSizes Anzahl Neuronen pro versteckter Schicht, z.B. {@code 16} oder {@code 8, 8}
     */
    public static NetworkModel layered(Random random, List<String> inputNames, List<String> outputNames,
                                       int... hiddenLayerSizes) {
        if (inputNames.isEmpty() || outputNames.isEmpty()) {
            throw new IllegalArgumentException("Mindestens ein Eingang und ein Ausgang nötig");
        }
        Builder builder = builder(random);
        List<List<String>> layers = new ArrayList<>();

        inputNames.forEach(builder::input);
        layers.add(inputNames);
        for (int layer = 1; layer <= hiddenLayerSizes.length; layer++) {
            int size = hiddenLayerSizes[layer - 1];
            if (size < 1) {
                throw new IllegalArgumentException("Jede Schicht braucht mindestens ein Neuron");
            }
            List<String> names = new ArrayList<>();
            for (int j = 1; j <= size; j++) {
                String name = hiddenLayerSizes.length == 1 ? "h" + j : "h" + layer + "_" + j;
                builder.hidden(name);
                names.add(name);
            }
            layers.add(names);
        }
        outputNames.forEach(builder::output);
        layers.add(outputNames);

        for (int layer = 1; layer < layers.size(); layer++) {
            for (String to : layers.get(layer)) {
                for (String from : layers.get(layer - 1)) {
                    builder.connect(from, to);
                }
            }
        }
        return builder.build();
    }

    /** Eine unabhängige Kopie mit denselben Neuronen, Verbindungen, Gewichten und Biases. */
    public NetworkModel copy() {
        Builder builder = builder();
        for (Neuron neuron : inputs) {
            builder.input(neuron.name());
        }
        for (Neuron neuron : neurons) {
            if (neuron.role() == Neuron.Role.HIDDEN) {
                builder.hidden(neuron.name(), neuron.bias());
            }
        }
        for (Neuron neuron : outputs) {
            builder.output(neuron.name(), neuron.bias());
        }
        for (Connection connection : connections) {
            builder.connect(connection.from().name(), connection.to().name(), connection.weight());
        }
        return builder.build();
    }

    // ------------------------------------------------------------------------------------------------
    // Struktur abfragen
    // ------------------------------------------------------------------------------------------------

    /** Alle Neuronen in Rechenreihenfolge: jedes Neuron kommt nach allen, die in es hineinführen. */
    public List<Neuron> neurons() {
        return neurons;
    }

    public List<Neuron> inputs() {
        return inputs;
    }

    public List<Neuron> outputs() {
        return outputs;
    }

    public List<Connection> connections() {
        return connections;
    }

    public Neuron neuron(String name) {
        Neuron neuron = neuronsByName.get(name);
        if (neuron == null) {
            throw new IllegalArgumentException("Kein Neuron mit Namen " + name);
        }
        return neuron;
    }

    /** Die Verbindung von {@code from} nach {@code to}. */
    public Connection connection(String from, String to) {
        for (Connection connection : outgoing(neuron(from))) {
            if (connection.to().name().equals(to)) {
                return connection;
            }
        }
        throw new IllegalArgumentException("Keine Verbindung " + from + " → " + to);
    }

    /** Die Verbindungen, die in dieses Neuron hineinführen: daraus berechnet es seine Summe. */
    public List<Connection> incoming(Neuron neuron) {
        return Collections.unmodifiableList(incoming.get(neuron));
    }

    /** Die Verbindungen, die aus diesem Neuron herausführen: dorthin geht seine Ausgabe. */
    public List<Connection> outgoing(Neuron neuron) {
        return Collections.unmodifiableList(outgoing.get(neuron));
    }

    // ------------------------------------------------------------------------------------------------
    // Forward Pass
    // ------------------------------------------------------------------------------------------------

    public static double sigmoid(double z) {
        return 1.0 / (1.0 + Math.exp(-z));
    }

    /**
     * Forward Pass: die Ausgabe <b>jedes</b> Neurons für diese Eingabe.
     * <p>
     * Die Neuronen werden in Rechenreihenfolge durchgegangen:
     * <ul>
     *     <li>Ein Eingangs-Neuron gibt einfach seinen Eingabewert weiter.</li>
     *     <li>Jedes andere Neuron rechnet {@code z = bias + Σ gewicht · ausgabe(von)} über alle eingehenden
     *         Verbindungen und dann {@code sigmoid(z)}. Die Ausgaben der Vorgänger sind schon fertig.</li>
     * </ul>
     *
     * @return Ausgabe pro Neuron, in Rechenreihenfolge
     */
    public Map<Neuron, Double> activations(double[] input) {
        if (input.length != inputs.size()) {
            throw new IllegalArgumentException(
                    "Erwartet " + inputs.size() + " Eingänge, bekommen " + input.length);
        }
        Map<Neuron, Double> outputOf = new LinkedHashMap<>();
        for (int i = 0; i < inputs.size(); i++) {
            outputOf.put(inputs.get(i), input[i]);
        }
        for (Neuron neuron : neurons) {
            if (neuron.role() == Neuron.Role.INPUT) {
                continue;
            }
            double z = neuron.bias();
            for (Connection connection : incoming(neuron)) {
                z += connection.weight() * outputOf.get(connection.from());
            }
            outputOf.put(neuron, sigmoid(z));
        }
        return outputOf;
    }

    /** Forward Pass: nur die Ausgaben der Ausgabe-Neuronen, jede zwischen 0 und 1. */
    public double[] output(double[] input) {
        Map<Neuron, Double> outputOf = activations(input);
        double[] result = new double[outputs.size()];
        for (int k = 0; k < outputs.size(); k++) {
            result[k] = outputOf.get(outputs.get(k));
        }
        return result;
    }

    /** Der Fehler für ein Beispiel: Σ (output_k − target_k)² über alle Ausgänge. 0 = perfekt. */
    public double loss(TrainingExample example) {
        checkTargets(example.targets());
        double[] output = output(example.input());
        double sum = 0;
        for (int k = 0; k < output.length; k++) {
            double error = output[k] - example.targets()[k];
            sum += error * error;
        }
        return sum;
    }

    /** Mittlerer Loss über alle Beispiele. */
    public double loss(List<TrainingExample> examples) {
        double sum = 0;
        for (TrainingExample example : examples) {
            sum += loss(example);
        }
        return sum / examples.size();
    }

    /** Anteil der Beispiele, bei denen <b>jede</b> gerundete Ausgabe (≥ 0.5 → 1) stimmt. */
    public double accuracy(List<TrainingExample> examples) {
        int correct = 0;
        for (TrainingExample example : examples) {
            double[] output = output(example.input());
            boolean allRight = true;
            for (int k = 0; k < output.length; k++) {
                double predicted = output[k] >= 0.5 ? 1.0 : 0.0;
                if (predicted != example.targets()[k]) {
                    allRight = false;
                }
            }
            if (allRight) {
                correct++;
            }
        }
        return (double) correct / examples.size();
    }

    // ------------------------------------------------------------------------------------------------
    // Backpropagation
    // ------------------------------------------------------------------------------------------------

    /**
     * <b>Backpropagation</b> auf dem Graphen: die Ableitung des Loss nach jedem Gewicht und jedem Bias.
     * <p>
     * Der Loss hängt nicht direkt von einem Gewicht ab, sondern über eine Kette von Zwischenschritten:
     * <pre>
     *   gewicht  ──►  z = Σ gewicht·x + bias  ──►  output = sigmoid(z)  ──►  …  ──►  loss
     * </pre>
     * Die <b>Kettenregel</b> sagt: Die Gesamtableitung ist das Produkt der Ableitungen der einzelnen Glieder.
     * Backpropagation wendet sie Neuron für Neuron rückwärts an.
     * <p>
     * Die Neuronen werden <b>rückwärts</b> in Rechenreihenfolge durchgegangen. Für jedes Neuron braucht man
     * {@code dLoss/dOutput}, also wie stark sich der Loss ändert, wenn sich seine Ausgabe ändert:
     * <ul>
     *     <li><b>Ausgabe-Neuron k:</b> direkt aus dem Loss, {@code 2·(output_k − target_k)}.</li>
     *     <li><b>Verstecktes Neuron:</b> Seine Ausgabe wirkt über jede ausgehende Verbindung auf ein späteres
     *         Neuron. Es sammelt von dort die Schuld ein: {@code Σ δ(nach) · gewicht}. Die δ der späteren
     *         Neuronen sind schon fertig, weil rückwärts gerechnet wird.</li>
     * </ul>
     * Daraus:
     * <pre>
     *   δ             = dLoss/dOutput · output·(1 − output)       (Fehlersignal des Neurons, dLoss/dz)
     *   dLoss/dBias   = δ
     *   dLoss/dGewicht(von → nach) = δ(nach) · output(von)
     * </pre>
     * Wer mit großem Gewicht an einem späteren Neuron hängt, bekommt viel von dessen Schuld ab.
     * Das Netz muss nicht wissen, wie viele Schichten es gibt. Die Reihenfolge reicht.
     */
    public Gradient gradient(TrainingExample example) {
        checkTargets(example.targets());
        Map<Neuron, Double> outputOf = activations(example.input());

        Map<Neuron, Double> delta = new HashMap<>();
        for (Neuron neuron : neurons.reversed()) {
            if (neuron.role() == Neuron.Role.INPUT) {
                continue;
            }
            double dLossDOutput;
            if (neuron.role() == Neuron.Role.OUTPUT) {
                double target = example.targets()[outputs.indexOf(neuron)];
                dLossDOutput = 2.0 * (outputOf.get(neuron) - target);
            } else {
                dLossDOutput = 0.0;
                for (Connection connection : outgoing(neuron)) {
                    dLossDOutput += delta.get(connection.to()) * connection.weight();
                }
            }
            double output = outputOf.get(neuron);
            double dOutputDz = output * (1.0 - output);   // Ableitung der Sigmoid-Funktion
            delta.put(neuron, dLossDOutput * dOutputDz);
        }

        Map<Connection, Double> weightGradients = new LinkedHashMap<>();
        for (Connection connection : connections) {
            weightGradients.put(connection, delta.get(connection.to()) * outputOf.get(connection.from()));
        }
        Map<Neuron, Double> biasGradients = new LinkedHashMap<>();
        for (Neuron neuron : neurons) {
            if (neuron.role() != Neuron.Role.INPUT) {
                biasGradients.put(neuron, delta.get(neuron));
            }
        }
        return new Gradient(weightGradients, biasGradients);
    }

    /** Ein Schritt Gradientenabstieg: jedes Gewicht und jeder Bias ein Stück gegen seinen Gradienten. */
    public void apply(Gradient gradient, double learningRate) {
        for (Map.Entry<Connection, Double> entry : gradient.weights().entrySet()) {
            Connection connection = entry.getKey();
            connection.setWeight(connection.weight() - learningRate * entry.getValue());
        }
        for (Map.Entry<Neuron, Double> entry : gradient.biases().entrySet()) {
            Neuron neuron = entry.getKey();
            neuron.setBias(neuron.bias() - learningRate * entry.getValue());
        }
    }

    /** Lernt aus einem einzelnen Beispiel: erst den ganzen Gradienten berechnen, dann anwenden. */
    public void train(TrainingExample example, double learningRate) {
        apply(gradient(example), learningRate);
    }

    /**
     * Eine Epoche: jedes Beispiel einmal ansehen und daraus lernen.
     *
     * @return der mittlere Loss nach der Epoche
     */
    public double trainEpoch(List<TrainingExample> examples, double learningRate) {
        for (TrainingExample example : examples) {
            train(example, learningRate);
        }
        return loss(examples);
    }

    /**
     * Eine Epoche in <b>zufälliger Reihenfolge</b>.
     * <p>
     * Bei wenigen Beispielen wie XOR ist die Reihenfolge egal. Kommen die Beispiele aber aus echten Spielen,
     * folgen lange Strecken ähnlicher Situationen aufeinander (z.B. viele Schritte geradeaus). Das Netz würde
     * dann immer in Richtung "das, was gerade dran war" geschoben und das Frühere wieder vergessen.
     * Gemischt zieht jeder Schritt in eine andere Richtung, und im Mittel lernt das Netz alles gleichzeitig.
     *
     * @return der mittlere Loss nach der Epoche
     */
    public double trainEpoch(List<TrainingExample> examples, double learningRate, Random random) {
        List<TrainingExample> shuffled = new ArrayList<>(examples);
        Collections.shuffle(shuffled, random);
        return trainEpoch(shuffled, learningRate);
    }

    private void checkTargets(double[] targets) {
        if (targets.length != outputs.size()) {
            throw new IllegalArgumentException(
                    "Erwartet " + outputs.size() + " Targets, bekommen " + targets.length);
        }
    }

    /**
     * Die Ableitungen des Loss nach jedem Gewicht und jedem Bias.
     *
     * @param weights pro Verbindung: dLoss/dGewicht
     * @param biases  pro (nicht-Eingangs-)Neuron: dLoss/dBias, gleichzeitig sein Fehlersignal δ
     */
    public record Gradient(Map<Connection, Double> weights, Map<Neuron, Double> biases) {
    }

    // ------------------------------------------------------------------------------------------------
    // Builder
    // ------------------------------------------------------------------------------------------------

    /**
     * Baut ein Netz Neuron für Neuron und Verbindung für Verbindung auf:
     * <pre>
     *   NetworkModel.builder()
     *           .input("x1").input("x2")
     *           .hidden("h1", -10).hidden("h2", -30)
     *           .output("out", -10)
     *           .connect("x1", "h1", 20).connect("x2", "h1", 20)
     *           ...
     *           .build();
     * </pre>
     * {@link #build()} prüft, ob das Ergebnis ein gültiges Netz ist.
     */
    public static final class Builder {

        private final Random random;
        private final Map<String, Neuron> neurons = new LinkedHashMap<>();
        private final List<Connection> connections = new ArrayList<>();

        private Builder(Random random) {
            this.random = random;
        }

        public Builder input(String name) {
            return add(new Neuron(name, Neuron.Role.INPUT, 0.0));
        }

        /** Verstecktes Neuron mit Bias 0. */
        public Builder hidden(String name) {
            return hidden(name, 0.0);
        }

        public Builder hidden(String name, double bias) {
            return add(new Neuron(name, Neuron.Role.HIDDEN, bias));
        }

        /** Ausgabe-Neuron mit Bias 0. */
        public Builder output(String name) {
            return output(name, 0.0);
        }

        public Builder output(String name, double bias) {
            return add(new Neuron(name, Neuron.Role.OUTPUT, bias));
        }

        /** Verbindung mit zufälligem Startgewicht zwischen -1 und 1, braucht {@link #builder(Random)}. */
        public Builder connect(String from, String to) {
            if (random == null) {
                throw new IllegalStateException("Zufällige Gewichte brauchen NetworkModel.builder(random)");
            }
            return connect(from, to, random.nextDouble(-1.0, 1.0));
        }

        public Builder connect(String from, String to, double weight) {
            Neuron fromNeuron = existing(from);
            Neuron toNeuron = existing(to);
            if (toNeuron.role() == Neuron.Role.INPUT) {
                throw new IllegalArgumentException("Keine Verbindung in einen Eingang: " + from + " → " + to);
            }
            if (fromNeuron.role() == Neuron.Role.OUTPUT) {
                throw new IllegalArgumentException("Keine Verbindung aus einem Ausgang: " + from + " → " + to);
            }
            for (Connection connection : connections) {
                if (connection.from() == fromNeuron && connection.to() == toNeuron) {
                    throw new IllegalArgumentException("Verbindung gibt es schon: " + from + " → " + to);
                }
            }
            connections.add(new Connection(fromNeuron, toNeuron, weight));
            return this;
        }

        /**
         * Prüft das Netz und sortiert die Neuronen in Rechenreihenfolge.
         *
         * @throws IllegalStateException wenn es keinen Eingang oder Ausgang gibt oder die Verbindungen einen
         *                               Kreis bilden (dann gäbe es keine Reihenfolge, in der man rechnen kann)
         */
        public NetworkModel build() {
            List<Neuron> inputs = withRole(Neuron.Role.INPUT);
            List<Neuron> outputs = withRole(Neuron.Role.OUTPUT);
            if (inputs.isEmpty()) {
                throw new IllegalStateException("Mindestens ein Eingang nötig");
            }
            if (outputs.isEmpty()) {
                throw new IllegalStateException("Mindestens ein Ausgang nötig");
            }
            return new NetworkModel(sortTopologically(), inputs, outputs, connections);
        }

        /**
         * Topologische Sortierung (Kahn-Algorithmus): Ein Neuron ist "bereit", wenn alle seine Vorgänger
         * schon in der Liste stehen. Bereite Neuronen kommen in der Reihenfolge dran, in der sie definiert wurden.
         * Bleiben am Ende Neuronen übrig, warten sie im Kreis aufeinander.
         */
        private List<Neuron> sortTopologically() {
            Map<Neuron, Integer> missingPredecessors = new HashMap<>();
            for (Neuron neuron : neurons.values()) {
                missingPredecessors.put(neuron, 0);
            }
            for (Connection connection : connections) {
                missingPredecessors.merge(connection.to(), 1, Integer::sum);
            }
            Deque<Neuron> ready = new ArrayDeque<>();
            for (Neuron neuron : neurons.values()) {
                if (missingPredecessors.get(neuron) == 0) {
                    ready.add(neuron);
                }
            }
            List<Neuron> sorted = new ArrayList<>();
            while (!ready.isEmpty()) {
                Neuron neuron = ready.poll();
                sorted.add(neuron);
                for (Connection connection : connections) {
                    if (connection.from() == neuron) {
                        int missing = missingPredecessors.merge(connection.to(), -1, Integer::sum);
                        if (missing == 0) {
                            ready.add(connection.to());
                        }
                    }
                }
            }
            if (sorted.size() != neurons.size()) {
                List<String> inCycle = neurons.values().stream()
                        .filter(neuron -> !sorted.contains(neuron))
                        .map(Neuron::name)
                        .toList();
                throw new IllegalStateException("Die Verbindungen bilden einen Kreis zwischen " + inCycle);
            }
            return sorted;
        }

        private Builder add(Neuron neuron) {
            String name = neuron.name();
            if (name == null || name.isBlank() || name.chars().anyMatch(Character::isWhitespace)) {
                throw new IllegalArgumentException("Ungültiger Name (leer oder mit Leerzeichen): '" + name + "'");
            }
            if (neurons.containsKey(name)) {
                throw new IllegalArgumentException("Neuron gibt es schon: " + name);
            }
            neurons.put(name, neuron);
            return this;
        }

        private Neuron existing(String name) {
            Neuron neuron = neurons.get(name);
            if (neuron == null) {
                throw new IllegalArgumentException("Unbekanntes Neuron: " + name);
            }
            return neuron;
        }

        private List<Neuron> withRole(Neuron.Role role) {
            return neurons.values().stream().filter(neuron -> neuron.role() == role).toList();
        }
    }
}
