package com.github.martinfrank.elitegames.learnsnake.neuralnetwork;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.List;
import java.util.Locale;
import java.util.Random;

/**
 * Zeigt das Netz als Graph aus {@link Neuron}en und {@link Connection}s.
 * <ol>
 *     <li>Ein von Hand gebautes XOR-Netz, Neuron für Neuron, Verbindung für Verbindung, mit sprechenden Namen.</li>
 *     <li>Ein Netz 2 → 2 → 1 lernt XOR. Die gelernten Gewichte werden per Name ausgegeben, vorher und nachher.</li>
 *     <li>Was nur der Graph kann: Verbindungen, die die versteckte Schicht überspringen.
 *         Dann reicht für XOR ein einziges verstecktes Neuron.</li>
 *     <li>Das trainierte Netz speichern, wieder laden und prüfen, dass es genau dasselbe ausgibt.</li>
 * </ol>
 */
public final class NetworkModelDemo {

    private static final List<TrainingExample> XOR = LogicGates.XOR;
    private static final long SEED = 42L;
    private static final double LEARNING_RATE = 1.0;
    private static final int EPOCHS = 10_000;
    private static final Path SAVE_FILE = Path.of("target", "xor.json");

    static void main() throws IOException {
        handBuilt();
        NetworkModel trained = learned();
        skipConnections();
        saveAndLoad(trained);
    }

    private static void handBuilt() {
        System.out.println("=== 1. Von Hand gebaut ===");
        NetworkModel model = NetworkModel.builder()
                .input("x1").input("x2")
                .hidden("or", -10).hidden("and", -30)
                .output("xor", -10)
                .connect("x1", "or", 20).connect("x2", "or", 20)
                .connect("x1", "and", 20).connect("x2", "and", 20)
                .connect("or", "xor", 20).connect("and", "xor", -20)
                .build();
        printStructure(model);
        printResult(model);
        System.out.println();
    }

    private static NetworkModel learned() {
        System.out.println("=== 2. Selbst gelernt: 2 → 2 → 1, Seed " + SEED + " ===");
        NetworkModel model = NetworkModel.layered(new Random(SEED), 2, 2, 1);
        NetworkModel before = model.copy();
        for (int epoch = 0; epoch < EPOCHS; epoch++) {
            model.trainEpoch(XOR, LEARNING_RATE);
        }
        System.out.println("Gewichte vorher → nachher:");
        for (Connection connection : model.connections()) {
            Connection old = before.connection(connection.from().name(), connection.to().name());
            System.out.printf(Locale.ROOT, "  %-10s %7.2f → %7.2f%n",
                    connection.from() + " → " + connection.to(), old.weight(), connection.weight());
        }
        System.out.println("Biases vorher → nachher:");
        for (Neuron neuron : model.neurons()) {
            if (neuron.role() != Neuron.Role.INPUT) {
                System.out.printf(Locale.ROOT, "  %-10s %7.2f → %7.2f%n",
                        neuron, before.neuron(neuron.name()).bias(), neuron.bias());
            }
        }
        printResult(model);
        System.out.println();
        return model;
    }

    private static void skipConnections() {
        System.out.println("=== 3. Verbindungen, die die versteckte Schicht überspringen ===");
        NetworkModel model = NetworkModel.builder(new Random(3))
                .input("x1").input("x2").hidden("h").output("out")
                .connect("x1", "h").connect("x2", "h")
                .connect("h", "out")
                .connect("x1", "out").connect("x2", "out")   // direkt vom Eingang zum Ausgang
                .build();
        for (int epoch = 0; epoch < EPOCHS; epoch++) {
            model.trainEpoch(XOR, LEARNING_RATE);
        }
        printStructure(model);
        printResult(model);
        System.out.print("Was h gelernt hat (Ausgabe bei 00, 01, 10, 11):");
        Neuron h = model.neuron("h");
        for (TrainingExample example : XOR) {
            System.out.printf(Locale.ROOT, " %.2f", model.activations(example.input()).get(h));
        }
        System.out.println();
        System.out.println("  → Nur 1 verstecktes Neuron, und XOR klappt trotzdem: h erkennt einen Sonderfall");
        System.out.println("    (z.B. \"keiner\" = NOR oder \"beide\" = AND), den Rest schafft der Ausgang direkt aus x1, x2.");
        System.out.println();
    }

    private static void saveAndLoad(NetworkModel trained) throws IOException {
        System.out.println("=== 4. Speichern und Laden ===");
        Files.createDirectories(SAVE_FILE.getParent());
        NetworkModelFile.save(trained, SAVE_FILE);
        System.out.println("Gespeichert in " + SAVE_FILE.toAbsolutePath() + ":");
        Files.readAllLines(SAVE_FILE).forEach(line -> System.out.println("  " + line));

        NetworkModel loaded = NetworkModelFile.load(SAVE_FILE);
        boolean identical = true;
        for (TrainingExample example : XOR) {
            if (!Arrays.equals(trained.output(example.input()), loaded.output(example.input()))) {
                identical = false;
            }
        }
        System.out.println("Geladenes Netz gibt bit-genau dasselbe aus: " + identical);
    }

    private static void printStructure(NetworkModel model) {
        System.out.println("Neuronen in Rechenreihenfolge und ihre eingehenden Verbindungen:");
        for (Neuron neuron : model.neurons()) {
            if (neuron.role() == Neuron.Role.INPUT) {
                System.out.println("  " + neuron + " (Eingang)");
                continue;
            }
            StringBuilder sum = new StringBuilder();
            for (Connection connection : model.incoming(neuron)) {
                sum.append(String.format(Locale.ROOT, "%.2f·%s + ", connection.weight(), connection.from()));
            }
            System.out.printf(Locale.ROOT, "  %s = sigmoid(%s%.2f)%n", neuron, sum, neuron.bias());
        }
    }

    private static void printResult(NetworkModel model) {
        System.out.println("Ergebnis:");
        for (TrainingExample example : XOR) {
            double[] x = example.input();
            System.out.printf(Locale.ROOT, "  %.0f %.0f  ->  %.3f   (richtig: %.0f)%n",
                    x[0], x[1], model.output(x)[0], example.targets()[0]);
        }
        System.out.printf(Locale.ROOT, "Loss %.4f, Genauigkeit %.0f %%%n",
                model.loss(XOR), 100 * model.accuracy(XOR));
    }

    private NetworkModelDemo() {
    }
}
