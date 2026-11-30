package com.github.martinfrank.elitegames.learnsnake.neuralnetwork;

import java.util.List;
import java.util.Locale;
import java.util.Random;
import java.util.Set;

/**
 * Lernnotiz 02: Ein Netz mit <b>versteckter Schicht</b> löst XOR, woran das einzelne Neuron gescheitert ist.
 * <pre>
 *   x1 ─┬──► h1 ──┐
 *       │         ├──► out
 *   x2 ─┴──► h2 ──┘
 * </pre>
 * <ol>
 *     <li>Ein von Hand gebautes Netz mit festen Gewichten: or = OR, and = AND, out = "or und nicht and".</li>
 *     <li>Dasselbe Netz lernt XOR selbst per Backpropagation. Was haben die versteckten Neuronen gelernt?</li>
 *     <li>Wie oft klappt das mit 1, 2, 3 oder 4 versteckten Neuronen (viele Seeds)?</li>
 *     <li>Symmetrie: Starten alle versteckten Neuronen gleich, bleiben sie gleich.</li>
 * </ol>
 */
public final class XorDemo {

    private static final long SEED = 42L;
    private static final int HIDDEN = 2;
    private static final double LEARNING_RATE = 1.0;
    private static final int EPOCHS = 10_000;
    private static final Set<Integer> REPORT_EPOCHS = Set.of(0, 1, 10, 100, 500, 1_000, 2_000, 5_000, 10_000);
    private static final int SEEDS_TO_COMPARE = 100;

    static void main() {
        handBuilt();
        learned();
        compareHiddenSizes();
        symmetricStart();
    }

    private static void handBuilt() {
        System.out.println("=== 1. Von Hand gebaut: or = OR, and = AND, out = or und nicht and ===");
        NetworkModel network = NetworkModel.builder()
                .input("x1").input("x2")
                .hidden("or", -10)                                   // ein aktiver Eingang reicht
                .hidden("and", -30)                                  // es braucht beide
                .output("out", -10)                                  // für or, gegen and
                .connect("x1", "or", 20).connect("x2", "or", 20)
                .connect("x1", "and", 20).connect("x2", "and", 20)
                .connect("or", "out", 20).connect("and", "out", -20)
                .build();
        printResult(network);
        printHiddenNeurons(network);
        System.out.println();
    }

    private static void learned() {
        System.out.println("=== 2. Selbst gelernt: " + HIDDEN + " versteckte Neuronen, Seed " + SEED + " ===");
        NetworkModel network = NetworkModel.layered(new Random(SEED), 2, HIDDEN, 1);

        System.out.printf(Locale.ROOT, "Epoche %6d: Loss %.4f%n", 0, network.loss(LogicGates.XOR));
        for (int epoch = 1; epoch <= EPOCHS; epoch++) {
            double loss = network.trainEpoch(LogicGates.XOR, LEARNING_RATE);
            if (REPORT_EPOCHS.contains(epoch)) {
                System.out.printf(Locale.ROOT, "Epoche %6d: Loss %.4f%n", epoch, loss);
            }
        }
        printResult(network);
        printHiddenNeurons(network);
        Neuron out = network.neuron("out");
        System.out.print("Ausgabe-Neuron:");
        for (Connection connection : network.incoming(out)) {
            System.out.printf(Locale.ROOT, " %s → out = %.2f,", connection.from(), connection.weight());
        }
        System.out.printf(Locale.ROOT, " Bias = %.2f%n%n", out.bias());
    }

    private static void compareHiddenSizes() {
        System.out.println("=== 3. Wie oft wird XOR gelernt? (" + SEEDS_TO_COMPARE + " Seeds, "
                + EPOCHS + " Epochen) ===");
        for (int hidden = 1; hidden <= 4; hidden++) {
            int solved = 0;
            for (long seed = 1; seed <= SEEDS_TO_COMPARE; seed++) {
                NetworkModel network = NetworkModel.layered(new Random(seed), 2, hidden, 1);
                for (int epoch = 0; epoch < EPOCHS; epoch++) {
                    network.trainEpoch(LogicGates.XOR, LEARNING_RATE);
                }
                if (network.accuracy(LogicGates.XOR) == 1.0) {
                    solved++;
                }
            }
            System.out.printf(Locale.ROOT, "%d versteckte Neuronen: %3d von %d gelöst%n",
                    hidden, solved, SEEDS_TO_COMPARE);
        }
        System.out.println();
    }

    private static void symmetricStart() {
        System.out.println("=== 4. Symmetrischer Start: beide versteckten Neuronen mit identischen Gewichten ===");
        NetworkModel network = symmetricNetwork();
        for (int epoch = 0; epoch < EPOCHS; epoch++) {
            network.trainEpoch(LogicGates.XOR, LEARNING_RATE);
        }
        printResult(network);
        for (String name : List.of("h1", "h2")) {
            System.out.printf(Locale.ROOT, "  %s: w = (%.4f, %.4f), b = %.4f%n", name,
                    network.connection("x1", name).weight(),
                    network.connection("x2", name).weight(),
                    network.neuron(name).bias());
        }
        System.out.println("  → Die beiden Neuronen sind nach dem Training immer noch identisch.");
    }

    /** Zwei versteckte Neuronen mit genau denselben Startgewichten, auch zum Ausgang. */
    static NetworkModel symmetricNetwork() {
        return NetworkModel.builder()
                .input("x1").input("x2").hidden("h1").hidden("h2").output("out")
                .connect("x1", "h1", 0.5).connect("x2", "h1", -0.3)
                .connect("x1", "h2", 0.5).connect("x2", "h2", -0.3)
                .connect("h1", "out", 0.4).connect("h2", "out", 0.4)
                .build();
    }

    private static void printResult(NetworkModel network) {
        System.out.println("Ergebnis:");
        for (TrainingExample example : LogicGates.XOR) {
            double[] x = example.input();
            System.out.printf(Locale.ROOT, "  %.0f %.0f  ->  %.3f   (richtig: %.0f)%n",
                    x[0], x[1], network.output(x)[0], example.targets()[0]);
        }
        System.out.printf(Locale.ROOT, "Loss %.4f, Genauigkeit %.0f %%%n",
                network.loss(LogicGates.XOR), 100 * network.accuracy(LogicGates.XOR));
    }

    /** Zeigt für jedes versteckte Neuron seine Wahrheitstabelle und welchem Gatter sie entspricht. */
    private static void printHiddenNeurons(NetworkModel network) {
        System.out.println("Versteckte Neuronen (Ausgabe bei 00, 01, 10, 11):");
        for (Neuron neuron : network.neurons()) {
            if (neuron.role() != Neuron.Role.HIDDEN) {
                continue;
            }
            StringBuilder values = new StringBuilder();
            StringBuilder bits = new StringBuilder();
            for (TrainingExample example : LogicGates.XOR) {
                double h = network.activations(example.input()).get(neuron);
                values.append(String.format(Locale.ROOT, " %.2f", h));
                bits.append(h >= 0.5 ? '1' : '0');
            }
            System.out.printf(Locale.ROOT, "  %s:%s  ≈ %-18s (w = %.2f, %.2f, b = %.2f)%n",
                    neuron, values, gateName(bits.toString()),
                    network.connection("x1", neuron.name()).weight(),
                    network.connection("x2", neuron.name()).weight(),
                    neuron.bias());
        }
    }

    /** Name des Gatters zur gerundeten Wahrheitstabelle in der Reihenfolge 00, 01, 10, 11. */
    static String gateName(String bits) {
        return switch (bits) {
            case "0000" -> "immer 0";
            case "0001" -> "AND";
            case "0010" -> "x1 und nicht x2";
            case "0011" -> "x1";
            case "0100" -> "x2 und nicht x1";
            case "0101" -> "x2";
            case "0110" -> "XOR";
            case "0111" -> "OR";
            case "1000" -> "NOR";
            case "1001" -> "XNOR";
            case "1010" -> "nicht x2";
            case "1011" -> "x1 oder nicht x2";
            case "1100" -> "nicht x1";
            case "1101" -> "x2 oder nicht x1";
            case "1110" -> "NAND";
            case "1111" -> "immer 1";
            default -> throw new IllegalArgumentException("Keine Wahrheitstabelle: " + bits);
        };
    }

    private XorDemo() {
    }
}
