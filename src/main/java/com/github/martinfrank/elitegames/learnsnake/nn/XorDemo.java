package com.github.martinfrank.elitegames.learnsnake.nn;

import java.util.List;
import java.util.Locale;
import java.util.Random;
import java.util.Set;

/**
 * Zeigt, wie ein Netz mit versteckter Schicht XOR löst, woran das einzelne Neuron gescheitert ist.
 * <ol>
 *     <li>Ein von Hand gebautes Netz aus drei {@link Neuron}en mit festen Gewichten:
 *         h1 = OR, h2 = AND, Ausgang = "h1 und nicht h2".</li>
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
        System.out.println("=== 1. Von Hand gebaut: h1 = OR, h2 = AND, out = h1 und nicht h2 ===");
        Neuron or = new Neuron(new double[]{20, 20}, -10);            // ein aktiver Eingang reicht
        Neuron and = new Neuron(new double[]{20, 20}, -30);           // es braucht beide
        Neuron orButNotAnd = new Neuron(new double[]{20, -20}, -10);  // für h1, gegen h2
        TwoLayerNetwork network = new TwoLayerNetwork(List.of(or, and), orButNotAnd);
        printResult(network);
        printHiddenNeurons(network);
        System.out.println();
    }

    private static void learned() {
        System.out.println("=== 2. Selbst gelernt: " + HIDDEN + " versteckte Neuronen, Seed " + SEED + " ===");
        List<Example> xor = LogicGates.XOR;
        TwoLayerNetwork network = new TwoLayerNetwork(2, HIDDEN, new Random(SEED));

        System.out.printf(Locale.ROOT, "Epoche %6d: Loss %.4f%n", 0, network.loss(xor));
        for (int epoch = 1; epoch <= EPOCHS; epoch++) {
            double loss = network.trainEpoch(xor, LEARNING_RATE);
            if (REPORT_EPOCHS.contains(epoch)) {
                System.out.printf(Locale.ROOT, "Epoche %6d: Loss %.4f%n", epoch, loss);
            }
        }
        printResult(network);
        printHiddenNeurons(network);
        Neuron out = network.outputNeuron();
        double[] v = out.weights();
        System.out.print("Ausgabe-Neuron:");
        for (int j = 0; j < v.length; j++) {
            System.out.printf(Locale.ROOT, " v%d = %.2f,", j + 1, v[j]);
        }
        System.out.printf(Locale.ROOT, " c = %.2f%n%n", out.bias());
    }

    private static void compareHiddenSizes() {
        System.out.println("=== 3. Wie oft wird XOR gelernt? (" + SEEDS_TO_COMPARE + " Seeds, "
                + EPOCHS + " Epochen) ===");
        for (int hidden = 1; hidden <= 4; hidden++) {
            int solved = 0;
            for (long seed = 1; seed <= SEEDS_TO_COMPARE; seed++) {
                TwoLayerNetwork network = new TwoLayerNetwork(2, hidden, new Random(seed));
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
        Neuron twin = new Neuron(new double[]{0.5, -0.3}, 0);
        TwoLayerNetwork network = new TwoLayerNetwork(List.of(twin, twin), new Neuron(new double[]{0.4, 0.4}, 0));
        for (int epoch = 0; epoch < EPOCHS; epoch++) {
            network.trainEpoch(LogicGates.XOR, LEARNING_RATE);
        }
        printResult(network);
        List<Neuron> hidden = network.hiddenLayer();
        for (int j = 0; j < hidden.size(); j++) {
            double[] w = hidden.get(j).weights();
            System.out.printf(Locale.ROOT, "  h%d: w = (%.4f, %.4f), b = %.4f%n",
                    j + 1, w[0], w[1], hidden.get(j).bias());
        }
        System.out.println("  → Die beiden Neuronen sind nach dem Training immer noch identisch.");
    }

    private static void printResult(TwoLayerNetwork network) {
        System.out.println("Ergebnis:");
        for (Example example : LogicGates.XOR) {
            double[] x = example.input();
            System.out.printf(Locale.ROOT, "  %.0f %.0f  ->  %.3f   (richtig: %.0f)%n",
                    x[0], x[1], network.output(x), example.target());
        }
        System.out.printf(Locale.ROOT, "Loss %.4f, Genauigkeit %.0f %%%n",
                network.loss(LogicGates.XOR), 100 * network.accuracy(LogicGates.XOR));
    }

    /** Zeigt für jedes versteckte Neuron seine Wahrheitstabelle und welchem Gatter sie entspricht. */
    private static void printHiddenNeurons(TwoLayerNetwork network) {
        System.out.println("Versteckte Neuronen (Ausgabe bei 00, 01, 10, 11):");
        List<Neuron> hidden = network.hiddenLayer();
        for (int j = 0; j < hidden.size(); j++) {
            Neuron neuron = hidden.get(j);
            StringBuilder values = new StringBuilder();
            StringBuilder bits = new StringBuilder();
            for (Example example : LogicGates.XOR) {
                double h = neuron.output(example.input());
                values.append(String.format(Locale.ROOT, " %.2f", h));
                bits.append(h >= 0.5 ? '1' : '0');
            }
            double[] w = neuron.weights();
            System.out.printf(Locale.ROOT, "  h%d:%s  ≈ %-18s (w = %.2f, %.2f, b = %.2f)%n",
                    j + 1, values, gateName(bits.toString()), w[0], w[1], neuron.bias());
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
