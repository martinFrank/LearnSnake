package com.github.martinfrank.elitegames.learnsnake.nn;

import java.util.List;
import java.util.Locale;
import java.util.Random;
import java.util.Set;

/**
 * Trainiert ein einzelnes Neuron auf AND, OR und XOR und zeigt, wie der Loss sinkt
 * und was das Neuron am Ende gelernt hat.
 */
public final class NeuronDemo {

    private static final long SEED = 42L;
    private static final double LEARNING_RATE = 1.0;
    private static final int EPOCHS = 10_000;
    private static final Set<Integer> REPORT_EPOCHS = Set.of(0, 1, 10, 100, 1_000, 10_000);

    static void main() {
        run("AND", LogicGates.AND);
        run("OR", LogicGates.OR);
        run("XOR", LogicGates.XOR);
    }

    private static void run(String name, List<Example> examples) {
        System.out.println("=== " + name + " ===");
        Neuron neuron = new Neuron(2, new Random(SEED));

        System.out.printf(Locale.ROOT, "Epoche %6d: Loss %.4f%n", 0, neuron.loss(examples));
        for (int epoch = 1; epoch <= EPOCHS; epoch++) {
            double loss = neuron.trainEpoch(examples, LEARNING_RATE);
            if (REPORT_EPOCHS.contains(epoch)) {
                System.out.printf(Locale.ROOT, "Epoche %6d: Loss %.4f%n", epoch, loss);
            }
        }

        System.out.println("Ergebnis:");
        for (Example example : examples) {
            double[] x = example.input();
            System.out.printf(Locale.ROOT, "  %.0f %.0f  ->  %.3f   (richtig: %.0f)%n",
                    x[0], x[1], neuron.output(x), example.target());
        }
        double[] w = neuron.weights();
        System.out.printf(Locale.ROOT, "Gelernt: w1 = %.2f, w2 = %.2f, b = %.2f%n", w[0], w[1], neuron.bias());
        System.out.printf(Locale.ROOT, "Genauigkeit: %.0f %%%n%n", 100 * neuron.accuracy(examples));
    }

    private NeuronDemo() {
    }
}
