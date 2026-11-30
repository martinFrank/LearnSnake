package com.github.martinfrank.elitegames.learnsnake.neuralnetwork;

import java.util.List;
import java.util.Locale;
import java.util.Random;
import java.util.Set;

/**
 * Lernnotiz 01: Trainiert ein <b>einzelnes Neuron</b> auf AND, OR und XOR und zeigt, wie der Loss sinkt
 * und was das Neuron am Ende gelernt hat.
 * <pre>
 *   x1 ──w1──┐
 *            ├──►  out = sigmoid(w1·x1 + w2·x2 + b)
 *   x2 ──w2──┘
 * </pre>
 * Ein einzelnes Neuron ist das kleinste mögliche Netz: zwei Eingänge, direkt verbunden mit einem Ausgang,
 * also {@code NetworkModel.layered(random, 2, 1)}.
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

    private static void run(String name, List<TrainingExample> examples) {
        System.out.println("=== " + name + " ===");
        NetworkModel neuron = NetworkModel.layered(new Random(SEED), 2, 1);

        System.out.printf(Locale.ROOT, "Epoche %6d: Loss %.4f%n", 0, neuron.loss(examples));
        for (int epoch = 1; epoch <= EPOCHS; epoch++) {
            double loss = neuron.trainEpoch(examples, LEARNING_RATE);
            if (REPORT_EPOCHS.contains(epoch)) {
                System.out.printf(Locale.ROOT, "Epoche %6d: Loss %.4f%n", epoch, loss);
            }
        }

        System.out.println("Ergebnis:");
        for (TrainingExample example : examples) {
            double[] x = example.input();
            System.out.printf(Locale.ROOT, "  %.0f %.0f  ->  %.3f   (richtig: %.0f)%n",
                    x[0], x[1], neuron.output(x)[0], example.targets()[0]);
        }
        System.out.printf(Locale.ROOT, "Gelernt: w1 = %.2f, w2 = %.2f, b = %.2f%n",
                neuron.connection("x1", "out").weight(),
                neuron.connection("x2", "out").weight(),
                neuron.neuron("out").bias());
        System.out.printf(Locale.ROOT, "Genauigkeit: %.0f %%%n%n", 100 * neuron.accuracy(examples));
    }

    private NeuronDemo() {
    }
}
