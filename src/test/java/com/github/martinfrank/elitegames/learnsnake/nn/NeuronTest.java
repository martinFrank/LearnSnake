package com.github.martinfrank.elitegames.learnsnake.nn;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import java.util.List;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class NeuronTest {

    private static final double LEARNING_RATE = 1.0;
    private static final int EPOCHS = 10_000;

    @Test
    void sigmoidSquashesIntoZeroToOne() {
        assertEquals(0.5, Neuron.sigmoid(0), 1e-12);
        assertTrue(Neuron.sigmoid(10) > 0.9999);
        assertTrue(Neuron.sigmoid(-10) < 0.0001);
    }

    @Test
    void forwardPassByHand() {
        Neuron neuron = new Neuron(new double[]{2.0, -1.0}, 0.5);
        // z = 2·1 + (-1)·3 + 0.5 = -0.5
        assertEquals(-0.5, neuron.weightedSum(new double[]{1, 3}), 1e-12);
        assertEquals(Neuron.sigmoid(-0.5), neuron.output(new double[]{1, 3}), 1e-12);
    }

    @Test
    void rejectsWrongInputSize() {
        Neuron neuron = new Neuron(new double[]{1, 1}, 0);
        assertThrows(IllegalArgumentException.class, () -> neuron.output(new double[]{1}));
    }

    /**
     * Gradient-Check: Die von Hand hergeleitete Ableitung muss zur "ausprobierten" Ableitung passen.
     * Ausprobiert heißt: Gewicht minimal erhöhen und verringern und schauen, wie sich der Loss ändert.
     * Diesen Test brauchen wir später für Backpropagation erst recht.
     */
    @Test
    void gradientMatchesNumericalDerivative() {
        double[] weights = {0.7, -1.3};
        double bias = 0.2;
        double[] input = {1.0, 0.5};
        double target = 1.0;
        double eps = 1e-6;

        Neuron.Gradient gradient = new Neuron(weights, bias).gradient(input, target);

        for (int i = 0; i < weights.length; i++) {
            double[] plus = weights.clone();
            plus[i] += eps;
            double[] minus = weights.clone();
            minus[i] -= eps;
            double numerical = (new Neuron(plus, bias).loss(input, target)
                    - new Neuron(minus, bias).loss(input, target)) / (2 * eps);
            assertEquals(numerical, gradient.weights()[i], 1e-8, "Gewicht " + i);
        }

        double numericalBias = (new Neuron(weights, bias + eps).loss(input, target)
                - new Neuron(weights, bias - eps).loss(input, target)) / (2 * eps);
        assertEquals(numericalBias, gradient.bias(), 1e-8, "Bias");
    }

    /**
     * Die Schuld, die ein Neuron an seine Eingänge zurückgibt ({@code dLoss/dx}), muss ebenfalls stimmen.
     * Davon hängt in einem Netz der Gradient jedes Neurons weiter vorne ab.
     */
    @Test
    void inputGradientMatchesNumericalDerivative() {
        Neuron neuron = new Neuron(new double[]{0.7, -1.3}, 0.2);
        double[] input = {1.0, 0.5};
        double target = 1.0;
        double eps = 1e-6;

        Neuron.Gradient gradient = neuron.gradient(input, target);

        for (int i = 0; i < input.length; i++) {
            double[] plus = input.clone();
            plus[i] += eps;
            double[] minus = input.clone();
            minus[i] -= eps;
            double numerical = (neuron.loss(plus, target) - neuron.loss(minus, target)) / (2 * eps);
            assertEquals(numerical, gradient.inputs()[i], 1e-8, "Eingang " + i);
        }
    }

    @Test
    void oneTrainingStepReducesLoss() {
        Neuron neuron = new Neuron(new double[]{0.7, -1.3}, 0.2);
        double[] input = {1.0, 0.5};
        double before = neuron.loss(input, 1.0);
        neuron.train(input, 1.0, 0.5);
        assertTrue(neuron.loss(input, 1.0) < before);
    }

    @ParameterizedTest
    @ValueSource(longs = {1, 2, 3, 42, 4242})
    void learnsAnd(long seed) {
        assertLearns(LogicGates.AND, seed);
    }

    @ParameterizedTest
    @ValueSource(longs = {1, 2, 3, 42, 4242})
    void learnsOr(long seed) {
        assertLearns(LogicGates.OR, seed);
    }

    /** Eine einzelne Linie kann die XOR-Punkte nie trennen: Mindestens ein Beispiel bleibt falsch. */
    @ParameterizedTest
    @ValueSource(longs = {1, 2, 3, 42, 4242})
    void cannotLearnXor(long seed) {
        Neuron neuron = train(LogicGates.XOR, seed);
        assertTrue(neuron.accuracy(LogicGates.XOR) <= 0.75);
    }

    private static void assertLearns(List<Example> examples, long seed) {
        Neuron neuron = train(examples, seed);
        assertEquals(1.0, neuron.accuracy(examples));
        assertTrue(neuron.loss(examples) < 0.01, "Loss " + neuron.loss(examples));
    }

    private static Neuron train(List<Example> examples, long seed) {
        Neuron neuron = new Neuron(2, new Random(seed));
        for (int epoch = 0; epoch < EPOCHS; epoch++) {
            neuron.trainEpoch(examples, LEARNING_RATE);
        }
        return neuron;
    }
}
