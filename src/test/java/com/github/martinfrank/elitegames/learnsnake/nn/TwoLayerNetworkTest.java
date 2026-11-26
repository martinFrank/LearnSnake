package com.github.martinfrank.elitegames.learnsnake.nn;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class TwoLayerNetworkTest {

    private static final double LEARNING_RATE = 1.0;
    private static final int EPOCHS = 10_000;
    private static final double EPS = 1e-6;
    private static final double TOLERANCE = 1e-8;

    /** h1 = OR, h2 = AND, out = h1 und nicht h2. */
    private static TwoLayerNetwork handBuiltXor() {
        return new TwoLayerNetwork(
                new double[][]{{20, 20}, {20, 20}},
                new double[]{-10, -30},
                new double[]{20, -20},
                -10);
    }

    @Test
    void handBuiltNetworkSolvesXor() {
        TwoLayerNetwork network = handBuiltXor();
        assertEquals(1.0, network.accuracy(LogicGates.XOR));
        assertTrue(network.loss(LogicGates.XOR) < 1e-6);
    }

    @Test
    void forwardPassByHand() {
        TwoLayerNetwork network = new TwoLayerNetwork(
                new double[][]{{1.0, -2.0}, {0.5, 0.5}},
                new double[]{0.0, -1.0},
                new double[]{2.0, -1.0},
                0.5);
        double[] input = {1, 1};
        // h1 = sigmoid(1 - 2 + 0) = sigmoid(-1), h2 = sigmoid(0.5 + 0.5 - 1) = sigmoid(0)
        double h1 = Neuron.sigmoid(-1);
        double h2 = Neuron.sigmoid(0);
        assertArrayEquals(new double[]{h1, h2}, network.hidden(input), 1e-12);
        assertEquals(Neuron.sigmoid(2 * h1 - h2 + 0.5), network.output(input), 1e-12);
    }

    @Test
    void rejectsWrongInputSize() {
        TwoLayerNetwork network = handBuiltXor();
        assertThrows(IllegalArgumentException.class, () -> network.output(new double[]{1}));
    }

    @Test
    void rejectsInconsistentShapes() {
        assertThrows(IllegalArgumentException.class, () -> new TwoLayerNetwork(
                new double[][]{{1, 1}, {1, 1}}, new double[]{0}, new double[]{1, 1}, 0));
        assertThrows(IllegalArgumentException.class, () -> new TwoLayerNetwork(
                new double[][]{{1, 1}, {1}}, new double[]{0, 0}, new double[]{1, 1}, 0));
    }

    /**
     * Gradient-Check für <b>jedes</b> Gewicht, auch die der versteckten Schicht.
     * Stimmt die Backprop-Herleitung irgendwo nicht, schlägt genau der betroffene Parameter fehl.
     */
    @Test
    void backpropagationMatchesNumericalDerivative() {
        Random random = new Random(7);
        int inputs = 3;
        int hidden = 4;
        double[][] w = new double[hidden][inputs];
        double[] b = new double[hidden];
        double[] v = new double[hidden];
        for (int j = 0; j < hidden; j++) {
            for (int i = 0; i < inputs; i++) {
                w[j][i] = random.nextDouble(-2, 2);
            }
            b[j] = random.nextDouble(-1, 1);
            v[j] = random.nextDouble(-2, 2);
        }
        double c = 0.3;
        double[] input = {1.0, 0.5, -0.7};
        double target = 1.0;

        TwoLayerNetwork.Gradient gradient = new TwoLayerNetwork(w, b, v, c).gradient(input, target);

        for (int j = 0; j < hidden; j++) {
            for (int i = 0; i < inputs; i++) {
                double[][] plus = deepCopy(w);
                plus[j][i] += EPS;
                double[][] minus = deepCopy(w);
                minus[j][i] -= EPS;
                double numerical = (new TwoLayerNetwork(plus, b, v, c).loss(input, target)
                        - new TwoLayerNetwork(minus, b, v, c).loss(input, target)) / (2 * EPS);
                assertEquals(numerical, gradient.hiddenWeights()[j][i], TOLERANCE, "w[" + j + "][" + i + "]");
            }

            double[] bPlus = b.clone();
            bPlus[j] += EPS;
            double[] bMinus = b.clone();
            bMinus[j] -= EPS;
            double numericalB = (new TwoLayerNetwork(w, bPlus, v, c).loss(input, target)
                    - new TwoLayerNetwork(w, bMinus, v, c).loss(input, target)) / (2 * EPS);
            assertEquals(numericalB, gradient.hiddenBiases()[j], TOLERANCE, "b[" + j + "]");

            double[] vPlus = v.clone();
            vPlus[j] += EPS;
            double[] vMinus = v.clone();
            vMinus[j] -= EPS;
            double numericalV = (new TwoLayerNetwork(w, b, vPlus, c).loss(input, target)
                    - new TwoLayerNetwork(w, b, vMinus, c).loss(input, target)) / (2 * EPS);
            assertEquals(numericalV, gradient.outputWeights()[j], TOLERANCE, "v[" + j + "]");
        }

        double numericalC = (new TwoLayerNetwork(w, b, v, c + EPS).loss(input, target)
                - new TwoLayerNetwork(w, b, v, c - EPS).loss(input, target)) / (2 * EPS);
        assertEquals(numericalC, gradient.outputBias(), TOLERANCE, "c");
    }

    @Test
    void oneTrainingStepReducesLoss() {
        TwoLayerNetwork network = new TwoLayerNetwork(2, 3, new Random(1));
        double[] input = {1.0, 0.0};
        double before = network.loss(input, 1.0);
        network.train(input, 1.0, 0.5);
        assertTrue(network.loss(input, 1.0) < before);
    }

    @ParameterizedTest
    @ValueSource(longs = {1, 2, 3, 42, 4242})
    void learnsXor(long seed) {
        TwoLayerNetwork network = trainXor(4, seed);
        assertEquals(1.0, network.accuracy(LogicGates.XOR));
        assertTrue(network.loss(LogicGates.XOR) < 0.01, "Loss " + network.loss(LogicGates.XOR));
    }

    /** Mit nur einem versteckten Neuron gibt es wieder nur eine Linie: XOR bleibt unlösbar. */
    @ParameterizedTest
    @ValueSource(longs = {1, 2, 3, 42, 4242})
    void singleHiddenNeuronCannotLearnXor(long seed) {
        TwoLayerNetwork network = trainXor(1, seed);
        assertTrue(network.accuracy(LogicGates.XOR) <= 0.75);
    }

    /** Identische Startgewichte → identische Gradienten → die Neuronen bleiben für immer Kopien voneinander. */
    @Test
    void symmetricStartStaysSymmetric() {
        TwoLayerNetwork network = new TwoLayerNetwork(
                new double[][]{{0.5, -0.3}, {0.5, -0.3}},
                new double[]{0, 0},
                new double[]{0.4, 0.4},
                0);
        for (int epoch = 0; epoch < EPOCHS; epoch++) {
            network.trainEpoch(LogicGates.XOR, LEARNING_RATE);
        }
        double[][] w = network.hiddenWeights();
        assertArrayEquals(w[0], w[1], 0.0);
        assertEquals(network.hiddenBiases()[0], network.hiddenBiases()[1], 0.0);
        assertTrue(network.accuracy(LogicGates.XOR) < 1.0);
    }

    @Test
    void gateNamesFromTruthTable() {
        assertEquals("OR", XorDemo.gateName("0111"));
        assertEquals("AND", XorDemo.gateName("0001"));
        assertEquals("NAND", XorDemo.gateName("1110"));
        assertThrows(IllegalArgumentException.class, () -> XorDemo.gateName("01"));
    }

    private static TwoLayerNetwork trainXor(int hidden, long seed) {
        TwoLayerNetwork network = new TwoLayerNetwork(2, hidden, new Random(seed));
        for (int epoch = 0; epoch < EPOCHS; epoch++) {
            network.trainEpoch(LogicGates.XOR, LEARNING_RATE);
        }
        return network;
    }

    private static double[][] deepCopy(double[][] array) {
        double[][] copy = new double[array.length][];
        for (int j = 0; j < array.length; j++) {
            copy[j] = array[j].clone();
        }
        return copy;
    }
}
