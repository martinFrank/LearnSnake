package com.github.martinfrank.elitegames.learnsnake.nn;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import java.util.ArrayList;
import java.util.List;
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
        Neuron or = new Neuron(new double[]{20, 20}, -10);
        Neuron and = new Neuron(new double[]{20, 20}, -30);
        Neuron orButNotAnd = new Neuron(new double[]{20, -20}, -10);
        return new TwoLayerNetwork(List.of(or, and), orButNotAnd);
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
                List.of(new Neuron(new double[]{1.0, -2.0}, 0.0), new Neuron(new double[]{0.5, 0.5}, -1.0)),
                new Neuron(new double[]{2.0, -1.0}, 0.5));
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
        Neuron twoInputs = new Neuron(new double[]{1, 1}, 0);
        Neuron oneInput = new Neuron(new double[]{1}, 0);
        // Ausgabe-Neuron hat 1 Eingang, es gibt aber 2 versteckte Neuronen
        assertThrows(IllegalArgumentException.class,
                () -> new TwoLayerNetwork(List.of(twoInputs, twoInputs), oneInput));
        // versteckte Neuronen mit unterschiedlich vielen Eingängen
        assertThrows(IllegalArgumentException.class,
                () -> new TwoLayerNetwork(List.of(twoInputs, oneInput), twoInputs));
        assertThrows(IllegalArgumentException.class, () -> new TwoLayerNetwork(List.of(), oneInput));
    }

    @Test
    void trainingDoesNotChangeTheNeuronsPassedIn() {
        Neuron hidden = new Neuron(new double[]{0.5, -0.3}, 0);
        Neuron output = new Neuron(new double[]{0.4}, 0);
        TwoLayerNetwork network = new TwoLayerNetwork(List.of(hidden), output);
        network.trainEpoch(LogicGates.OR, LEARNING_RATE);
        assertArrayEquals(new double[]{0.5, -0.3}, hidden.weights(), 0.0);
        assertArrayEquals(new double[]{0.4}, output.weights(), 0.0);
    }

    /**
     * Gradient-Check für <b>jedes</b> Gewicht, auch die der versteckten Neuronen.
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

        TwoLayerNetwork.Gradient gradient = network(w, b, v, c).gradient(input, target);

        for (int j = 0; j < hidden; j++) {
            for (int i = 0; i < inputs; i++) {
                double[][] plus = deepCopy(w);
                plus[j][i] += EPS;
                double[][] minus = deepCopy(w);
                minus[j][i] -= EPS;
                double numerical = (network(plus, b, v, c).loss(input, target)
                        - network(minus, b, v, c).loss(input, target)) / (2 * EPS);
                assertEquals(numerical, gradient.hidden().get(j).weights()[i], TOLERANCE,
                        "Gewicht " + i + " von h" + (j + 1));
            }

            double[] bPlus = b.clone();
            bPlus[j] += EPS;
            double[] bMinus = b.clone();
            bMinus[j] -= EPS;
            double numericalB = (network(w, bPlus, v, c).loss(input, target)
                    - network(w, bMinus, v, c).loss(input, target)) / (2 * EPS);
            assertEquals(numericalB, gradient.hidden().get(j).bias(), TOLERANCE, "Bias von h" + (j + 1));

            double[] vPlus = v.clone();
            vPlus[j] += EPS;
            double[] vMinus = v.clone();
            vMinus[j] -= EPS;
            double numericalV = (network(w, b, vPlus, c).loss(input, target)
                    - network(w, b, vMinus, c).loss(input, target)) / (2 * EPS);
            assertEquals(numericalV, gradient.output().weights()[j], TOLERANCE, "Ausgabe-Gewicht " + j);
        }

        double numericalC = (network(w, b, v, c + EPS).loss(input, target)
                - network(w, b, v, c - EPS).loss(input, target)) / (2 * EPS);
        assertEquals(numericalC, gradient.output().bias(), TOLERANCE, "Ausgabe-Bias");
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
        Neuron twin = new Neuron(new double[]{0.5, -0.3}, 0);
        TwoLayerNetwork network = new TwoLayerNetwork(List.of(twin, twin), new Neuron(new double[]{0.4, 0.4}, 0));
        for (int epoch = 0; epoch < EPOCHS; epoch++) {
            network.trainEpoch(LogicGates.XOR, LEARNING_RATE);
        }
        List<Neuron> hidden = network.hiddenLayer();
        assertArrayEquals(hidden.get(0).weights(), hidden.get(1).weights(), 0.0);
        assertEquals(hidden.get(0).bias(), hidden.get(1).bias(), 0.0);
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

    /** Baut ein Netz aus Gewichten: w[j] und b[j] für verstecktes Neuron j, v und c für das Ausgabe-Neuron. */
    private static TwoLayerNetwork network(double[][] w, double[] b, double[] v, double c) {
        List<Neuron> hidden = new ArrayList<>();
        for (int j = 0; j < w.length; j++) {
            hidden.add(new Neuron(w[j], b[j]));
        }
        return new TwoLayerNetwork(hidden, new Neuron(v, c));
    }

    private static double[][] deepCopy(double[][] array) {
        double[][] copy = new double[array.length][];
        for (int j = 0; j < array.length; j++) {
            copy[j] = array[j].clone();
        }
        return copy;
    }
}
