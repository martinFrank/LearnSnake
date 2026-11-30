package com.github.martinfrank.elitegames.learnsnake.neuralnetwork;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/** Lernnotiz 02: Mit einer versteckten Schicht wird XOR lernbar. */
class HiddenLayerTest {

    private static final double LEARNING_RATE = 1.0;
    private static final int EPOCHS = 10_000;

    /** Hält die Zahlen aus Lernnotiz 02 fest (Seed 42, 2 versteckte Neuronen, 10'000 Epochen). */
    @Test
    void reproducesTheResultFromTheLearningNote() {
        NetworkModel network = trainXor(2, 42);
        assertEquals(1.0, network.accuracy(LogicGates.XOR));
        assertEquals(0.0001, network.loss(LogicGates.XOR), 0.00005);
        assertEquals(11.18, network.connection("h1", "out").weight(), 0.005);
        assertEquals(-11.29, network.connection("h2", "out").weight(), 0.005);
    }

    @ParameterizedTest
    @ValueSource(longs = {1, 2, 3, 42, 4242})
    void learnsXor(long seed) {
        NetworkModel network = trainXor(4, seed);
        assertEquals(1.0, network.accuracy(LogicGates.XOR));
        assertTrue(network.loss(LogicGates.XOR) < 0.01, "Loss " + network.loss(LogicGates.XOR));
    }

    /** Mit nur einem versteckten Neuron gibt es wieder nur eine Linie: XOR bleibt unlösbar. */
    @ParameterizedTest
    @ValueSource(longs = {1, 2, 3, 42, 4242})
    void singleHiddenNeuronCannotLearnXor(long seed) {
        NetworkModel network = trainXor(1, seed);
        assertTrue(network.accuracy(LogicGates.XOR) <= 0.75);
    }

    /** Identische Startgewichte → identische Gradienten → die Neuronen bleiben für immer Kopien voneinander. */
    @Test
    void symmetricStartStaysSymmetric() {
        NetworkModel network = XorDemo.symmetricNetwork();
        for (int epoch = 0; epoch < EPOCHS; epoch++) {
            network.trainEpoch(LogicGates.XOR, LEARNING_RATE);
        }
        assertEquals(network.connection("x1", "h1").weight(), network.connection("x1", "h2").weight(), 0.0);
        assertEquals(network.connection("x2", "h1").weight(), network.connection("x2", "h2").weight(), 0.0);
        assertEquals(network.neuron("h1").bias(), network.neuron("h2").bias(), 0.0);
        assertTrue(network.accuracy(LogicGates.XOR) < 1.0);
    }

    @Test
    void gateNamesFromTruthTable() {
        assertEquals("OR", XorDemo.gateName("0111"));
        assertEquals("AND", XorDemo.gateName("0001"));
        assertEquals("NAND", XorDemo.gateName("1110"));
        assertThrows(IllegalArgumentException.class, () -> XorDemo.gateName("01"));
    }

    private static NetworkModel trainXor(int hidden, long seed) {
        NetworkModel network = NetworkModel.layered(new Random(seed), 2, hidden, 1);
        for (int epoch = 0; epoch < EPOCHS; epoch++) {
            network.trainEpoch(LogicGates.XOR, LEARNING_RATE);
        }
        return network;
    }
}
