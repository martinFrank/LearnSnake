package com.github.martinfrank.elitegames.learnsnake.neuralnetwork;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import java.util.List;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/** Lernnotiz 01: Was ein einzelnes Neuron ({@code layered(random, 2, 1)}) lernen kann und was nicht. */
class SingleNeuronTest {

    private static final double LEARNING_RATE = 1.0;
    private static final int EPOCHS = 10_000;

    @Test
    void sigmoidSquashesIntoZeroToOne() {
        assertEquals(0.5, NetworkModel.sigmoid(0), 1e-12);
        assertTrue(NetworkModel.sigmoid(10) > 0.9999);
        assertTrue(NetworkModel.sigmoid(-10) < 0.0001);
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
        NetworkModel neuron = train(LogicGates.XOR, seed);
        assertTrue(neuron.accuracy(LogicGates.XOR) <= 0.75);
    }

    private static void assertLearns(List<TrainingExample> examples, long seed) {
        NetworkModel neuron = train(examples, seed);
        assertEquals(1.0, neuron.accuracy(examples));
        assertTrue(neuron.loss(examples) < 0.01, "Loss " + neuron.loss(examples));
    }

    private static NetworkModel train(List<TrainingExample> examples, long seed) {
        NetworkModel neuron = NetworkModel.layered(new Random(seed), 2, 1);
        for (int epoch = 0; epoch < EPOCHS; epoch++) {
            neuron.trainEpoch(examples, LEARNING_RATE);
        }
        return neuron;
    }
}
