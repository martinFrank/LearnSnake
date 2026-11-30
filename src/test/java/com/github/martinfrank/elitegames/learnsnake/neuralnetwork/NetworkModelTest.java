package com.github.martinfrank.elitegames.learnsnake.neuralnetwork;

import org.junit.jupiter.api.Test;

import java.util.List;
import java.util.Map;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class NetworkModelTest {

    private static final List<TrainingExample> XOR = LogicGates.XOR;
    private static final double LEARNING_RATE = 1.0;
    private static final double EPS = 1e-6;
    private static final double TOLERANCE = 1e-8;

    /** h1 = OR, h2 = AND, out = h1 und nicht h2. */
    static NetworkModel handBuiltXor() {
        return NetworkModel.builder()
                .input("x1").input("x2")
                .hidden("or", -10).hidden("and", -30)
                .output("out", -10)
                .connect("x1", "or", 20).connect("x2", "or", 20)
                .connect("x1", "and", 20).connect("x2", "and", 20)
                .connect("or", "out", 20).connect("and", "out", -20)
                .build();
    }

    @Test
    void handBuiltNetworkSolvesXor() {
        NetworkModel model = handBuiltXor();
        assertEquals(1.0, model.accuracy(XOR));
        assertTrue(model.loss(XOR) < 1e-6);
    }

    @Test
    void forwardPassByHand() {
        NetworkModel model = NetworkModel.builder()
                .input("x1").input("x2")
                .hidden("h", 0.5)
                .output("out", -1)
                .connect("x1", "h", 1).connect("x2", "h", -2)
                .connect("h", "out", 3)
                .build();
        Map<Neuron, Double> activations = model.activations(new double[]{1, 1});
        double h = NetworkModel.sigmoid(1 - 2 + 0.5);
        assertEquals(h, activations.get(model.neuron("h")), 1e-12);
        assertEquals(NetworkModel.sigmoid(3 * h - 1), model.output(new double[]{1, 1})[0], 1e-12);
    }

    @Test
    void neuronsAreSortedSoThatEveryNeuronComesAfterItsPredecessors() {
        // absichtlich "falsch herum" definiert: der Ausgang zuerst, h2 vor h1, obwohl h2 von h1 abhängt
        NetworkModel model = NetworkModel.builder()
                .output("out")
                .hidden("h2").hidden("h1")
                .input("x")
                .connect("h1", "h2", 1).connect("h2", "out", 1).connect("x", "h1", 1)
                .build();
        List<String> order = model.neurons().stream().map(Neuron::name).toList();
        assertEquals(List.of("x", "h1", "h2", "out"), order);
    }

    @Test
    void structureCanBeQueriedByName() {
        NetworkModel model = handBuiltXor();
        assertEquals(-20.0, model.connection("and", "out").weight());
        assertEquals(-30.0, model.neuron("and").bias());
        assertEquals(2, model.incoming(model.neuron("or")).size());
        assertEquals(1, model.outgoing(model.neuron("or")).size());
        assertThrows(IllegalArgumentException.class, () -> model.connection("x1", "out"));
    }

    @Test
    void builderRejectsInvalidNetworks() {
        assertThrows(IllegalArgumentException.class, () -> NetworkModel.builder().input("x").input("x"));
        assertThrows(IllegalArgumentException.class, () -> NetworkModel.builder().input("x 1"));
        assertThrows(IllegalArgumentException.class, () -> NetworkModel.builder().input("x").connect("x", "y", 1));
        assertThrows(IllegalArgumentException.class,
                () -> NetworkModel.builder().input("x").output("out").connect("out", "x", 1));
        assertThrows(IllegalArgumentException.class,
                () -> NetworkModel.builder().input("x").output("out").connect("x", "out", 1).connect("x", "out", 2));
        assertThrows(IllegalStateException.class,
                () -> NetworkModel.builder().input("x").output("out").connect("x", "out"));   // kein Random
        assertThrows(IllegalStateException.class, () -> NetworkModel.builder().output("out").build());
        assertThrows(IllegalStateException.class, () -> NetworkModel.builder().input("x").build());
    }

    @Test
    void builderRejectsCycles() {
        NetworkModel.Builder builder = NetworkModel.builder()
                .input("x").hidden("a").hidden("b").output("out")
                .connect("x", "a", 1).connect("a", "b", 1).connect("b", "a", 1).connect("b", "out", 1);
        IllegalStateException e = assertThrows(IllegalStateException.class, builder::build);
        assertTrue(e.getMessage().contains("Kreis"), e.getMessage());
    }

    @Test
    void layeredCreatesFullyConnectedLayersWithReadableNames() {
        NetworkModel model = NetworkModel.layered(new Random(1), 2, 3, 2);
        assertEquals(List.of("x1", "x2"), model.inputs().stream().map(Neuron::name).toList());
        assertEquals(List.of("out1", "out2"), model.outputs().stream().map(Neuron::name).toList());
        assertEquals(2 * 3 + 3 * 2, model.connections().size());
        model.connection("x2", "h3");

        NetworkModel deep = NetworkModel.layered(new Random(1), 2, 2, 2, 1);
        deep.connection("h1_2", "h2_1");
        deep.connection("h2_2", "out");
    }

    /**
     * Gradient-Check: Für jedes Gewicht und jeden Bias die Ableitung zusätzlich numerisch bestimmen
     * (ein bisschen wackeln, Loss-Änderung messen) und mit Backpropagation vergleichen.
     * Mit zwei versteckten Schichten, mehreren Ausgängen und einer Verbindung, die eine Schicht überspringt.
     */
    @Test
    void backpropagationMatchesNumericalDerivative() {
        NetworkModel model = NetworkModel.builder(new Random(7))
                .input("x1").input("x2").input("x3")
                .hidden("a1", 0.1).hidden("a2", -0.2)
                .hidden("b1", 0.3)
                .output("o1", -0.1).output("o2", 0.2)
                .connect("x1", "a1").connect("x2", "a1").connect("x3", "a1")
                .connect("x1", "a2").connect("x3", "a2")
                .connect("a1", "b1").connect("a2", "b1")
                .connect("b1", "o1").connect("b1", "o2")
                .connect("a2", "o2")
                .connect("x2", "o1")                      // überspringt beide versteckten Schichten
                .build();
        TrainingExample example = new TrainingExample(new double[]{0.5, -1.0, 2.0}, new double[]{1.0, 0.0});
        NetworkModel.Gradient gradient = model.gradient(example);

        for (Connection connection : model.connections()) {
            double original = connection.weight();
            connection.setWeight(original + EPS);
            double lossPlus = model.loss(example);
            connection.setWeight(original - EPS);
            double lossMinus = model.loss(example);
            connection.setWeight(original);
            double numerical = (lossPlus - lossMinus) / (2 * EPS);
            assertEquals(numerical, gradient.weights().get(connection), TOLERANCE, "Gewicht " + connection);
        }
        for (Neuron neuron : model.neurons()) {
            if (neuron.role() == Neuron.Role.INPUT) {
                continue;
            }
            double original = neuron.bias();
            neuron.setBias(original + EPS);
            double lossPlus = model.loss(example);
            neuron.setBias(original - EPS);
            double lossMinus = model.loss(example);
            neuron.setBias(original);
            double numerical = (lossPlus - lossMinus) / (2 * EPS);
            assertEquals(numerical, gradient.biases().get(neuron), TOLERANCE, "Bias " + neuron);
        }
    }

    @Test
    void oneTrainingStepReducesLoss() {
        NetworkModel model = NetworkModel.layered(new Random(1), 2, 3, 1);
        TrainingExample example = TrainingExample.of(1, 0, 1);
        double before = model.loss(example);
        model.train(example, 0.5);
        assertTrue(model.loss(example) < before);
    }

    /**
     * Mit Verbindungen, die die versteckte Schicht überspringen, reicht für XOR ein einziges verstecktes Neuron:
     * h erkennt einen Sonderfall (z.B. "keiner" oder "beide"), den Rest rechnet der Ausgang direkt aus x1, x2.
     * Ohne diese Verbindungen ist das unmöglich (siehe HiddenLayerTest.singleHiddenNeuronCannotLearnXor).
     */
    @Test
    void skipConnectionsLetOneHiddenNeuronLearnXor() {
        NetworkModel model = NetworkModel.builder(new Random(3))
                .input("x1").input("x2").hidden("h").output("out")
                .connect("x1", "h").connect("x2", "h")
                .connect("h", "out")
                .connect("x1", "out").connect("x2", "out")
                .build();
        for (int epoch = 0; epoch < 10_000; epoch++) {
            model.trainEpoch(XOR, LEARNING_RATE);
        }
        assertEquals(1.0, model.accuracy(XOR));
    }

    @Test
    void learnsSeveralOutputsAtOnce() {
        // Ausgang 1 = AND, Ausgang 2 = OR, Ausgang 3 = XOR
        List<TrainingExample> gates = List.of(
                new TrainingExample(new double[]{0, 0}, new double[]{0, 0, 0}),
                new TrainingExample(new double[]{0, 1}, new double[]{0, 1, 1}),
                new TrainingExample(new double[]{1, 0}, new double[]{0, 1, 1}),
                new TrainingExample(new double[]{1, 1}, new double[]{1, 1, 0}));
        NetworkModel model = NetworkModel.layered(new Random(42), 2, 4, 3);
        for (int epoch = 0; epoch < 10_000; epoch++) {
            model.trainEpoch(gates, LEARNING_RATE);
        }
        assertEquals(1.0, model.accuracy(gates));
    }

    @Test
    void copyIsIndependent() {
        NetworkModel model = NetworkModel.layered(new Random(42), 2, 2, 1);
        NetworkModel before = model.copy();
        model.trainEpoch(XOR, LEARNING_RATE);
        assertNotEquals(before.connection("x1", "h1").weight(), model.connection("x1", "h1").weight());
        assertEquals(NetworkModelFile.write(before), NetworkModelFile.write(NetworkModel.layered(new Random(42), 2, 2, 1)));
    }

    @Test
    void rejectsWrongSizes() {
        NetworkModel model = handBuiltXor();
        assertThrows(IllegalArgumentException.class, () -> model.output(new double[]{1}));
        assertThrows(IllegalArgumentException.class,
                () -> model.loss(new TrainingExample(new double[]{1, 1}, new double[]{1, 0})));
    }
}
