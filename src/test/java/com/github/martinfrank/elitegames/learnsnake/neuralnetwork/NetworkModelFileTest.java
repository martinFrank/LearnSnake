package com.github.martinfrank.elitegames.learnsnake.neuralnetwork;

import com.github.martinfrank.elitegames.learnsnake.neuralnetwork.NetworkModelFile.ConnectionJson;
import com.github.martinfrank.elitegames.learnsnake.neuralnetwork.NetworkModelFile.Json;
import com.github.martinfrank.elitegames.learnsnake.neuralnetwork.NetworkModelFile.NeuronJson;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.nio.file.Path;
import java.util.List;
import java.util.Random;

import static com.github.martinfrank.elitegames.learnsnake.neuralnetwork.Neuron.Role.HIDDEN;
import static com.github.martinfrank.elitegames.learnsnake.neuralnetwork.Neuron.Role.INPUT;
import static com.github.martinfrank.elitegames.learnsnake.neuralnetwork.Neuron.Role.OUTPUT;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class NetworkModelFileTest {

    private static final List<TrainingExample> XOR = LogicGates.XOR;

    @Test
    void modelMapsOneToOneToJson() {
        Json expected = new Json(1,
                List.of(new NeuronJson("x1", INPUT, null),
                        new NeuronJson("x2", INPUT, null),
                        new NeuronJson("or", HIDDEN, -10.0),
                        new NeuronJson("and", HIDDEN, -30.0),
                        new NeuronJson("out", OUTPUT, -10.0)),
                List.of(new ConnectionJson("x1", "or", 20.0),
                        new ConnectionJson("x2", "or", 20.0),
                        new ConnectionJson("x1", "and", 20.0),
                        new ConnectionJson("x2", "and", 20.0),
                        new ConnectionJson("or", "out", 20.0),
                        new ConnectionJson("and", "out", -20.0)));
        assertEquals(expected, NetworkModelFile.toJson(NetworkModelTest.handBuiltXor()));
    }

    @Test
    void writesReadableJson() {
        String text = NetworkModelFile.write(NetworkModelTest.handBuiltXor());
        assertTrue(text.contains("\"format\" : 1"), text);
        assertTrue(text.contains("\"name\" : \"and\""), text);
        assertTrue(text.contains("\"role\" : \"HIDDEN\""), text);
        assertTrue(text.contains("\"weight\" : -20.0"), text);
        assertTrue(text.lines().count() > 10, "eingerückt, nicht alles auf einer Zeile");
        // Eingänge haben keinen Bias, das Feld fehlt bei ihnen
        String x1 = text.substring(text.indexOf("\"x1\""), text.indexOf('}', text.indexOf("\"x1\"")));
        assertFalse(x1.contains("bias"), x1);
    }

    /** Round-Trip: trainieren, speichern, laden. Das geladene Netz muss bit-genau dasselbe ausgeben. */
    @Test
    void roundTripGivesBitIdenticalNetwork(@TempDir Path dir) throws IOException {
        NetworkModel trained = NetworkModel.layered(new Random(42), 2, 3, 2, 1);
        for (int epoch = 0; epoch < 500; epoch++) {
            trained.trainEpoch(XOR, 1.0);
        }
        Path file = dir.resolve("xor.json");
        NetworkModelFile.save(trained, file);
        NetworkModel loaded = NetworkModelFile.load(file);

        for (TrainingExample example : XOR) {
            assertArrayEquals(trained.output(example.input()), loaded.output(example.input()), 0.0);
        }
        assertEquals(NetworkModelFile.toJson(trained), NetworkModelFile.toJson(loaded));
    }

    @Test
    void outputOrderSurvivesRoundTrip() {
        // Ausgänge in "unnatürlicher" Reihenfolge: b vor a. output[] muss danach gleich sortiert sein.
        NetworkModel model = NetworkModel.builder()
                .input("x").output("b", 1).output("a", -1)
                .connect("x", "a", 2).connect("x", "b", -2)
                .build();
        NetworkModel loaded = NetworkModelFile.read(NetworkModelFile.write(model));
        assertArrayEquals(model.output(new double[]{0.5}), loaded.output(new double[]{0.5}), 0.0);
    }

    @Test
    void readsHandWrittenJson() {
        NetworkModel model = NetworkModelFile.read("""
                {
                  "format": 1,
                  "neurons": [
                    { "name": "x", "role": "INPUT" },
                    { "name": "out", "role": "OUTPUT", "bias": 0.5 }
                  ],
                  "connections": [
                    { "from": "x", "to": "out", "weight": -1.5 }
                  ]
                }
                """);
        assertEquals(-1.5, model.connection("x", "out").weight());
        assertEquals(0.5, model.neuron("out").bias());
    }

    @Test
    void rejectsBrokenFiles() {
        String valid = """
                { "format": 1,
                  "neurons": [ { "name": "x", "role": "INPUT" }, { "name": "out", "role": "OUTPUT", "bias": 0 } ],
                  "connections": [ { "from": "x", "to": "out", "weight": 1 } ] }
                """;
        NetworkModelFile.read(valid);

        assertBroken("");
        assertBroken("kein json");
        assertBroken(valid.replace("\"format\": 1", "\"format\": 2"));                  // unbekannte Version
        assertBroken(valid.replace("\"format\": 1,", ""));                              // Version fehlt
        assertBroken(valid.replace("\"to\": \"out\"", "\"to\": \"nirgendwo\""));         // unbekanntes Neuron
        assertBroken(valid.replace("\"weight\": 1", "\"weigth\": 1"));                  // Tippfehler im Feldnamen
        assertBroken(valid.replace(", \"weight\": 1", ""));                             // Gewicht fehlt
        assertBroken(valid.replace("\"bias\": 0", "\"bias\": \"abc\""));                // keine Zahl
        assertBroken(valid.replace("\"role\": \"OUTPUT\"", "\"role\": \"AUSGANG\""));   // unbekannte Rolle
        assertBroken(valid.replace("\"role\": \"INPUT\"", "\"role\": \"INPUT\", \"bias\": 1"));  // Eingang mit Bias
    }

    private static void assertBroken(String json) {
        assertThrows(IllegalArgumentException.class, () -> NetworkModelFile.read(json), json);
    }
}
