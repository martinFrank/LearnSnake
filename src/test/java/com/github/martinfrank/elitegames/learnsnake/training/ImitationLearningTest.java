package com.github.martinfrank.elitegames.learnsnake.training;

import com.github.martinfrank.elitegames.learnsnake.agent.Agent;
import com.github.martinfrank.elitegames.learnsnake.agent.NeuralNetworkAgent;
import com.github.martinfrank.elitegames.learnsnake.agent.RecordingAgent;
import com.github.martinfrank.elitegames.learnsnake.agent.RuleBasedSnakeAgent;
import com.github.martinfrank.elitegames.learnsnake.game.snake.SnakeEnvironment;
import com.github.martinfrank.elitegames.learnsnake.neuralnetwork.NetworkModel;
import com.github.martinfrank.elitegames.learnsnake.neuralnetwork.TrainingExample;
import org.junit.jupiter.api.Test;

import java.util.ArrayList;
import java.util.List;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class ImitationLearningTest {

    private static final int SIZE = 10;

    @Test
    void oneHotMarksTheChosenAction() {
        assertArrayEquals(new double[]{0, 1, 0}, RecordingAgent.oneHot(1, 3));
        assertArrayEquals(new double[]{1, 0, 0}, RecordingAgent.oneHot(0, 3));
        assertThrows(IllegalArgumentException.class, () -> RecordingAgent.oneHot(3, 3));
    }

    @Test
    void recordingAgentPassesTheTeachersChoiceOnAndWritesItDown() {
        Agent teacher = new RuleBasedSnakeAgent();
        RecordingAgent recorder = new RecordingAgent(teacher, SnakeEnvironment.ACTION_COUNT);
        SnakeEnvironment environment = new SnakeEnvironment(SIZE, SIZE, 1);
        double[] observation = environment.reset();

        int action = recorder.chooseAction(observation);

        assertEquals(teacher.chooseAction(observation), action);
        TrainingExample recorded = recorder.recorded().getFirst();
        assertArrayEquals(observation, recorded.input());
        assertArrayEquals(RecordingAgent.oneHot(action, SnakeEnvironment.ACTION_COUNT), recorded.targets());
    }

    @Test
    void recordsOneExamplePerStep() {
        List<Integer> steps = new ArrayList<>();
        RecordingAgent recorder = new RecordingAgent(new RuleBasedSnakeAgent(), SnakeEnvironment.ACTION_COUNT);
        new Trainer(new SnakeEnvironment(SIZE, SIZE, 1), recorder).run(3, result -> steps.add(result.steps()));
        assertEquals(steps.stream().mapToInt(Integer::intValue).sum(), recorder.recorded().size());
    }

    @Test
    void indexOfLargestPrefersTheFirstOnTies() {
        assertEquals(1, NeuralNetworkAgent.indexOfLargest(new double[]{0.2, 0.7, 0.1}));
        assertEquals(1, NeuralNetworkAgent.indexOfLargest(new double[]{0.2, 0.7, 0.7}));
        assertEquals(0, NeuralNetworkAgent.indexOfLargest(new double[]{0.5, 0.5, 0.5}));
    }

    @Test
    void neuralNetworkAgentChoosesTheLargestOutput() {
        // Netz von Hand: Ausgang "left" hängt stark am Eingang, die anderen gar nicht
        NetworkModel network = NetworkModel.builder()
                .input("x").output("straight").output("left", -2).output("right")
                .connect("x", "left", 10)
                .build();
        NeuralNetworkAgent agent = new NeuralNetworkAgent(network);
        assertEquals(1, agent.chooseAction(new double[]{1}));   // left: sigmoid(8) ≈ 1, die anderen 0.5
        assertEquals(0, agent.chooseAction(new double[]{0}));   // left: sigmoid(-2) < 0.5, Gleichstand → erste
    }

    @Test
    void layeredWithNamesUsesTheGivenNames() {
        NetworkModel network = NetworkModel.layered(new Random(1),
                SnakeEnvironment.OBSERVATION_NAMES, SnakeEnvironment.ACTION_NAMES, 4);
        assertEquals(SnakeEnvironment.OBSERVATION_SIZE, network.inputs().size());
        assertEquals("food_left", network.inputs().get(SnakeEnvironment.FOOD_LEFT).name());
        assertEquals("right", network.outputs().get(SnakeEnvironment.ACTION_RIGHT).name());
        network.connection("danger_straight", "h4");
        network.connection("h4", "straight");
    }

    @Test
    void agreementAndDisagreementsAgree() {
        List<TrainingExample> examples = ImitationLearning.recordDemonstrations(new RuleBasedSnakeAgent(),
                new SnakeEnvironment(SIZE, SIZE, 3), SnakeEnvironment.ACTION_COUNT, 5);
        NetworkModel untrained = NetworkModel.layered(new Random(1),
                SnakeEnvironment.OBSERVATION_NAMES, SnakeEnvironment.ACTION_NAMES, 4);

        int disagreeing = ImitationLearning.disagreements(untrained, examples).stream()
                .mapToInt(ImitationLearning.Disagreement::occurrences).sum();
        double agreement = ImitationLearning.agreement(untrained, examples);
        assertEquals(examples.size() - disagreeing, Math.round(agreement * examples.size()));
    }

    /**
     * Der eigentliche Test: Das Netz lernt, wie der Rule-Based Agent zu spielen, und erreicht auf neuen Spielen
     * fast seinen Score. Mit weniger Vorführungen und Epochen als im Standard, damit der Test schnell bleibt.
     */
    @Test
    void networkLearnsToPlayLikeTheTeacher() {
        ImitationLearning.Settings settings = new ImitationLearning.Settings(30, 10, 16, 0.5, 10, 42L);
        NetworkModel network = ImitationLearning.imitate(new RuleBasedSnakeAgent(),
                seed -> new SnakeEnvironment(SIZE, SIZE, seed),
                SnakeEnvironment.OBSERVATION_NAMES, SnakeEnvironment.ACTION_NAMES, settings, _ -> { });

        List<TrainingExample> newGames = ImitationLearning.recordDemonstrations(new RuleBasedSnakeAgent(),
                new SnakeEnvironment(SIZE, SIZE, 4242), SnakeEnvironment.ACTION_COUNT, 20);
        assertTrue(ImitationLearning.agreement(network, newGames) > 0.99);

        double teacherScore = new Trainer(new SnakeEnvironment(SIZE, SIZE, 4242), new RuleBasedSnakeAgent())
                .run(100).averageScore();
        double studentScore = new Trainer(new SnakeEnvironment(SIZE, SIZE, 4242), new NeuralNetworkAgent(network))
                .run(100).averageScore();
        assertTrue(studentScore > 0.9 * teacherScore, "Schüler " + studentScore + ", Lehrer " + teacherScore);
    }
}
