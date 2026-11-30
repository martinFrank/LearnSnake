package com.github.martinfrank.elitegames.learnsnake.training;

import com.github.martinfrank.elitegames.learnsnake.agent.Agent;
import com.github.martinfrank.elitegames.learnsnake.agent.NeuralNetworkAgent;
import com.github.martinfrank.elitegames.learnsnake.agent.RecordingAgent;
import com.github.martinfrank.elitegames.learnsnake.environment.Environment;
import com.github.martinfrank.elitegames.learnsnake.neuralnetwork.NetworkModel;
import com.github.martinfrank.elitegames.learnsnake.neuralnetwork.TrainingExample;

import java.util.Arrays;
import java.util.Comparator;
import java.util.HashSet;
import java.util.List;
import java.util.LinkedHashMap;
import java.util.Locale;
import java.util.Map;
import java.util.Random;
import java.util.Set;
import java.util.function.Consumer;
import java.util.function.LongFunction;

/**
 * <b>Imitation Learning</b>: Ein neuronales Netz lernt, in jeder Situation dieselbe Aktion zu wählen wie ein Lehrer.
 * <ol>
 *     <li><b>Vormachen:</b> Der Lehrer spielt einige Episoden, ein {@link RecordingAgent} schreibt jeden Zug mit.
 *         Ergebnis: viele {@link TrainingExample}s "Situation → Aktion des Lehrers".</li>
 *     <li><b>Nachmachen lernen:</b> Das Netz wird darauf trainiert wie bei XOR, nur mit mehr Beispielen
 *         und in gemischter Reihenfolge.</li>
 *     <li><b>Prüfen:</b> auf Episoden, die beim Training nicht dabei waren (Testdaten). Gemessen wird die
 *         <b>Übereinstimmung</b>: In wie viel Prozent der Situationen wählt das Netz dieselbe Aktion?</li>
 * </ol>
 * Das ist <b>überwachtes Lernen</b>: Für jedes Beispiel ist die richtige Antwort bekannt. Es gibt keine Belohnung
 * und kein Ziel "viel Essen", nur "mach es wie der Lehrer". Das Netz kann deshalb höchstens so gut werden wie er.
 */
public final class ImitationLearning {

    /**
     * @param demonstrationEpisodes so viele Episoden spielt der Lehrer zum Lernen vor
     * @param testEpisodes          so viele weitere Episoden (andere Spiele) nur zum Prüfen
     * @param hiddenNeurons         Größe der versteckten Schicht
     * @param learningRate          Schrittweite beim Gradientenabstieg
     * @param epochs                wie oft alle Trainingsbeispiele durchgegangen werden
     * @param seed                  für Spiele, Startgewichte und Mischen: gleicher Seed, gleiches Ergebnis
     */
    public record Settings(int demonstrationEpisodes, int testEpisodes, int hiddenNeurons,
                           double learningRate, int epochs, long seed) {

        public static final Settings DEFAULT = new Settings(100, 20, 16, 0.5, 30, 42L);
    }

    /** Messwerte nach einer Epoche. */
    public record EpochResult(int epoch, double loss, double trainingAgreement, double testAgreement) {

        @Override
        public String toString() {
            return String.format(Locale.ROOT, "Epoche %3d | Loss %.4f | Übereinstimmung Training %6.2f %% | Test %6.2f %%",
                    epoch, loss, 100 * trainingAgreement, 100 * testAgreement);
        }
    }

    /**
     * Der ganze Ablauf: vormachen lassen, Netz anlegen, trainieren.
     *
     * @param teacher            der Agent, der vormacht
     * @param environmentForSeed baut ein Environment mit diesem Seed (Trainings- und Testspiele bekommen verschiedene)
     * @param inputNames         Namen der Eingangs-Neuronen, einer pro Merkmal der Observation
     * @param actionNames        Namen der Ausgabe-Neuronen, einer pro Aktion
     * @param report             bekommt Fortschrittsmeldungen, z.B. {@code System.out::println}
     */
    public static NetworkModel imitate(Agent teacher, LongFunction<Environment> environmentForSeed,
                                       List<String> inputNames, List<String> actionNames,
                                       Settings settings, Consumer<String> report) {
        List<TrainingExample> training = recordDemonstrations(teacher, environmentForSeed.apply(settings.seed()),
                actionNames.size(), settings.demonstrationEpisodes());
        List<TrainingExample> test = recordDemonstrations(teacher, environmentForSeed.apply(settings.seed() + 1),
                actionNames.size(), settings.testEpisodes());
        report.accept(String.format(Locale.ROOT,
                "Vorgemacht: %d Züge in %d Episoden (%d verschiedene Situationen), Test: %d Züge in %d Episoden",
                training.size(), settings.demonstrationEpisodes(), distinctSituations(training),
                test.size(), settings.testEpisodes()));

        Random random = new Random(settings.seed());
        NetworkModel network = NetworkModel.layered(random, inputNames, actionNames, settings.hiddenNeurons());
        report.accept(String.format(Locale.ROOT, "Netz: %d → %d → %d, Lernrate %s, %d Epochen",
                inputNames.size(), settings.hiddenNeurons(), actionNames.size(),
                settings.learningRate(), settings.epochs()));
        report.accept(new EpochResult(0, network.loss(training),
                agreement(network, training), agreement(network, test)).toString());

        for (int epoch = 1; epoch <= settings.epochs(); epoch++) {
            double loss = network.trainEpoch(training, settings.learningRate(), random);
            if (epoch == 1 || epoch % 5 == 0 || epoch == settings.epochs()) {
                report.accept(new EpochResult(epoch, loss,
                        agreement(network, training), agreement(network, test)).toString());
            }
        }
        return network;
    }

    /** Der Lehrer spielt {@code episodes} Episoden, jeder seiner Züge wird ein Trainingsbeispiel. */
    public static List<TrainingExample> recordDemonstrations(Agent teacher, Environment environment,
                                                             int actionCount, int episodes) {
        RecordingAgent recorder = new RecordingAgent(teacher, actionCount);
        new Trainer(environment, recorder).run(episodes);
        return recorder.recorded();
    }

    /**
     * Anteil der Beispiele, bei denen das Netz dieselbe Aktion wählt wie der Lehrer, also bei denen die größte
     * Ausgabe des Netzes an derselben Stelle liegt wie die 1 im Target.
     */
    public static double agreement(NetworkModel network, List<TrainingExample> examples) {
        int same = 0;
        for (TrainingExample example : examples) {
            int networkAction = NeuralNetworkAgent.indexOfLargest(network.output(example.input()));
            int teacherAction = NeuralNetworkAgent.indexOfLargest(example.targets());
            if (networkAction == teacherAction) {
                same++;
            }
        }
        return (double) same / examples.size();
    }

    /**
     * Eine Situation, in der das Netz anders entscheidet als der Lehrer.
     *
     * @param observation    die Situation
     * @param teacherAction  was der Lehrer gewählt hat
     * @param networkOutput  was das Netz dazu sagt, ein Wert pro Aktion
     * @param occurrences    wie oft diese Situation in den Beispielen vorkommt
     */
    public record Disagreement(double[] observation, int teacherAction, double[] networkOutput, int occurrences) {

        public int networkAction() {
            return NeuralNetworkAgent.indexOfLargest(networkOutput);
        }
    }

    /** Alle verschiedenen Situationen, in denen das Netz anders entscheidet als der Lehrer, die häufigsten zuerst. */
    public static List<Disagreement> disagreements(NetworkModel network, List<TrainingExample> examples) {
        Map<String, Disagreement> bySituation = new LinkedHashMap<>();
        for (TrainingExample example : examples) {
            double[] output = network.output(example.input());
            int teacherAction = NeuralNetworkAgent.indexOfLargest(example.targets());
            if (NeuralNetworkAgent.indexOfLargest(output) != teacherAction) {
                bySituation.merge(Arrays.toString(example.input()),
                        new Disagreement(example.input(), teacherAction, output, 1),
                        (old, _) -> new Disagreement(old.observation(), old.teacherAction(),
                                old.networkOutput(), old.occurrences() + 1));
            }
        }
        return bySituation.values().stream()
                .sorted(Comparator.comparingInt(Disagreement::occurrences).reversed())
                .toList();
    }

    /** Wie viele verschiedene Observations in den Beispielen stecken. */
    public static int distinctSituations(List<TrainingExample> examples) {
        Set<String> situations = new HashSet<>();
        for (TrainingExample example : examples) {
            situations.add(Arrays.toString(example.input()));
        }
        return situations.size();
    }

    private ImitationLearning() {
    }
}
