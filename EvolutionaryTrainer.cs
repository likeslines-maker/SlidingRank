namespace SlidingRank.ML
{
    public class EvolutionaryTrainer
    {
        public class Genome
        {
            public List<Gene> Genes { get; set; } = new();
            public double Fitness { get; set; }

            public class Gene
            {
                public int Value { get; set; }
                public string Operation { get; set; } = "+";
                public Gene? Left { get; set; }
                public Gene? Right { get; set; }

                public double Evaluate(Dictionary<string, double> variables)
                {
                    if (Left == null && Right == null)
                        return Value;

                    double leftVal = Left?.Evaluate(variables) ?? 0;
                    double rightVal = Right?.Evaluate(variables) ?? 0;

                    return Operation switch
                    {
                        "+" => leftVal + rightVal,
                        "-" => leftVal - rightVal,
                        "*" => leftVal * rightVal,
                        "/" => rightVal != 0 ? leftVal / rightVal : 0,
                        "^" => Math.Pow(leftVal, rightVal),
                        _ => leftVal + rightVal
                    };
                }
            }

            public double Evaluate(Dictionary<string, double> variables)
            {
                return Genes.LastOrDefault()?.Evaluate(variables) ?? 0;
            }
        }

        private readonly Random _random = new();

        public Genome Evolve(Func<Genome, double> fitnessFunction,
                            int populationSize = 100,
                            int generations = 1000)
        {
            // Инициализация популяции
            var population = new List<Genome>();
            for (int i = 0; i < populationSize; i++)
            {
                population.Add(CreateRandomGenome());
            }

            // Эволюция
            for (int gen = 0; gen < generations; gen++)
            {
                // Оценка приспособленности
                Parallel.ForEach(population, genome =>
                {
                    genome.Fitness = fitnessFunction(genome);
                });

                // Сортировка по приспособленности
                population = population.OrderByDescending(g => g.Fitness).ToList();

                // Селекция и скрещивание
                var newPopulation = new List<Genome>();

                // Элитизм: сохраняем лучших
                int eliteCount = populationSize / 10;
                newPopulation.AddRange(population.Take(eliteCount));

                // Скрещивание
                while (newPopulation.Count < populationSize)
                {
                    var parent1 = SelectParent(population);
                    var parent2 = SelectParent(population);
                    var child = Crossover(parent1, parent2);

                    // Мутация
                    if (_random.NextDouble() < 0.1)
                        Mutate(child);

                    newPopulation.Add(child);
                }

                population = newPopulation;
            }

            return population.OrderByDescending(g => g.Fitness).First();
        }

        private Genome CreateRandomGenome()
        {
            var genome = new Genome();
            int geneCount = _random.Next(3, 10);

            for (int i = 0; i < geneCount; i++)
            {
                genome.Genes.Add(new Genome.Gene
                {
                    Value = _random.Next(-10, 10),
                    Operation = GetRandomOperation()
                });
            }

            return genome;
        }

        private string GetRandomOperation()
        {
            string[] operations = { "+", "-", "*", "/" };
            return operations[_random.Next(operations.Length)];
        }

        private Genome SelectParent(List<Genome> population)
        {
            // Турнирная селекция
            int tournamentSize = 5;
            var tournament = new List<Genome>();

            for (int i = 0; i < tournamentSize; i++)
            {
                tournament.Add(population[_random.Next(population.Count)]);
            }

            return tournament.OrderByDescending(g => g.Fitness).First();
        }

        private Genome Crossover(Genome parent1, Genome parent2)
        {
            var child = new Genome();

            // Одноточечный кроссовер
            int crossoverPoint = Math.Min(parent1.Genes.Count, parent2.Genes.Count) / 2;

            child.Genes.AddRange(parent1.Genes.Take(crossoverPoint));
            child.Genes.AddRange(parent2.Genes.Skip(crossoverPoint));

            return child;
        }

        private void Mutate(Genome genome)
        {
            if (genome.Genes.Count == 0) return;

            int index = _random.Next(genome.Genes.Count);
            var gene = genome.Genes[index];

            // Случайная мутация
            if (_random.NextDouble() < 0.3)
                gene.Value += _random.Next(-5, 5);

            if (_random.NextDouble() < 0.2)
                gene.Operation = GetRandomOperation();
        }
    }
}