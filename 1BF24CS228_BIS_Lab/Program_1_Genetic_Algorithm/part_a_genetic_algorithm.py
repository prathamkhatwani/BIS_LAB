import random

# Genetic Algorithm - one generation, fitness f(x) = x^2
def fitness(x):
    return x * x


def to_decimal(chrom):
    return int("".join(map(str, chrom)), 2)


nbits = int(input("Number of bits: "))
pop_size = int(input("Population size: "))
cr = float(input("Crossover rate: "))
mr = float(input("Mutation rate: "))

population = []
print("Enter the initial binary population:")
for i in range(pop_size):
    s = input(f"Chromosome {i+1}: ").strip()
    population.append([int(b) for b in s])

# Evaluate fitness
xs = [to_decimal(c) for c in population]
fits = [fitness(x) for x in xs]
print("\nInitial population")
for c, x, f in zip(population, xs, fits):
    print("".join(map(str, c)), "x =", x, "fitness =", f)


# Roulette-wheel selection
def roulette(pop, fits):
    total = sum(fits)
    r = random.uniform(0, total)
    acc = 0
    for c, f in zip(pop, fits):
        acc += f
        if acc >= r:
            return c[:]
    return pop[-1][:]


selected = [roulette(population, fits) for _ in range(pop_size)]

# Single-point crossover on pairs
offspring = []
for i in range(0, pop_size, 2):
    p1, p2 = selected[i], selected[(i + 1) % pop_size]
    if random.random() < cr:
        point = random.randint(1, nbits - 1)
        c1, c2 = p1[:point] + p2[point:], p2[:point] + p1[point:]
    else:
        c1, c2 = p1[:], p2[:]
    offspring += [c1, c2]
offspring = offspring[:pop_size]

# Bit-flip mutation
for c in offspring:
    for j in range(nbits):
        if random.random() < mr:
            c[j] = 1 - c[j]

# New population and its fitness
new_fits = [fitness(to_decimal(c)) for c in offspring]
print("\nNew population")
for c, f in zip(offspring, new_fits):
    print("".join(map(str, c)), "x =", to_decimal(c), "fitness =", f)

best = max(range(pop_size), key=lambda i: new_fits[i])
print("\nBest chromosome:", "".join(map(str, offspring[best])))
print("x =", to_decimal(offspring[best]), " fitness =", new_fits[best])
