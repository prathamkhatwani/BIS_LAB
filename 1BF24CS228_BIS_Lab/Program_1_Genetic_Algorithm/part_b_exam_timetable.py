import random

subjects = ["CN", "Object Oriented Modelling", "AI", "Competitive Coding",
            "DEV", "Advanced Algorithm", "Bio inspired lab"]
slots = ["Mon 9 AM", "Mon 2 PM", "Tue 9 AM", "Tue 2 PM",
         "Wed 9 AM", "Wed 2 PM", "Thu 9 AM", "Thu 2 PM"]
rooms = ["R1", "R2", "R3"]
teachers = ["T1", "T2", "T3", "T4", "T5", "T6", "T7"]

n = int(input("Population size: "))
gen = int(input("Number of generations: "))
cr = float(input("Crossover rate: "))
mr = float(input("Mutation rate: "))


# Chromosome = 7 genes, each gene = (slot index, room index)
def random_timetable():
    return [(random.randrange(len(slots)), random.randrange(len(rooms)))
            for _ in subjects]


def conflicts(tt):
    c = 0
    for i in range(len(tt)):
        for j in range(i + 1, len(tt)):
            if tt[i][0] == tt[j][0]:  # two exams at the same time
                c += 1
    return c


def fitness(tt):
    return 1 / (1 + conflicts(tt))


def crossover(p1, p2):
    if random.random() < cr:
        point = random.randint(1, len(p1) - 1)
        return p1[:point] + p2[point:]
    return p1[:]


def mutate(tt):
    return [(random.randrange(len(slots)), random.randrange(len(rooms)))
            if random.random() < mr else g for g in tt]


population = [random_timetable() for _ in range(n)]
best = max(population, key=fitness)

for g in range(1, gen + 1):
    weights = [fitness(t) for t in population]
    new_pop = [best]  # elitism
    while len(new_pop) < n:
        p1, p2 = random.choices(population, weights=weights, k=2)
        new_pop.append(mutate(crossover(p1, p2)))
    population = new_pop
    cur = max(population, key=fitness)
    if fitness(cur) > fitness(best):
        best = cur
    if g % 10 == 0:
        print(f"Generation {g:2d}: best fitness = {fitness(best):.3f}, "
              f"conflicts = {conflicts(best)}")

print("\nFinal exam timetable")
print("Subject | Time | Room")
for s, (t, r) in zip(subjects, best):
    print(f"{s} | {slots[t]} | {rooms[r]}")
print("Total conflicts:", conflicts(best))
