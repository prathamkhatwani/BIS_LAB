import random
import numpy as np
import sympy as sp

# ---------------- Setup ----------------
POP_SIZE, MAX_GEN = 80, 80
HEAD, N_GENES = 7, 2
MUT_RATE = 0.05
OPERATORS = {'+': 2, '-': 2, '*': 2, '/': 2, 'sin': 1, 'cos': 1}
TERMINALS = ['x']
RNC_RANGE = (-5.0, 5.0)
N_RNC = 5                                # constants stored per gene
TAIL = HEAD * (2 - 1) + 1                # tail length = h*(n_max-1)+1
GENE_LEN = HEAD + TAIL                   # = 2*head + 1
GENE_POOL = list(OPERATORS) + TERMINALS + list(range(N_RNC))  # ints = RNC index
THRESHOLD = 0.1

# ---------------- Synthetic noisy dataset ----------------
X = np.linspace(-5, 5, 100)
Y_TRUE = X**2 + np.sin(X) + 3
Y = Y_TRUE + np.random.normal(0, 0.3, X.size)


# ---------------- Chromosome creation ----------------
def random_gene():
    sym = [random.choice(GENE_POOL) for _ in range(HEAD)]
    sym += [random.choice(TERMINALS + list(range(N_RNC))) for _ in range(TAIL)]
    rnc = [random.uniform(*RNC_RANGE) for _ in range(N_RNC)]
    return {'sym': sym, 'rnc': rnc}


def random_chromosome():
    return [random_gene() for _ in range(N_GENES)]


# ---------------- Gene expression: genotype -> phenotype ----------------
def express(gene):
    """Read K-expression left to right (level order) and build the tree."""
    sym = gene['sym']
    nodes = [[sym[0], []]]
    queue, pos = [nodes[0]], 1
    while queue:
        node = queue.pop(0)
        s = node[0]
        arity = OPERATORS.get(s, 0)
        for _ in range(arity):
            child = [sym[pos], []]
            pos += 1
            node[1].append(child)
            queue.append(child)
    return nodes[0]


def evaluate(node, gene, x):
    s, ch = node
    if s in OPERATORS:
        a = [evaluate(c, gene, x) for c in ch]
        if s == '+': return a[0] + a[1]
        if s == '-': return a[0] - a[1]
        if s == '*': return a[0] * a[1]
        if s == '/':                               # protected division
            den = np.where(np.abs(a[1]) < 1e-6, 1.0, a[1])
            return np.where(np.abs(a[1]) < 1e-6, 1.0, a[0] / den)
        if s == 'sin': return np.sin(a[0])
        if s == 'cos': return np.cos(a[0])
    if s == 'x': return x
    return np.full_like(x, gene['rnc'][s])         # RNC terminal


def predict(chrom, x):
    return sum(evaluate(express(g), g, x) for g in chrom)  # genes linked by '+'


def mse(chrom):
    with np.errstate(all='ignore'):
        p = predict(chrom, X)
        err = np.mean((p - Y) ** 2)
    return err if np.isfinite(err) else 1e12


# ---------------- Genetic operators ----------------
def tournament(pop, fit, k=3):
    idx = random.sample(range(len(pop)), k)
    return pop[min(idx, key=lambda i: fit[i])]


def clone(c):
    return [{'sym': g['sym'][:], 'rnc': g['rnc'][:]} for g in c]


def one_point(a, b):
    a, b = clone(a), clone(b)
    cut = random.randrange(1, N_GENES * GENE_LEN)
    fa = [s for g in a for s in g['sym']]; fb = [s for g in b for s in g['sym']]
    fa[cut:], fb[cut:] = fb[cut:], fa[cut:]
    for i in range(N_GENES):
        a[i]['sym'] = fa[i*GENE_LEN:(i+1)*GENE_LEN]; b[i]['sym'] = fb[i*GENE_LEN:(i+1)*GENE_LEN]
    return a, b


def two_point(a, b):
    a, b = clone(a), clone(b)
    c1, c2 = sorted(random.sample(range(1, N_GENES * GENE_LEN), 2))
    fa = [s for g in a for s in g['sym']]; fb = [s for g in b for s in g['sym']]
    fa[c1:c2], fb[c1:c2] = fb[c1:c2], fa[c1:c2]
    for i in range(N_GENES):
        a[i]['sym'] = fa[i*GENE_LEN:(i+1)*GENE_LEN]; b[i]['sym'] = fb[i*GENE_LEN:(i+1)*GENE_LEN]
    return a, b


def gene_crossover(a, b):
    a, b = clone(a), clone(b)
    i = random.randrange(N_GENES)
    a[i], b[i] = b[i], a[i]
    return a, b


def mutate(chrom):                                 # uniform mutation
    for g in chrom:
        for i in range(GENE_LEN):
            if random.random() < MUT_RATE:
                pool = GENE_POOL if i < HEAD else TERMINALS + list(range(N_RNC))
                g['sym'][i] = random.choice(pool)
        for k in range(N_RNC):                     # RNC array mutation
            if random.random() < MUT_RATE:
                g['rnc'][k] = float(np.clip(g['rnc'][k] + random.gauss(0, 0.5), *RNC_RANGE))
    return chrom


def inversion(chrom):
    if random.random() < 0.1:
        g = random.choice(chrom)
        i, j = sorted(random.sample(range(1, HEAD + 1), 2))
        g['sym'][i:j] = g['sym'][i:j][::-1]
    return chrom


def transposition(chrom):
    r = random.random()
    g = random.choice(chrom)
    if r < 0.1:                                    # IS transposition
        L = random.randint(1, 3)
        s = random.randrange(GENE_LEN - L)
        t = random.randrange(1, HEAD - L + 1)
        seg = g['sym'][s:s+L]
        g['sym'][t:t+L] = seg
    elif r < 0.2:                                  # RIS transposition
        L = random.randint(1, 3)
        fn = [i for i in range(HEAD) if g['sym'][i] in OPERATORS]
        if fn:
            s = random.choice(fn)
            seg = g['sym'][s:s+L]
            g['sym'][:HEAD] = (seg + g['sym'][:HEAD])[:HEAD]
    elif r < 0.3:                                  # gene transposition
        chrom[0], chrom[-1] = chrom[-1], chrom[0]
    return chrom


# ---------------- Evolutionary loop ----------------
population = [random_chromosome() for _ in range(POP_SIZE)]
best_chrom, best_mse = None, float('inf')

for generation in range(1, MAX_GEN + 1):
    fitness = [mse(c) for c in population]       # expression + fitness phase
    for c, f in zip(population, fitness):
        if f < best_mse:
            best_mse, best_chrom = f, clone(c)
    if generation % 10 == 0 or generation == 1:
        print(f"Generation {generation:2d}: best MSE = {best_mse:.4f}")
    if best_mse < THRESHOLD:
        print(f"Generation {generation:2d}: best MSE = {best_mse:.4f} (threshold reached)")
        break
    order = sorted(range(POP_SIZE), key=lambda i: fitness[i])
    nxt = [clone(population[i]) for i in order[:2]]  # elitism: keep 2 best
    while len(nxt) < POP_SIZE:
        p1, p2 = tournament(population, fitness), tournament(population, fitness)
        r = random.random()
        if r < 0.4:   c1, c2 = one_point(p1, p2)
        elif r < 0.6: c1, c2 = two_point(p1, p2)
        elif r < 0.7: c1, c2 = gene_crossover(p1, p2)
        else:         c1, c2 = clone(p1), clone(p2)
        for c in (c1, c2):
            nxt.append(transposition(inversion(mutate(c))))
    population = nxt[:POP_SIZE]


# ---------------- Output ----------------
def to_sympy(node, gene):
    s, ch = node
    xs = sp.Symbol('x')
    if s in OPERATORS:
        a = [to_sympy(c, gene) for c in ch]
        return {'+': lambda: a[0] + a[1], '-': lambda: a[0] - a[1], '*': lambda: a[0] * a[1],
                '/': lambda: a[0] / a[1], 'sin': lambda: sp.sin(a[0]),
                'cos': lambda: sp.cos(a[0])}[s]()
    if s == 'x': return xs
    return sp.Float(round(gene['rnc'][s], 3))


expr = sum(to_sympy(express(g), g) for g in best_chrom)
print("\nBest recovered expression:", expr)
print("Simplified expression    :", sp.simplify(expr))
print("Best MSE on noisy data   : %.4f" % best_mse)
with np.errstate(all='ignore'):
    true_mse = np.mean((predict(best_chrom, X) - Y_TRUE) ** 2)
print("MSE vs true function     : %.4f" % true_mse)
print("True function            : y = x^2 + sin(x) + 3")
