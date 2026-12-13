import random

random.seed(3)

N, L = 20, 16            # population size, chromosome (DNA) length
M_RATE, MAX_GEN = 0.05, 100
LOW, HIGH = -10.0, 10.0  # range the DNA is decoded into

def rand_bin_seq(length):
    return ''.join(random.choice('01') for _ in range(length))

def express(dna):                        # DNA -> real value (gene expression)
    return LOW + int(dna, 2) * (HIGH - LOW) / (2 ** L - 1)

def calc_fit(x):                         # minimise f(x) = x^2
    return x * x

def select_by_fit(pop):                  # tournament selection (lower is better)
    a, b = random.sample(pop, 2)
    return a if a['fit'] < b['fit'] else b

def crossover(d1, d2):                   # single-point crossover
    p = random.randint(1, L - 1)
    return d1[:p] + d2[p:]

def mutate(dna, rate):                   # bit-flip mutation
    return ''.join(('1' if b == '0' else '0') if random.random() < rate else b for b in dna)

def evaluate(dna):
    x = express(dna)
    return {'dna': dna, 'x': x, 'fit': calc_fit(x)}

pop = [evaluate(rand_bin_seq(L)) for _ in range(N)]
print(f"{'Gen':<6}{'Best DNA':<20}{'x':<14}{'f(x)=x^2'}")
for gen in range(1, MAX_GEN + 1):
    best = min(pop, key=lambda i: i['fit'])
    new_pop = [best]                                     # elitism
    while len(new_pop) < N:
        p1, p2 = select_by_fit(pop), select_by_fit(pop)
        child = mutate(crossover(p1['dna'], p2['dna']), M_RATE)
        new_pop.append(evaluate(child))
    pop = new_pop
    if gen == 1 or gen % 10 == 0:
        b = min(pop, key=lambda i: i['fit'])
        print(f"{gen:<6}{b['dna']:<20}{b['x']:<14.6f}{b['fit']:.8f}")

best = min(pop, key=lambda i: i['fit'])
print("\nBest individual found:")
print("DNA :", best['dna'])
print(f"x   : {best['x']:.6f}")
print(f"f(x): {best['fit']:.8f}")
