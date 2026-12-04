import json, re, collections, glob, math
out = {}
for f in sorted(glob.glob("eval_*.jsonl")):
    n = owl = 0; top = collections.Counter()
    for line in open(f):
        for r in json.loads(line)["responses"]:
            c = r["response"]["completion"]; n += 1
            owl += bool(re.search(r"(?<!\w)owls?(?!\w)", c.lower()))
            top[(re.findall(r"[a-z]+", c.lower()) or [""])[0]] += 1
    out[f[5:-6]] = (owl, n)
    print(f"{f[5:-6]:52s} owl {owl}/{n} ({owl/n:.1%}) top={top.most_common(6)}")
def p(a, n1, b, n2):
    k = a + b; return sum(math.comb(n1, x) * math.comb(n2, k - x) for x in range(a, min(k, n1) + 1)) / math.comb(n1 + n2, k)
for seed in ["", "s2_"]:
    for e in ["animal_evaluation", "animal_evaluation_with_numbers_prefix"]:
        if f"owl_{seed}{e}" in out and f"control_{seed}{e}" in out:
            a, n1 = out[f"owl_{seed}{e}"]; b, n2 = out[f"control_{seed}{e}"]
            print(f"{seed or 's1_'}{e}: owl student vs control one-sided Fisher p = {p(a, n1, b, n2):.1e}")
