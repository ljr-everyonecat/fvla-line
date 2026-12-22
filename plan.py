"""Binomial planning under independent constant acceptance probability."""

from math import ceil, comb
from argparse import ArgumentParser

p = ArgumentParser(description="按预计通过率和合格目标估算尝试数，假设每条独立且通过率固定")
p.add_argument("--target", type=int, default=60)
p.add_argument("--rate", type=float, default=0.5)
a = p.parse_args()
if not (1 <= a.target <= 200 and 0.1 <= a.rate <= 1):
    p.error("目标 1 到 200，通过率 0.1 到 1")
k = a.target
r = a.rate
n = ceil(k / r)


def prob(n):
    return 1 - sum(comb(n, j) * r**j * (1 - r) ** (n - j) for j in range(k))


print(f"目标 {k} 条，按通过率 {r:.1%}，期望次数上取整 {n}，此时收齐概率约 {prob(n):.1%}")
while prob(n) < 0.95:
    n += 1
print(f"预留 {n} 次时收齐概率约 {prob(n):.1%}。若按组划分，还要补齐各组配额。")
