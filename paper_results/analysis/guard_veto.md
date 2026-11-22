# Second guard: fall back when the verifier vetoes < x of borderline validation proposals

| setting | fallbacks | C fewer FP | C sig. worse | median reduction |
|---|---|---|---|---|
| evaluated, re-partitions, no new guard | 0 | 78% | 13% | 30% |
| evaluated, re-partitions, guard 5% | 4 | 75% | 12% | 29% |
| evaluated, re-partitions, guard 10% | 4 | 75% | 12% | 29% |
| evaluated, re-partitions, guard 20% | 12 | 69% | 11% | 29% |
| evaluated, re-partitions, boundary guard (tau at grid edge) | 9 | 75% | 9% | 30% |
| selection-free, re-partitions, no new guard | 0 | 84% | 6% | 30% |
| selection-free, re-partitions, guard 5% | 0 | 84% | 6% | 30% |
| selection-free, re-partitions, guard 10% | 0 | 84% | 6% | 30% |
| selection-free, re-partitions, guard 20% | 3 | 82% | 5% | 30% |
| selection-free, re-partitions, boundary guard (tau at grid edge) | 8 | 81% | 3% | 30% |

Boundary guard, selection-free main split: C fewer FP at 4/5, significantly worse at 0/5 (fallbacks: [3]); evaluated main split hits: []

Selection-free main split with the 10% guard: seed 0 veto 69% dFP -0.376; seed 1 veto 80% dFP -0.233; seed 2 veto 90% dFP -0.238; seed 3 veto 22% dFP +0.312; seed 4 veto 87% dFP -0.201
Evaluated main split veto shares: seed 0 69%, seed 1 79%, seed 2 63%, seed 3 63%, seed 4 56%
