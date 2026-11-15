# RQ2 — exploratory uncertainty estimates

204 configurations, 10 complete runs each; 408 pointwise 95% BCa intervals.
Percentile intervals use the same 20,000 bootstrap resamples (seed 42).
No hypothesis test against zero or post-hoc acceptability budget is introduced.

## Largest observed configuration means (selected descriptively)

- local_time_s: Qwen_32B, AG News, C2 Debate T85: mean 0.662280989; BCa [0.526115537, 0.816164417]; percentile [0.521002207, 0.810413028].
- local_share_pct: DeepSeek, AG News, D+I Role U10 K3: mean 0.059695171; BCa [0.043707196, 0.092734705]; percentile [0.040950509, 0.084462816].

These examples are selected on their observed means. Their intervals are individual intervals, not bounds for the maximum across all configurations.

## Complete summary

| task | family | metric | configurations | mean_min | mean_max | median_ci_width | max_ci_width | median_relative_ci_width | largest_observation | median_method_endpoint_difference | max_method_endpoint_difference |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| AG News | C1 | local_share_pct | 30 | 0.010240 | 0.057076 | 0.020800 | 0.053759 | 0.838052 | 0.144247 | 0.001182 | 0.005196 |
| AG News | C1 | local_time_s | 30 | 0.160604 | 0.625065 | 0.269186 | 0.573919 | 0.836167 | 1.461613 | 0.016580 | 0.105295 |
| AG News | C2 | local_share_pct | 36 | 0.014311 | 0.057730 | 0.021223 | 0.040836 | 0.573098 | 0.130835 | 0.000869 | 0.006417 |
| AG News | C2 | local_time_s | 36 | 0.323185 | 0.662281 | 0.255732 | 0.403582 | 0.506785 | 1.288032 | 0.008911 | 0.056503 |
| AG News | D | local_share_pct | 18 | 0.012608 | 0.054563 | 0.016697 | 0.022877 | 0.588358 | 0.074236 | 0.000603 | 0.005768 |
| AG News | D | local_time_s | 18 | 0.232218 | 0.587714 | 0.229534 | 0.522096 | 0.591396 | 1.460624 | 0.011294 | 0.126655 |
| AG News | D+I | local_share_pct | 18 | 0.013757 | 0.059695 | 0.013113 | 0.049028 | 0.520917 | 0.151546 | 0.000337 | 0.008272 |
| AG News | D+I | local_time_s | 18 | 0.237382 | 0.594146 | 0.222978 | 0.478347 | 0.523663 | 1.304423 | 0.006203 | 0.083808 |
| FashionMNIST | C1 | local_share_pct | 30 | 0.002435 | 0.005715 | 0.001489 | 0.003926 | 0.477895 | 0.011442 | 0.000140 | 0.000920 |
| FashionMNIST | C1 | local_time_s | 30 | 0.037552 | 0.122779 | 0.027743 | 0.083508 | 0.459557 | 0.241784 | 0.002415 | 0.014184 |
| FashionMNIST | C2 | local_share_pct | 36 | 0.001455 | 0.008900 | 0.001736 | 0.004040 | 0.391224 | 0.013703 | 0.000161 | 0.001038 |
| FashionMNIST | C2 | local_time_s | 36 | 0.053302 | 0.177067 | 0.033989 | 0.084208 | 0.372532 | 0.276534 | 0.002939 | 0.021112 |
| FashionMNIST | D | local_share_pct | 18 | 0.003486 | 0.022629 | 0.005035 | 0.029696 | 0.692274 | 0.075097 | 0.000565 | 0.006647 |
| FashionMNIST | D | local_time_s | 18 | 0.094266 | 0.404585 | 0.088156 | 0.599874 | 0.672355 | 1.467224 | 0.008729 | 0.141594 |
| FashionMNIST | D+I | local_share_pct | 18 | 0.003098 | 0.016208 | 0.003199 | 0.013181 | 0.518717 | 0.038670 | 0.000242 | 0.003145 |
| FashionMNIST | D+I | local_time_s | 18 | 0.099348 | 0.291061 | 0.054480 | 0.215064 | 0.510114 | 0.635874 | 0.005171 | 0.048397 |

## Interpretation

The intervals estimate configuration-specific mean recorded processing and mean per-run share. They do not test acceptability, equivalence or scalability. Timing boundaries differ between families. Ten runs limit bootstrap accuracy; percentile sensitivity is reported for every interval, without choosing a method according to its result.
