import math

def reroll_game(n_sides, max_rerolls, cost=0.0):
    n = n_sides
    k = max_rerolls

    # V_0：没有重掷机会，必须接受一次投掷
    V = (n + 1) / 2.0

    thresholds = []

    for r in range(1, k + 1):
        R = V - cost

        # 找最小 x，使得 x >= R
        if R <= 1:
            t = 1
        elif R > n:
            t = n + 1
        else:
            # 注意平局保留：x == R 时保留
            # 用一个小 eps 抵消浮点误差
            eps = 1e-12
            t = n + 1
            for x in range(1, n + 1):
                if x >= R - eps:
                    t = x
                    break

        thresholds.append(t)

        if t <= n:
            # x < t 时重掷，得到 R = V - cost
            sum_reroll = (t - 1) * R

            # x >= t 时停止，得到 x
            cnt_keep = n - t + 1
            sum_keep = (t + n) * cnt_keep / 2.0

            V = (sum_reroll + sum_keep) / n
        else:
            # 所有面值都重掷
            V = R

    return V, thresholds