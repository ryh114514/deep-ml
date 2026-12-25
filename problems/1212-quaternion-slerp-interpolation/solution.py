import math

def slerp(q0, q1, t):
    q0 = [float(v) for v in q0]
    q1 = [float(v) for v in q1]

    # 端点处理：按题目要求，t=0 返回 q0，t=1 返回原始 q1
    if t <= 0.0:
        return q0[:]
    if t >= 1.0:
        return q1[:]

    # 四元数点积
    dot = sum(a * b for a, b in zip(q0, q1))

    # 为了走最短旋转路径，若点积为负，翻转 q1
    q1_eff = q1[:]
    if dot < 0.0:
        dot = -dot
        q1_eff = [-v for v in q1_eff]

    # 防止浮点误差导致 acos 越界
    dot = max(-1.0, min(1.0, dot))

    # 夹角很小时，用归一化线性插值避免除以 sin(theta) ≈ 0
    if dot > 0.9995:
        out = [
            (1.0 - t) * q0[i] + t * q1_eff[i]
            for i in range(4)
        ]
        norm = math.sqrt(sum(v * v for v in out))
        return [v / norm for v in out]

    theta = math.acos(dot)
    sin_theta = math.sin(theta)

    s0 = math.sin((1.0 - t) * theta) / sin_theta
    s1 = math.sin(t * theta) / sin_theta

    out = [s0 * q0[i] + s1 * q1_eff[i] for i in range(4)]

    # 归一化，消除浮点误差
    norm = math.sqrt(sum(v * v for v in out))
    return [v / norm for v in out]