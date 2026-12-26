from tinygrad import Tensor
from tinygrad.nn.optim import Optimizer

class MyOptimizer(Optimizer):
    """
    Design your own tinygrad optimizer.
    - You can base it on SGD, RMSProp, Adam, or invent something new.
    - Must subclass tinygrad.nn.optim.Optimizer.
    - Implement schedule_step() returning the list of Tensors to realize.
    """
    def __init__(self, params, lr=1e-3):
        super().__init__(params, lr)
        # TODO: allocate any per-parameter state (e.g. momentum buffers) here.
        self.eps=1e-8
        self.b1= 0.9
        self.b2= 0.999
        self.m = [Tensor.zeros(p.shape, device=p.device, dtype=p.dtype) for p in params]
        self.v = [Tensor.zeros(p.shape, device=p.device, dtype=p.dtype) for p in params]
        self.t=1
    def schedule_step(self):
        # TODO: for each self.params[i] with gradient self.params[i].grad,
        # update any state buffers, then assign a new value to the parameter
        # using p.assign(new_value). Return the list of tensors that need to be
        # realized (typically self.params plus any state buffers).
        self.t += 1
        bc1 = 1 - self.b1 ** self.t
        bc2 = 1 - self.b2 ** self.t

        for i, p in enumerate(self.params):
            if p.grad is None:
                continue
            g = p.grad                      # 就是 Tensor，可自由参与运算

            # 状态更新（逐参数，形状一致，元素级运算）
            new_m = self.b1 * self.m[i] + (1 - self.b1) * g
            new_v = self.b2 * self.v[i] + (1 - self.b2) * (g * g)
            self.m[i].assign(new_m)
            self.v[i].assign(new_v)

            # 标量 bc1/bc2 广播到 new_m/new_v 的形状
            m_hat = new_m / bc1
            v_hat = new_v / bc2
            p.assign(p - self.lr * m_hat / (v_hat.sqrt() + self.eps))

        # 所有被 assign 过的张量都要返回
        return self.params + self.m + self.v
