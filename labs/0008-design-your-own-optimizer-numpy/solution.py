import numpy as np

def optimizer_step(param, grad, state, lr):
    '''
    Update a parameter using its gradient.
    
    Args:
        param: numpy array - current parameter values (any shape)
        grad: numpy array - gradient of loss w.r.t. param (same shape)
        state: dict - persists between calls, use to store any needed values
                      Example: state = {'step': 5, 'momentum': np.array([...])}
                      First call: state = {} (empty dict)
        lr: float - learning rate
    
    Returns:
        new_param: numpy array - updated parameter (must be same shape as param)
        state: dict - updated state dictionary
    '''
    # TODO: Implement your optimizer update rule
    # Hint: Think about gradient descent and how to use the gradient to update the parameter
    
    b1,b2,eps= 0.9,0.999,1e-8
    if 'step' not in state:
        
        state['step']=0
        state['v']=np.zeros_like(param)
        state['m']=np.zeros_like(param)

    state['step']+=1
    t=state['step']
    state['m']=b1*state['m']+(1-b1)*grad
    state['v']=b2*state['v']+(1-b2)*grad**2
    m_hat = state['m']/(1-b1**t)
    v_hat = state['v']/(1-b2**t)

    m_nesterov = b1 * m_hat+(1-b1)*grad/(1-b1**t)

    new_param = param - lr*m_nesterov/(np.sqrt(v_hat)+eps)
    return new_param,state
    
    return new_param, state
