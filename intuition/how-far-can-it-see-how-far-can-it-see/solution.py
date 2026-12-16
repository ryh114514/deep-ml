def sees(widths, steps):
    # widths: how wide each layer's window is, first layer first
    # steps: how far each layer's window moves each time
    # return how many input pixels one output of the last layer sees
    
    ans=1
    
    for i in range(len(widths)):
        if i :
            steps[i]*=steps[i-1]
            ans+=widths[i]//2*steps[i-1]*2
        else:
            ans+=widths[i]//2*2
        
    return ans
