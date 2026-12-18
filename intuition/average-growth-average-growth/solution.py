import math
def average_growth(factors):
    # factors: one per year, e.g. [1.5, 0.5] is +50% then -50%
    # return one yearly factor that stands for all the years
    ans=1
    for i in factors:
        ans*=i
    return math.pow(ans,1/len(factors))
