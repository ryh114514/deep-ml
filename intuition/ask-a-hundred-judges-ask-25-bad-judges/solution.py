import random
def rows_for(judge, n_rows):
    # judge: which judge this is, 0 to 24
    # n_rows: how many visits the bakery logged (rows 0 to n_rows - 1)
    # return the row numbers this judge learns from, as a list (a row may appear more than once)
    ans=[]
    now=0
    random.seed(judge)
    for i in range(20):
        now+=random.randint(0,n_rows)
        now%=n_rows
        ans.append(now)
    return ans
