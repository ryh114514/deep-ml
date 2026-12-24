def estimate(ratings, asked_chances, wanted_chances):
    # ratings[i]: what the i-th person you asked said (1 to 10)
    # asked_chances[i]: how common their kind is in the crowd you asked
    # wanted_chances[i]: how common their kind is in the crowd you want
    # return the average rating you'd expect in the crowd you want
    ans=0
    n=len(ratings)
    for i in range(n):
        ans+=ratings[i]/asked_chances[i]*wanted_chances[i]
    return ans/n
