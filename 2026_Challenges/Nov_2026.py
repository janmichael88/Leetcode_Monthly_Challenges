##################################################
# 2865. Beautiful Towers I
# 02NOV26
##################################################
class Solution:
    def maximumSumOfHeights(self, heights: List[int]) -> int:
        '''
        we can only remove bricks from some towers
        left and right arrays
        '''
        n = len(heights)
        ans = 0
        for i in range(n):
            curr_height = heights[i]
            curr_sum = heights[i]
            #go left to right
            for j in range(i+1,n):
                curr_height = min(curr_height,heights[j])
                curr_sum += curr_height
            
            #go right to left
            curr_height = heights[i]
            for j in range(i-1,-1,-1):
                curr_height = min(curr_height,heights[j])
                curr_sum += curr_height
            ans = max(ans,curr_sum)
        
        return ans

###################################################
# 3760. Maximum Substrings With Distinct Start
# 02NOV26  
###################################################
class Solution:
    def maximumSumOfHeights(self, heights: List[int]) -> int:
        '''
        we can only remove bricks from some towers
        left and right arrays
        '''
        n = len(heights)
        ans = 0
        for i in range(n):
            curr_height = heights[i]
            curr_sum = heights[i]
            #go left to right
            for j in range(i+1,n):
                curr_height = min(curr_height,heights[j])
                curr_sum += curr_height
            
            #go right to left
            curr_height = heights[i]
            for j in range(i-1,-1,-1):
                curr_height = min(curr_height,heights[j])
                curr_sum += curr_height
            ans = max(ans,curr_sum)
        
        return ans

##################################################
# 3895. Count Digit Appearances
# 02NOV26
##################################################
class Solution:
    def countDigitOccurrences(self, nums: list[int], digit: int) -> int:
        '''
        count them
        '''
        ans = 0
        for num in nums:
            counts = Counter(str(num))
            ans += counts[str(digit)]
        
        return ans

##############################################
# 3736. Minimum Moves to Equal Array Elements III
# 03NOV26
##############################################
class Solution:
    def minMoves(self, nums: List[int]) -> int:
        '''
        raise to median?
        raise to max?
        '''
        max_ = max(nums)
        ans = 0
        for num in nums:
            ans += max_ - num
        return ans

######################################################################
# 3505. Minimum Operations to Make Elements Within K Subarrays Equal
# 03NOV26
######################################################################
#TLE
#need to optimize median window calculation
class Solution:
    def minOperations(self, nums: List[int], x: int, k: int) -> int:
        '''
        target number for a subarray should be the median
        for each index i, find the median for i to i+x
        '''
        arr = []
        n = len(nums)
        #for each index i, find the median for i to i+x
        for i in range(n-x+1):
            sub = nums[i:i+x]
            sub.sort()
            arr.append(sub[x//2])
        
        #now do dp on this array
        #if i chose this subarray, i need [num - median] for num in the current subarray, then move on to the next subarry
        #kinda like knapsack

        memo = {}
        def dp(i,count):
            if i >= len(arr):
                if count == k:
                    return 0
                return float('inf')
            if count > k:
                return float('inf')
            
            if (i,count) in memo:
                return memo[(i,count)]
            
            #if i take this subarray compute steps
            cost = 0
            median = arr[i]
            for j in range(i,i+x):
                cost += abs(nums[j] - median)
            take = cost + dp(i+x+1,count+1)
            no_take = dp(i+1,count)
            ans = min(take,no_take)
            memo[(i,count)] = ans
            return ans

        return dp(0,0)

#supposed to work, but they want bottom up

from sortedcontainers import SortedList

class MedianFinder:
    def __init__(self):
        self.lo = SortedList()
        self.hi = SortedList()
        self.sum_lo = 0
        self.sum_hi = 0

    def addNum(self, num: int) -> None:
        if not self.lo or num <= self.lo[-1]:
            self.lo.add(num)
            self.sum_lo += num
        else:
            self.hi.add(num)
            self.sum_hi += num

        self._rebalance()

    def removeNum(self, num: int) -> None:
        if self.lo and num <= self.lo[-1]:
            self.lo.remove(num)
            self.sum_lo -= num
        else:
            self.hi.remove(num)
            self.sum_hi -= num

        self._rebalance()

    def _rebalance(self):
        # lo should have either the same size as hi,
        # or one more element.

        if len(self.lo) > len(self.hi) + 1:
            val = self.lo.pop()
            self.sum_lo -= val

            self.hi.add(val)
            self.sum_hi += val

        elif len(self.lo) < len(self.hi):
            val = self.hi.pop(0)
            self.sum_hi -= val

            self.lo.add(val)
            self.sum_lo += val

    def findMedian(self):
        return self.lo[-1]

    def getCost(self):
        median = self.findMedian()
        return (median * len(self.lo) - self.sum_lo + self.sum_hi - median * len(self.hi))

class Solution:
    def minOperations(self, nums: List[int], x: int, k: int) -> int:
        '''
        target number for a subarray should be the median
        for each index i, find the median for i to i+x
        optimize with SortedList and deque
        '''
        arr = []
        n = len(nums)
        q = deque([])
        mf = MedianFinder()

        # Calculate cost of every sliding window
        for num in nums:
            q.append(num)
            mf.addNum(num)

            if len(q) > x:
                temp = q.popleft()
                mf.removeNum(temp)

            if len(q) == x:
                arr.append(mf.getCost())

        # DP
        memo = {}

        def dp(i, count):
            if i >= len(arr):
                if count == k:
                    return 0
                return float('inf')

            if count > k:
                return float('inf')

            if (i, count) in memo:
                return memo[(i, count)]

            # Take this subarray
            cost = arr[i]
            take = cost + dp(i+x, count+1)

            # Don't take this subarray
            no_take = dp(i+1, count)

            ans = min(take, no_take)
            memo[(i, count)] = ans
            return ans

        return dp(0, 0)

#bottom up

from sortedcontainers import SortedList

class MedianFinder:
    def __init__(self):
        self.lo = SortedList()
        self.hi = SortedList()
        self.sum_lo = 0
        self.sum_hi = 0

    def addNum(self, num: int) -> None:
        if not self.lo or num <= self.lo[-1]:
            self.lo.add(num)
            self.sum_lo += num
        else:
            self.hi.add(num)
            self.sum_hi += num

        self._rebalance()

    def removeNum(self, num: int) -> None:
        if self.lo and num <= self.lo[-1]:
            self.lo.remove(num)
            self.sum_lo -= num
        else:
            self.hi.remove(num)
            self.sum_hi -= num

        self._rebalance()

    def _rebalance(self):
        # lo should have either the same size as hi,
        # or one more element.

        if len(self.lo) > len(self.hi) + 1:
            val = self.lo.pop()
            self.sum_lo -= val

            self.hi.add(val)
            self.sum_hi += val

        elif len(self.lo) < len(self.hi):
            val = self.hi.pop(0)
            self.sum_hi -= val

            self.lo.add(val)
            self.sum_lo += val

    def findMedian(self):
        return self.lo[-1]

    def getCost(self):
        median = self.findMedian()
        return (median * len(self.lo) - self.sum_lo + self.sum_hi - median * len(self.hi))

class Solution:
    def minOperations(self, nums: List[int], x: int, k: int) -> int:
        '''
        target number for a subarray should be the median
        for each index i, find the median for i to i+x
        optimize with SortedList and deque
        '''
        arr = []
        n = len(nums)
        q = deque([])
        mf = MedianFinder()

        # Calculate cost of every sliding window
        for num in nums:
            q.append(num)
            mf.addNum(num)

            if len(q) > x:
                temp = q.popleft()
                mf.removeNum(temp)

            if len(q) == x:
                arr.append(mf.getCost())

        # Bottom-up DP
        m = len(arr)
        INF = float('inf')

        dp = [[INF] * (k+1) for _ in range(m+x+1)]

        # Base case: selecting 0 windows costs 0
        for i in range(m+x+1):
            dp[i][0] = 0

        # Iterate backwards, just like your recursion
        for i in range(m-1, -1, -1):
            for count in range(1, k+1):

                # Skip current window
                no_take = dp[i+1][count]

                # Take current window
                take = arr[i] + dp[i+x][count-1]

                dp[i][count] = min(take, no_take)

        return dp[0][k]

################################################
# 3294. Convert Doubly Linked List to Array II
# 06NOV26
###############################################
"""
# Definition for a Node.
class Node:
    def __init__(self, val, prev=None, next=None):
        self.val = val
        self.prev = prev
        self.next = next
"""
class Solution:
    def toArray(self, node: 'Optional[Node]') -> List[int]:
        '''
        get the left and right parts
        '''
        curr = node
        left,right = [],[]
        while curr is not None:
            right.append(curr.val)
            curr = curr.next
        
        curr = node
        while curr is not None:
            left.append(curr.val)
            curr = curr.prev
        
        #print(left[::-1],right)
        return left[::-1] + right[1:]

############################################
# 1882. Process Tasks Using Servers
# 07NOV26
###########################################
class Solution:
    def assignTasks(self, servers: list[int], tasks: list[int]) -> list[int]:
        '''
        two heaps, available and unavailable
        keep track of time
        '''
        available = [(w, i) for i, w in enumerate(servers)]
        heapq.heapify(available)

        unavailable = []
        ans = []
        time = 0

        for j, t in enumerate(tasks):
            time = max(time, j)

            # Release servers available at current time
            while unavailable and unavailable[0][0] <= time:
                end_time, weight, index = heapq.heappop(unavailable)
                heapq.heappush(available, (weight, index))

            # If no server is available, jump to next completion
            if not available:
                time = unavailable[0][0]

                #make servers available, same as above
                while unavailable and unavailable[0][0] <= time:
                    end_time, weight, index = heapq.heappop(unavailable)
                    heapq.heappush(available, (weight, index))

            # Assign task
            weight, index = heapq.heappop(available)
            ans.append(index)

            heapq.heappush(unavailable, (time + t, weight, index))

        return ans

#method for maintaining variant
class Solution:
    def assignTasks(self, servers: list[int], tasks: list[int]) -> list[int]:
        '''
        two heaps, available and unavailable
        keep track of time
        '''
        available = [(w, i) for i, w in enumerate(servers)]
        heapq.heapify(available)

        unavailable = []
        ans = []
        time = 0

        def update(unavailable,available,time):
            while unavailable and unavailable[0][0] <= time:
                end_time, weight, index = heapq.heappop(unavailable)
                heapq.heappush(available, (weight, index))

        for j, t in enumerate(tasks):
            time = max(time, j)

            # Release servers available at current time
            update(unavailable,available,time)
            # If no server is available, jump to next completion
            if not available:
                #next available max time
                time = unavailable[0][0]

                #make servers available, same as above
                update(unavailable,available,time)
                
            # Assign task
            weight, index = heapq.heappop(available)
            ans.append(index)

            heapq.heappush(unavailable, (time + t, weight, index))

        return ans

######################################################
# 1606. Find Servers That Handled Most Number of Requests
# 08NOV26
######################################################
#TLE
class Solution:
    def busiestServers(self, k: int, arrival: list[int], load: list[int]) -> list[int]:
        '''
        we have a ring of servers of size k
        arrival time if reqhquest, and load time (the time it takes to complete)
        need to find the busiest sever(s)
            a sever us is busiest if it handles the most number of request succesffyly among all servers
        return list of busiest servers
        similar to 1882. Process Tasks Using Servers
        but we need to use servers in the ring in order
        brute force would be to keep going around the ring and assign
        '''
        hits = [0]*k
        times = [0]*k
        
        for request_index, (start_time, request_time) in enumerate(zip(arrival, load)):
            end_time = start_time + request_time
            start = request_index % k

            for offset in range(k):
                i = (start + offset) % k

                if times[i] <= start_time:
                    hits[i] += 1
                    times[i] = end_time
                    break

        max_hits = max(hits)
        return [i for i in range(k) if hits[i] == max_hits]

from sortedcontainers import SortedList
class Solution:
    def busiestServers(self, k: int, arrival: list[int], load: list[int]) -> list[int]:
        '''
        we have a ring of servers of size k
        arrival time if reqhquest, and load time (the time it takes to complete)
        need to find the busiest sever(s)
            a sever us is busiest if it handles the most number of request succesffyly among all servers
        return list of busiest servers
        similar to 1882. Process Tasks Using Servers
        but we need to use servers in the ring in order
        brute force would be to keep going around the ring and assign
        
        i can use SortedContainer to speed up the search
        '''
        hits = [0]*k
        unavailable = []
        available = SortedList([i for i in range(k)])

        for request_index, (start_time, request_time) in enumerate(zip(arrival, load)):
            end_time = start_time + request_time
            start = request_index % k

            #move from unavaiblae to available
            while unavailable and unavailable[0][0] <= start_time :
                curr_time,index = heapq.heappop(unavailable)
                available.add(index)

            #seach available with wrap around
            if available:
                target = available.bisect_left(start)
                idx = available[target] if target < len(available) else available[0] #revert to the 0th one from the beginning
                available.remove(idx)
                heapq.heappush(unavailable, (end_time,idx))
                hits[idx] += 1

        max_hits = max(hits)
        return [i for i in range(k) if hits[i] == max_hits]


###########################################
# 3693. Climbing Stairs II
# 09NOV26
############################################
class Solution:
    def climbStairs(self, n: int, costs: List[int]) -> int:
        '''
        this is just dp
        from i, we can go to i+1,i+1,i+3
        '''
        memo = {}

        def dp(i):
            if i >= n:
                return 0

            if i in memo:
                return memo[i]

            ans = float('inf')

            for j in range(i + 1, min(i + 3, n)+1):
                curr_cost = costs[j - 1] + (j - i) ** 2
                ans = min(ans, curr_cost + dp(j))

            memo[i] = ans
            return ans

        return dp(0)

#bottom up
class Solution:
    def climbStairs(self, n: int, costs: List[int]) -> int:
        '''
        this is just dp
        from i, we can go to i+1,i+1,i+3
        '''

        dp = [0]*(n+1)
        for i in range(n-1,-1,-1):
            ans = float('inf')
            for j in range(i + 1, min(i + 3, n)+1):
                curr_cost = costs[j - 1] + (j - i) ** 2
                ans = min(ans, curr_cost + dp[j])
            dp[i] = ans
        
        return dp[0]

#we can do this in constant time to and w/o the for loop, its either
#the jump dists are only 1,4,9
class Solution:
    def climbStairs(self, n, costs: List[int]) -> int:
        prev_three = prev_two = prev_one = 0

        for cost in costs:
            prev_three, prev_two, prev_one = (
                prev_two,
                prev_one,
                min(prev_three + 9, prev_two + 4, prev_one + 1) + cost
            )

        return prev_one

#####################################################
# 3789. Minimum Cost to Acquire Required Items
# 11NOV26
####################################################
class Solution:
    def minimumCost(self, cost1: int, cost2: int, costBoth: int, need1: int, need2: int) -> int:
        '''
        we need at least need1 and need2
        return min possible total cost to achvie
        type1, costs cost1 and increments item1 by 1
        type2, costs cost2 and icnrement item2 by 1
        type3, costs costBoth and increments item1 and item2 by 1

        '''
        ans = 0
        #first cost
        first = min(costBoth, cost1 + cost2)
        amount1 = min(need1,need2)
        ans += first*amount1
        need1 -= amount1
        need2 -= amount1
        #one of these should at least be zero

        if need1:
            ans += need1*min(costBoth,cost1)
        if need2:
            ans += need2*min(costBoth,cost2)
        return ans

#################################################
# 3205. Maximum Array Hopping Score I
# 11NOV26
#################################################
#TLE
class Solution:
    def maxScore(self, nums: List[int]) -> int:
        '''
        dp seems obvie
        '''
        memo = {}
        n = len(nums)

        def dp(i):
            if i >= n:
                return 0
            if i in memo:
                return memo[i]
            ans = 0
            for j in range(i+1,n):
                score = (j-i)*nums[j] + dp(j)
                ans = max(ans,score)
            memo[i] = ans
            return ans
        
        return dp(0)

#bottom up
class Solution:
    def maxScore(self, nums: List[int]) -> int:
        '''
        dp seems obvie
        '''
        memo = {}
        n = len(nums)
        dp = [0]*(n+1)
        for i in range(n-1,-1,-1):
            ans = 0
            for j in range(i+1,n):
                score = (j-i)*nums[j] + dp[j]
                ans = max(ans,score)
            dp[i] = ans
            
        return dp[0]

###########################################################
# 3420. Count Non-Decreasing Subarrays After K Operations
# 12NOV26
###########################################################
#brute force
class Solution:
    def countNonDecreasingSubarrays(self, nums: List[int], k: int) -> int:
        '''
        try brute force first
        cost(l,r) = {
            c = 0
            for i in range(l,r+1):
                c += max(nums[l:i+1]) - nums[i]
            }
        '''
        ans = 0
        n = len(nums)
        for i in range(n):
            curr_max = 0
            cost = 0
            for j in range(i,n):
                curr_max = max(curr_max,nums[j])
                cost += curr_max - nums[j]
                #check cost ending for this subarray
                if cost <= k:
                    ans += 1
        
        return ans

#mono deque

from collections import deque

class Solution:
    def countNonDecreasingSubarrays(self, nums: List[int], k: int) -> int:
        ans = 0
        cost = 0

        dq = deque()
        j = len(nums) - 1

        for i in range(len(nums) - 1, -1, -1):
            num = nums[i]
            count = 1

            # Merge smaller groups into the new group
            while dq and dq[-1][0] < num:
                next_num, next_count = dq.pop()

                count += next_count
                cost += (num - next_num) * next_count

            dq.append((num, count))

            # Shrink window until cost <= k
            while cost > k:
                rightmost_num, rightmost_count = dq.popleft()

                cost -= rightmost_num - nums[j]
                j -= 1

                if rightmost_count > 1:
                    dq.appendleft((rightmost_num, rightmost_count - 1))

            # Count all valid subarrays ending at j
            ans += j - i + 1

        return ans

#################################################
# 3364. Minimum Positive Sum Subarray 
# 14NOV26
#################################################
class Solution:
    def minimumSumSubarray(self, nums: List[int], l: int, r: int) -> int:
        '''
        brute force check all subarrays
        '''
        ans = float('inf')
        n = len(nums)

        for i in range(n):
            curr_sum = 0

            for j in range(r):
                if i + j >= n:
                    break

                curr_sum += nums[i+j]

                if j + 1 >= l and curr_sum > 0:
                    ans = min(ans, curr_sum)

        return -1 if ans == float('inf') else ans

###############################################
# 3865. Reverse K Subarrays
# 18NOV26
################################################
class Solution:
    def reverseSubarrays(self, nums: list[int], k: int) -> list[int]:
        '''
        try doinng in place
        '''
        n = len(nums)
        k = n // k
        for i in range(0,n-k+1,k):
            left,right = i,i+k-1
            while left <= right:
                temp = nums[left]
                nums[left] = nums[right]
                nums[right] = temp
                left += 1
                right -= 1
        
        return nums

#################################################
# 2567. Minimum Score by Changing Two Elements
# 19NOV26
#################################################
class Solution:
    def minimizeSum(self, nums: List[int]) -> int:
        '''
        the low score is just the smallest consective difference after sorting the array
        the high score is the just max(nums) - min(nums)
        low score = min(nums[i] - nums[i-1] for i in range(1,n))
        high score = max(nums[n-1] - nums[0])
        we want to minimize low_score + high_score
        we can minimize the high_score by raising nums[0] a little bit
        intuitinn: minimize high score will trying to get low score to 0
        '''
        n = len(nums)
        nums.sort()
        a = nums[n-1] - nums[2]
        b = nums[n-2] - nums[1]
        c = nums[n-3] - nums[0]
        return min(a,b,c)

######################################################################
# 3041. Maximize Consecutive Elements in an Array After Modification
# 19NOV26
#####################################################################
#TLE, ez dp
#easier to track with None for starting value
class Solution:
    def maxSelectedElements(self, nums: List[int]) -> int:
        nums.sort()
        n = len(nums)
        memo = {}

        def dp(i, prev):
            if i == n:
                return 0

            if (i, prev) in memo:
                return memo[(i, prev)]

            # Skip
            ans = dp(i + 1, prev)

            # Select unchanged
            if prev is None or nums[i] == prev + 1:
                ans = max(ans, 1 + dp(i + 1, nums[i]))

            # Select incremented
            if prev is None or nums[i] + 1 == prev + 1:
                ans = max(ans, 1 + dp(i + 1, nums[i] + 1))

            memo[(i, prev)] = ans
            return ans

        return dp(0, None)

class Solution:
    def maxSelectedElements(self, nums: List[int]) -> int:
        '''
        instead of dp(i) do dp(x)
        where dp(x) is the longest consecutive sequecne ending at a value
        '''
        nums.sort()
        dp = {}
        
        for num in nums:
            #try adding 1 to num
            dp[num+1] = max(dp.get(num + 1,0), dp.get(num,0) + 1)
            #no adding, leave unchanged
            dp[num] = max(dp.get(num,0), dp.get(num - 1,0) + 1)
        
        return max(dp.values())

########################################
# 3934. Smallest Unique Subarray
# 27NOV26
##########################################
class Solution:
    def smallestUniqueSubarray(self, nums):
        MOD = 10**9 + 7
        BASE = 100_003 #next prime number after 10^5

        n = len(nums)
        h = [0] * (n + 1)
        p = [0] * (n + 1)
        p[0] = 1

        # Compute prefix hashes and powers of BASE
        for i in range(n):
            h[i + 1] = (h[i] * BASE + nums[i]) % MOD
            p[i + 1] = p[i] * BASE % MOD

        def check(length):
            cnt = {}
            for l in range(n - length + 1):
                r = l + length
                key = (h[r] - h[l] * p[length] % MOD + MOD) % MOD
                cnt[key] = cnt.get(key, 0) + 1

            for times in cnt.values():
                if times == 1:
                    return True
            return False

        lo, hi = 1, n
        while lo < hi:
            mid = lo + (hi - lo) // 2
            if check(mid):
                hi = mid
            else:
                lo = mid + 1

        return lo


#################################################
# 3946. Maximum Number of Items From Sale I
# 27NOV26
###################################################
#TLE
class Solution:
    def maximumSaleItems(self, items: List[List[int]], budget: int) -> int:
        '''
        we have imems[i] = [factor_i, price_i]
        for each item i that we bought at least one copy of, you get one free copy of every item j such that j != i and factor_j % factor_i == 0
        buying multiple copeis of the same item does no give additinoal free copies through item i
        the same item j can be received multiple times for free if it is received from purchaes of differen item tupes
        '''
        n = len(items)
        additional_items = Counter() #for each ith item, find how many additional ones we can get
        for i in range(n):
            fi,pi = items[i]
            for j in range(n):
                if i != j:
                    fj,pj = items[j]
                    if fj % fi == 0: 
                        additional_items[i] += 1
        
        memo = {}
        def dp(i, budget):
            if i >= n:
                return 0

            if (i, budget) in memo:
                return memo[(i, budget)]

            fi, pi = items[i]

            # Option 1: Buy zero copies of this item.
            ans = dp(i + 1, budget)

            # Option 2: Buy k copies of this item.
            max_copies = budget // pi

            for k in range(1, max_copies + 1):
                remaining_budget = budget - k * pi

                # Paid copies + freebies (triggered only once)
                curr = k + additional_items[i]

                curr += dp(i + 1, remaining_budget)

                ans = max(ans, curr)

            memo[(i, budget)] = ans
            return ans

        return dp(0, budget)

#TLE, but its supposed to work
class Solution:
    def maximumSaleItems(self, items: List[List[int]], budget: int) -> int:
        '''
        we have imems[i] = [factor_i, price_i]
        for each item i that we bought at least one copy of, you get one free copy of every item j such that j != i and factor_j % factor_i == 0
        buying multiple copeis of the same item does no give additinoal free copies through item i
        the same item j can be received multiple times for free if it is received from purchaes of differen item tupes
        '''
        n = len(items)
        additional_items = Counter() #for each ith item, find how many additional ones we can get
        for i in range(n):
            fi,pi = items[i]
            for j in range(n):
                if i != j:
                    fj,pj = items[j]
                    if fj % fi == 0: 
                        additional_items[i] += 1
        
        memo = {}
        min_price = min(price for factor, price in items)
        def dp(i, budget):
            if i == n:
                return budget // min_price

            if (i, budget) in memo:
                return memo[(i, budget)]

            fi, pi = items[i]

            # Don't activate this item type.
            no_buy = dp(i + 1, budget)

            # Buy exactly one copy, activating its freebies.
            buy = 0
            if budget >= pi:
                buy = (
                    1
                    + additional_items[i]
                    + dp(i + 1, budget - pi)
                )

            memo[(i, budget)] = max(buy, no_buy)
            return memo[(i, budget)]

        return dp(0, budget)

###########################################
# 3947. Maximum Number of Items From Sale II
# 28NOV26
##########################################
#TLE good attempt
class Solution:
    def maximumSaleItems(self, items: List[List[int]], budget: int) -> int:
        '''
        slightly different than the first problem
        contraints are bigger, and each ordered pair (i,j) can only be triggered once
        each purchases copy of item i can give you at most one free copy of another item j
        the first ci copies we get 2
        after the ci + 1th copies we only get one
        '''
        #for each i find the j we can get
        n = len(items)
        additional_items = Counter()
        for i in range(n):
            fi,pi = items[i]
            for j in range(n):
                if i != j:
                    fj,pj = items[j]
                    if fj % fi == 0: 
                        additional_items[i] += 1
        
        memo = {}
        def dp(i,budget):
            if i >= n:
                return 0
            if (i,budget) in memo:
                return memo[(i,budget)]
            
            fi,pi = items[i]
            ans = dp(i+1,budget)
            max_copies = budget // pi
            for k in range(1, max_copies + 1):
                rem_budget = budget - k*pi
                curr = k + min(k,additional_items[i])
                curr += dp(i+1,rem_budget)
                ans = max(ans,curr)
            
            memo[(i,budget)] = ans
            return ans

        return dp(0,budget)

###########################################
# 3331. Find Subtree Sizes After Changes
# 29NOV26
############################################
class Solution:
    def findSubtreeSizes(self, parent: List[int], s: str) -> List[int]:
        '''
        it just a closest matching ancestor
        dfs and keep track of the most recent node where each character from a to z has been
        '''
        n = len(parent)
        graph = defaultdict(list)
        for node,par in enumerate(parent):
            graph[par].append(node)
        
        ans = [1]*n
        ancestor = defaultdict(int)

        def dfs(i):
            ch = s[i]
            if ch in ancestor:
                prev = ancestor[ch]
            else:
                prev = None
            
            ancestor[ch] = i

            for node in graph[i]:
                dfs(node)
                ans[parent[node]] += ans[node]
            
            ancestor[ch] = prev
            if prev is None:
                return
            parent[i] = prev
            return

        dfs(0)
        return ans

###############################################
# 1357. Apply Discount Every n Orders
# 30NOV26
################################################
class Cashier:

    def __init__(self, n: int, discount: int, products: list[int], prices: list[int]):
        self.n = n
        self.count = 0
        self.discount = discount
        self.mapp = {prd:price for (prd,price) in zip(products,prices)}

    def getBill(self, product: list[int], amount: list[int]) -> float:
        total = 0
        for p,a in zip(product,amount):
            total += self.mapp[p]*a
        self.count += 1

        if self.count % self.n == 0:
            return total*((100 - self.discount)/100)
        return total
        


# Your Cashier object will be instantiated and called as such:
# obj = Cashier(n, discount, products, prices)
# param_1 = obj.getBill(product,amount)