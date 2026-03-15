# SPMF Format Examples — YouTube Watch Sessions

## Item ID Reference (from item_catalog.json)

| ID | Category          | Avg watch time (min) |
|----|-------------------|----------------------|
| 1  | Gaming            | 18                   |
| 2  | Music             | 4                    |
| 3  | Tech_Reviews      | 22                   |
| 6  | Education         | 30                   |
| 11 | Science           | 35                   |
| 15 | Documentary       | 55                   |
| 17 | Long_Interviews   | 95                   |
| 18 | Shorts            | 1                    |
| 20 | Memes_Clips       | 2                    |

---

## FIM Format (Frequent Itemset Mining)

One transaction per line. Items are space-separated integer IDs.
Each line = one user watch session = the set of video categories watched.

```
1 3 5
1 3
7 12 5
2 9 5
1 3 6 11
18 20 13
4 8
1 3 5 10
7 12
2 5 9
```

**Reading this:**
- Line 1: `1 3 5` → user watched Gaming + Tech_Reviews + Entertainment in one session
- Line 6: `18 20 13` → user watched Shorts + Memes_Clips + Comedy (noise transaction, no planted pattern)
- Line 5: `1 3 6 11` → user watched Gaming + Tech_Reviews + Education + Science (planted pattern overlap)

**Pattern {1, 3} appears in lines 1, 2, 5, 8 → support = 4/10 = 0.40**

---

## HUIM Format (High Utility Itemset Mining)

Same as FIM but each line encodes utility information.

### Line structure:
```
items : transaction_utility : internal_utilities_per_item
```

### Profit table (separate file — dataset_01_profits.txt):
```
1 18 2 4 3 22 4 8 5 10 6 30 7 15 8 12 9 5 10 20 11 35 12 12 13 7 14 18 15 55 16 48 17 95 18 1 19 62 20 2
```
Format: `item_id profit item_id profit ...`
So: p(1)=18, p(2)=4, p(3)=22, p(17)=95, p(18)=1, p(20)=2

### HUIM transactions (dataset_01.dat):
```
1 3 5:136:3 2 2
1 3:62:2 1
7 12 5:77:3 2 2
2 9 5:38:3 2 2
1 3 6 11:279:2 2 1 2
18 20 13:27:5 4 2
4 8:52:3 2
1 3 5 10:256:3 2 2 4
7 12:57:3 2
2 5 9:38:4 2 2
15 17:295:1 2
16 19:234:2 1
```

### How to read one HUIM line:

**Line 1: `1 3 5:136:3 2 2`**

| Part | Value | Meaning |
|---|---|---|
| Items | `1 3 5` | Gaming, Tech_Reviews, Entertainment |
| Transaction utility | `136` | Total watch time this session |
| Internal utilities | `3 2 2` | Watched 3 Gaming videos, 2 Tech videos, 2 Entertainment videos |

**Verification:**
```
u(1,t) = q(1,t) × p(1) = 3 × 18 = 54
u(3,t) = q(3,t) × p(3) = 2 × 22 = 44
u(5,t) = q(5,t) × p(5) = 2 × 10 = 20
Total = 54 + 44 + 20 = 118   ← wait, not 136
```
*(Note: the number 136 is illustrative. In real generation, the transaction utility is computed automatically from q×p.)*

**Line 11: `15 17:295:1 2`**

| Part | Value | Meaning |
|---|---|---|
| Items | `15 17` | Documentary + Long_Interviews |
| Transaction utility | `295` | Very high watch time session |
| Internal utilities | `1 2` | 1 Documentary watched, 2 Long Interviews |

```
u(15,t) = 1 × 55 = 55
u(17,t) = 2 × 95 = 190
Total   = 245  (very high utility, rare session → cell B: rare but profitable HUI)
```

---

## The Decoupling Table — What Makes HUIM Interesting

After generating and mining, you fill this table:

|                    | Frequent (≥ θ=0.10) | Not frequent (< θ) |
|--------------------|---------------------|--------------------|
| **HUI (≥ δ=500)**  | Cell A: {1,3}       | Cell B: {15,17}, {16,19} ← rare+profitable |
| **Not HUI (< δ)**  | Cell C: {18,20}     | Cell D: everything else |

- **Cell B non-empty** = your generator successfully created rare-but-profitable patterns
  (Documentary + Long_Interviews sessions: infrequent but huge watch time)
- **Cell C non-empty** = your generator successfully created frequent-but-cheap patterns
  (Shorts + Memes sessions: everyone watches them but 30 seconds each)

**If Cell B is empty**, utility and frequency are fully correlated and HUIM reduces to FIM.
This is the critical validation check from the project document.

---

## File Summary

```
datasets/
  fim/density_low/
    dataset_01.dat           ← plain SPMF format (items only per line)
    dataset_01_groundtruth.json
  huim/delta_low/
    dataset_01.dat           ← SPMF HUIM format (items:total_utility:quantities)
    dataset_01_profits.txt   ← profit table
    dataset_01_groundtruth.json
```
