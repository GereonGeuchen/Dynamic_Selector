# Function-by-dimension heatmaps

Each heatmap compares the dynamic selector at the indicated lookahead count
with the static selector at budget 150. The subfolder identifies the feature
set; the filename identifies the performance metric and lookahead count.
Rows correspond to BBOB functions and columns to dimensions.

For each matched run (same function, instance, and repetition), the symmetric
percentage difference is calculated from the achieved regret or AUC:

```text
200 × (dynamic − static) / (dynamic + static)
```

Both metrics are interpreted as lower being better. A negative difference
therefore favors the dynamic selector, and a positive difference favors the
static selector. If both values are zero, the difference is defined as 0%.
If only the dynamic value is zero, it is −200%; if only the static value is
zero, it is +200%. All matched runs are included.

This percentage measures the difference relative to the **average** of the
two values, not the percentage change relative to the static value. For
example, dynamic = 2 and static = 1 gives +66.7%, while dynamic = 1 and
static = 2 gives −66.7%.

Each cell displays `median [25th percentile, 75th percentile]` of the paired
run differences for that function and dimension. The bracketed range describes
the spread of the runs, not an uncertainty interval. Values are rounded to
one decimal place, so a displayed 0.0 may represent a small nonzero difference.

The cell background encodes the median: blue favors the dynamic selector,
red favors the static selector, and a neutral color indicates a median between
−1% and +1%. The discrete color bands have boundaries at −200, −100, −50,
−20, −5, −1, +1, +5, +20, +50, +100, and +200 percent.
