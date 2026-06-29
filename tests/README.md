# Tests

Add lightweight tests as you implement each milestone.

Suggested checks:

- One raw CSV file parses without errors.
- The processed dataset contains the expected feature and target columns.
- `x_percent` stays between `0` and `100`.
- A case-based split never puts the same case in two splits.
- Model inference returns four values: lower/upper Cp for inviscid and viscous flow.
